// © 2026 Ermis Tatsis. All rights reserved.
// The WGSL kernels against the Metal solver and against flows with a known answer (cfd/validation.py).
import { Lattice, pack } from './lattice.js';
import { distances, tunnel } from './tunnel.js';
import { inflate, checkBlock } from './mask.js';
import { openGpu } from './gpu.js';

const BOX = Array(6).fill('periodic');
const norm = v => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const settle = device => device.queue.onSubmittedWorkDone();

async function run(lattice, steps, withForce = false, batch = 50) {
    for (let done = 0; done < steps; done += batch) {
        lattice.steps(Math.min(batch, steps - done), withForce);
        await settle(lattice.device);
    }
}

// The block on wheels and its grid from uniform wind, as in export.py: force history and sampled field.
export async function againstMetal(gpu, half, reference, extra = {}) {
    const car = await checkBlock();
    const spec = tunnel(car, distances(car), reference.coarsen, car.wheels, { noise: 0 });
    const lattice = await Lattice.make(gpu.device, { ...spec, ...extra }, half);
    lattice.reset();
    const force = [];
    for (let i = 0; i < reference.steps / reference.sample; i++) {
        lattice.steps(reference.sample);
        force.push(await lattice.force());
    }
    const field = await lattice.observe();
    lattice.destroy();
    return { force, field, spec };
}

export function sampled(field, [nx, ny, nz], [sx, sy, sz]) {
    const out = [];
    for (let x = 0; x < nx; x += sx) for (let y = 0; y < ny; y += sy) for (let z = 0; z < nz; z += sz) {
        const n = 4 * ((x * ny + y) * nz + z);
        out.push(field[n], field[n + 1], field[n + 2], field[n + 3]);
    }
    return out;
}

// Relative error of a decaying vortex after one e-folding.
export async function taylorGreen(gpu, half, n, reynolds = 50, speedAt16 = 0.08) {
    const speed = speedAt16 * 16 / n, k = 2 * Math.PI / n, viscosity = speed * n / reynolds, shape = [n, 4, n];
    const labels = new Uint8Array(4 * n * n), state = new Float32Array(16 * n * n), steps = Math.round(1 / (2 * viscosity * k * k));
    for (let x = 0, i = 0; x < n; x++) for (let y = 0; y < 4; y++) for (let z = 0; z < n; z++, i += 4) {
        state.set([-speed * Math.cos(x * k) * Math.sin(z * k), 0, speed * Math.sin(x * k) * Math.cos(z * k),
            -0.75 * speed ** 2 * (Math.cos(2 * x * k) + Math.cos(2 * z * k))], i);
    }
    const lattice = await Lattice.make(gpu.device, { shape, viscosity, faces: BOX, walls: [{}], ...pack({ shape, labels, faces: BOX }) }, half);
    lattice.reset(state);
    await run(lattice, steps);
    const field = await lattice.observe(), decay = Math.exp(-2 * viscosity * k * k * steps), exact = [], wrong = [];
    for (let i = 0; i < field.length; i++) if (i % 4 < 3) exact.push(state[i] * decay), wrong.push(field[i] - state[i] * decay);
    lattice.destroy();
    return norm(wrong) / norm(exact);
}

// (relative error of the profile, wall force / driving force) between plates n cells apart.
export async function channel(gpu, half, n, reynolds = 20, speedAt16 = 0.05) {
    const speed = speedAt16 * 16 / n, viscosity = speed * n / reynolds, shape = [4, 4, n + 2], drive = 8 * viscosity * speed / n ** 2;
    const labels = new Uint8Array(16 * (n + 2)).map((_, i) => i % (n + 2) === 0 || i % (n + 2) === n + 1 ? 1 : 0);
    const lattice = await Lattice.make(gpu.device, { shape, viscosity, faces: BOX, walls: [{}], force: [drive, 0, 0], ...pack({ shape, labels, faces: BOX, on: [1] }) }, half);
    lattice.reset(new Float32Array(4 * labels.length));
    await run(lattice, Math.floor(1.2 * n * n / viscosity), false, 500);
    lattice.steps(10);
    const push = (await lattice.force())[0], field = await lattice.observe(), exact = [], wrong = [];
    for (let i = 0; i < n; i++) exact.push(4 * speed * (i + 0.5) * (n - i - 0.5) / n ** 2), wrong.push(field[4 * (i + 1)] - exact[i]);
    lattice.destroy();
    return [norm(wrong) / norm(exact), push / (drive * n * 16)];
}

// Drag coefficient of a sphere in open air.
export async function sphere(gpu, half, cells, reynolds = 100, lengths = 18, warmUp = 14, coarsen = 3) {
    const n = cells * coarsen, r = n / 2, shape = [n, n, n], solid = new Uint8Array(n ** 3), cell = 1 / n;
    for (let x = 0, i = 0; x < n; x++) for (let y = 0; y < n; y++) for (let z = 0; z < n; z++, i++) solid[i] = (x + 0.5 - r) ** 2 + (y + 0.5 - r) ** 2 + (z + 0.5 - r) ** 2 <= r * r ? 1 : 0;
    const mask = { solid, shape, cell }, u = 0.08;
    const spec = tunnel(mask, distances(mask, false), coarsen, [], { road: false, margins: [3, 5, 3, 3], speed: 1, reynolds, latticeSpeed: u });
    const lattice = await Lattice.make(gpu.device, spec, half);
    lattice.reset();
    await run(lattice, Math.round(warmUp * cells / u));
    await run(lattice, Math.round((lengths - warmUp) * cells / u), true);
    const push = (await lattice.force())[0];
    lattice.destroy();
    return push * spec.cell ** 2 / (0.5 * u * u) / (Math.PI / 4);
}

const percent = (x, digits = 2) => `${(100 * x).toFixed(digits)} %`;

async function main(tell, row) {
    const gpu = await openGpu();
    if (!gpu) return tell('This browser has no WebGPU, so nothing can be checked here.');
    const reference = await (await fetch(new URL('reference.json', import.meta.url))).json();
    const held = new Float32Array((await inflate(reference.field)).buffer), u = 0.1;
    for (const half of gpu.half ? [false, true] : [false]) {
        const name = half ? '16-bit' : '32-bit';
        tell(`Test car, ${name} storage...`);
        const { force, field, spec } = await againstMetal(gpu, half, reference);
        if (String(spec.shape) !== String(reference.shape)) return tell('The grid differs from the reference.');
        const last = force.length - 1, area = push => `${(1e4 * push * spec.cell ** 2 / (0.5 * u * u)).toFixed(3)} cm²`, mine = force[last][0], theirs = reference.force[last][0];
        row(`Drag area of the block after ${reference.steps} steps, ${name}`, area(mine), area(theirs), percent(mine / theirs - 1, 4));
        const here = sampled(field, spec.shape, reference.stride), wrong = here.map((v, i) => v - held[i]).filter((_, i) => i % 4 < 3);
        row(`Air speed at ${held.length / 4} points, ${name}`, `largest difference`, '0', `${percent(Math.max(...wrong.map(Math.abs)) / u, 4)} of the car's speed`);
    }
    tell('Decaying vortex and channel...');
    const [coarse, fine] = [await taylorGreen(gpu, false, 16), await taylorGreen(gpu, false, 32)];
    row('Decaying vortex, 16 cells', 'error', '1.6 % on Metal', percent(coarse));
    row('Decaying vortex, 32 cells', `error, order ${Math.log2(coarse / fine).toFixed(2)}`, '0.40 % on Metal, order 2', percent(fine));
    const [profile, balance] = await channel(gpu, false, 16);
    row('Flow between plates, 16 cells', 'error', '0.018 % on Metal', percent(profile, 3));
    row('Wall force / driving force', balance.toFixed(5), '1', percent(balance - 1, 3));
    tell('Sphere...');
    const drag = await sphere(gpu, false, 10);
    row('Drag coefficient of a sphere, Re 100, 10 cells', drag.toFixed(3), '1.188 on Metal, published 1.084 to 1.10', `${percent(drag / 1.09 - 1, 0)} too high`);
    tell('Done.');
    gpu.device.destroy();
}

if (document.getElementById('table')) {
    const go = document.getElementById('go'), body = document.querySelector('#table tbody');
    go.onclick = async () => {
        go.disabled = true, body.replaceChildren();
        const tell = text => { document.getElementById('state').textContent = text; };
        await main(tell, (...cells) => {
            const line = body.insertRow();
            cells.forEach(text => { line.insertCell().textContent = text; });
        }).catch(error => tell(`It stopped: ${error.message}`));
        go.disabled = false;
    };
}
