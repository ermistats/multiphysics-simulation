// © 2026 Ermis Tatsis. All rights reserved.
// The page: loads a car, picks a resolution this computer can carry, runs the air and shows the numbers.
import { Lattice, bytesPerCell } from './lattice.js';
import { AIR, LATTICE_SPEED, sizeOf } from './tunnel.js';
import { View } from './view.js';
import { openGpu } from './gpu.js';

const $ = id => document.getElementById(id);
const COARSEN = [8, 6, 5, 4, 3, 2], PATIENCE = 7, WARM_UP = 5;     // cells in 0.5 mm; s for a car length of air; car lengths before averaging
const DRAWING = 0.75;                   // share of the time that is left for the air while the picture is drawn too
const MEMORY = 0.25 * 2 ** 30 * (navigator.deviceMemory ?? (matchMedia('(pointer: coarse)').matches ? 2 : 4));    // what the page takes without being asked

let gpu, view, lattice, car, file, turns = {}, speed = 0, coarsen = 0, best = 0;
let running = false, busy = false, stale = true, moving = 0, batch = 1, quality = 1, samples = [], total = [0, 0], rate = 0, building = 0;

const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' }), waiting = new Map();
worker.onmessage = ({ data: { id, error, ...answer } }) => {
    const { resolve, reject } = waiting.get(id);
    waiting.delete(id);
    error ? reject(new Error(error)) : resolve(answer);
};
const ask = (what, more = {}) => new Promise((resolve, reject) => {
    const id = Math.random();
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, what, ...more });
});

const say = text => { $('message').textContent = text ?? ''; };
const millions = n => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} million`;
const cm2 = area => `${(1e4 * area).toFixed(1)} cm²`;
const slicing = () => ({ axis: +document.querySelector('[name=axis]:checked').value, at: $('place').value / 100 });
const patience = seconds => `${seconds < 1 ? 'under 1' : seconds.toFixed(0)} s`;
const wait = () => gpu.device.queue.onSubmittedWorkDone();

// --- car and grid ---------------------------------------------------------------------------

async function loadCar() {
    say(file ? 'Reading the model...' : 'Loading your car...');
    const { car: read } = await ask('car', file ? { file: file.data, ...turns } : {});
    car = read;
    view.release(), view.setCar(car), view.home();
    const size = car.size.map(m => (1e3 * m).toFixed(0)).join(' x ');
    $('car').textContent = !file ? `Your car: ${size} mm.`
        : `${file.name}: ${size} mm, read in ${car.unit}. ${car.wheels.length ? 'Its four wheels were found and turn.' : 'No separate round wheels were found, so the wheels stand still.'}`
        + `${car.leaking ? ' The surface has holes; they were filled as well as possible.' : ''} Its lower end was taken as the front: swap it if that is wrong.`;
    if (car.unit) $('unit').value = car.unit;
    for (const id of ['unit', 'turn', 'back']) $(id).disabled = !file;
    $('roll').disabled = !file || car.wheels.length > 0;
}

const options = () => COARSEN.map(k => {
    const cells = sizeOf(car.shape, car.metres, car.cell, k), steps = car.metres / (car.cell * k) / LATTICE_SPEED;
    return { k, cells, bytes: cells * (bytesPerCell(gpu.half) + 5), fits: 27 * cells * (gpu.half ? 2 : 4) <= gpu.most, seconds: speed ? cells * steps / speed : 0 };
});

function showSizes() {
    $('sizes').tBodies[0].replaceChildren(...options().map(({ k, cells, bytes, fits, seconds }) => {
        const row = document.createElement('tr'), pick = document.createElement('input'), label = document.createElement('label');
        Object.assign(pick, { type: 'radio', name: 'cell', value: k, checked: k === coarsen, disabled: !fits });
        pick.onchange = () => build(k);
        label.append(pick, `${(car.cell * k * 1e3).toFixed(1)} mm`);
        const line = [label, (cells / 1e6).toFixed(cells < 1e7 ? 1 : 0), fits ? bytes < 2 ** 30 ? `${Math.round(bytes / 2 ** 20)} MB` : `${(bytes / 2 ** 30).toFixed(1)} GB` : 'too large',
            fits ? patience(seconds) : '-'];
        line.forEach(content => row.insertCell().append(content));
        if (k === best) row.cells[3].append(' (suggested)');
        row.className = fits ? '' : 'off';
        return row;
    }));
}

const advised = () => options().filter(o => o.fits && o.bytes < MEMORY && o.seconds < PATIENCE).at(-1)?.k ?? COARSEN[0];

async function build(k) {
    const turn = ++building;
    await stop();
    $('run').disabled = $('restart').disabled = true;
    say('Filling the tunnel...');
    try {
        const { spec } = await ask('grid', { coarsen: k });
        if (turn !== building) return;
        view.release(), lattice?.destroy(), lattice = null;
        const made = await Lattice.make(gpu.device, spec, gpu.half);
        if (turn !== building) return made.destroy();
        lattice = made, coarsen = k, batch = 1;
        view.setLattice(lattice);
        restart();
        if (!speed) return await measure();
        showSizes();
        $('cells').textContent = millions(lattice.count), $('cell-size').textContent = `${(spec.cell * 1e3).toFixed(1)} mm each`;
        $('run').disabled = $('restart').disabled = false;
        say(''), setRunning(true);
    } catch (error) {
        say(error.message === 'memory' ? 'The graphics chip has too little free memory for this. Choose larger cells.' : `It stopped: ${error.message}`);
        if (turn === building) coarsen = 0, showSizes();
    }
}

// Time the coarsest grid once, then take the finest one that needs at most PATIENCE per car length of air.
async function measure() {
    say('Measuring how fast this computer is...');
    let steps = 10, spent = 0;
    for (; spent < 250 && steps < 2000; steps *= 3) {          // the first rounds also wake the chip up
        const from = performance.now();
        lattice.steps(3 * steps), await wait();
        spent = performance.now() - from;
    }
    speed = DRAWING * 1e3 * steps * lattice.count / spent;
    await build(best = advised());
}

// --- time -----------------------------------------------------------------------------------

// Nothing about the air may change while a picture is being made.
async function stop() {
    running = false;
    while (busy) await new Promise(done => setTimeout(done, 5));
}

function restart() {
    lattice.reset();
    samples = [], total = [0, 0], rate = 0, stale = true;
    readout(), wake();
}

function setRunning(on) {
    running = on;
    $('run').textContent = on ? 'Pause' : 'Continue';
    stale = true;
    wake();
}

function wake() {
    if (busy || !lattice || !view.air || document.hidden) return;
    busy = true;
    requestAnimationFrame(() => frame().catch(error => { running = false, say(`It stopped: ${error.message}`); }).finally(() => { busy = false; if (running || stale) wake(); }));
}

async function frame() {
    const from = performance.now(), { spec } = lattice, perLength = spec.length / LATTICE_SPEED, advance = running;
    if (advance) {
        const count = batch;
        lattice.steps(count);
        await wait();
        // Air and picture together fill two refreshes of the screen, one while the reader turns the car,
        // and on a slow chip the picture takes at most a quarter of the time.
        const spent = performance.now() - from, room = Math.max((from < moving ? 1 : 2) * 16.7 - 3 - took, 3 * took);
        batch = Math.max(1, Math.min(2 * batch, Math.round(count * room / spent), 400));
        const push = await lattice.force(), area = push[0] * spec.cell ** 2 / (0.5 * LATTICE_SPEED ** 2), at = lattice.time / perLength;
        if (!Number.isFinite(area)) { running = false, $('run').disabled = true; throw new Error('the air became unstable. Press Restart or choose other cells'); }
        if (at > WARM_UP) total = [total[0] + area * count, total[1] + count];
        samples.push({ at, area, mean: total[1] ? total[0] / total[1] : null });
        if (samples.length > 6000) samples = samples.filter((_, i) => i % 2);
        blendNow = samples.length === 1 ? 1 : 1 - Math.exp(-count / perLength);
    }
    const drawn = performance.now();
    size(), stale = false;
    view.draw({ blend: advance ? blendNow : stillToLook ? 1 : 0, road: lattice.time * LATTICE_SPEED * spec.cell, show: showing() });
    stillToLook = false;
    await wait();
    took += 0.2 * (performance.now() - drawn - took);
    if (advance) {
        const now = 1e3 * (samples.at(-1).at - (samples.at(-2)?.at ?? 0)) * perLength / (performance.now() - (lastFrame || from));
        rate = rate && Number.isFinite(now) ? rate + 0.08 * (now - rate) : now;
        readout();
        if (took > 12 && quality > 0.5) quality -= 0.125; else if (took < 5 && quality < 1) quality += 0.125;
    } else if (quality < 1) quality = 1, stale = true;
    lastFrame = advance ? performance.now() : 0;
}
let blendNow = 1, stillToLook = true, lastFrame = 0, took = 4;

// --- picture --------------------------------------------------------------------------------

const dark = matchMedia('(prefers-color-scheme: dark)');

function size() {
    const canvas = $('canvas'), dense = Math.min(devicePixelRatio, 2) * quality;
    const [w, h] = [canvas.clientWidth, canvas.clientHeight].map(n => Math.max(1, Math.round(n * dense)));
    if (canvas.width !== w || canvas.height !== h) canvas.width = w, canvas.height = h;
}

function showing() {
    return { vortices: $('vortices').checked, least: 5 * 10 ** ($('least').value / 40), pressure: $('pressure').checked, slice: $('slice').checked ? slicing() : null, theme: dark.matches ? 'dark' : 'light' };
}

function placed() {
    if (!view?.air) return;
    const slice = slicing(), mm = 1e3 * view.placeOf(slice), side = mm - 1e3 * car.shape[1] * car.cell / 2;
    $('placed').textContent = [mm < 0 ? `${-mm.toFixed(0)} mm before the nose` : `${mm.toFixed(0)} mm behind the nose`, Math.abs(side) < 0.5 ? 'middle of the car' : `${Math.abs(side).toFixed(0)} mm ${side < 0 ? 'left' : 'right'}`, `${mm.toFixed(0)} mm above the road`][slice.axis];
}

function readout() {
    const { spec } = lattice, last = samples.at(-1), at = lattice.time * LATTICE_SPEED / spec.length, ms = 1e3 * lattice.time * LATTICE_SPEED * spec.cell / AIR.speed;
    const slower = rate ? 1 / (rate * LATTICE_SPEED * spec.cell / AIR.speed) : 0;
    $('rate').textContent = rate ? rate.toFixed(0) : '-';
    $('slower').textContent = slower ? `${slower.toFixed(0)} times slower than life` : '';
    $('time').textContent = `${ms.toFixed(1)} ms`, $('lengths').textContent = `${at.toFixed(1)} car lengths of air`;
    $('now').textContent = last && at > 0.5 ? cm2(last.area) : '-';
    $('force').textContent = last && at > 0.5 ? `${(last.area * 0.5 * AIR.density * AIR.speed ** 2).toFixed(2)} N of drag` : 'the wind has just started';
    $('mean').textContent = last?.mean != null ? cm2(last.mean) : '-';
    $('mean-note').textContent = last?.mean != null ? `over ${(at - WARM_UP).toFixed(1)} car lengths` : `starts after ${WARM_UP} car lengths`;
    chart(at);
}

let plot = null;
function chart(at) {
    const svg = $('chart'), wide = svg.clientWidth, high = 96, left = 34, foot = 18, settled = samples.filter(s => s.at > 0.5);
    const span = Math.max(WARM_UP + 1, at), top = Math.max(...settled.map(s => 1e4 * s.area), 10) * 1.1, step = [5, 10, 20, 50, 100, 200, 500, 1000].find(s => top / s <= 4) ?? 5000;
    const x = v => left + (wide - left - 4) * v / span, y = v => high - foot - (high - foot - 6) * Math.max(v, 0) / top;
    const thin = settled.filter((_, i) => i % Math.ceil(settled.length / 500) === 0);
    const line = key => thin.filter(s => s[key] != null).map(s => `${x(s.at).toFixed(1)},${y(1e4 * s[key]).toFixed(1)}`).join(' ');
    let marks = '';
    for (let v = 0; v <= top; v += step) marks += `<line class="grid" x1="${left}" x2="${wide - 4}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    const beat = [1, 2, 5, 10, 20, 50, 100, 200].find(s => span / s <= wide / 70) ?? 500;
    for (let v = 0; v <= span; v += beat) marks += `<text x="${x(v)}" y="${high - 4}" text-anchor="middle">${v}</text>`;
    svg.innerHTML = `${marks}<polyline class="now" points="${line('area')}"/><polyline class="mean" points="${line('mean')}"/>`;
    plot = { settled, left, wide, span };
    if (!pointed) $('point').textContent = 'cm², against car lengths of air';
}
let pointed = false;

// The waiting times in the list follow the speed really reached.
setInterval(() => {
    if (!running || !rate || document.hidden || samples.length < 40) return;
    speed = rate * lattice.count;
    options().forEach(({ seconds, fits }, i) => { if (fits) $('sizes').tBodies[0].rows[i].cells[3].firstChild.data = patience(seconds); });
}, 2000);

// --- controls -------------------------------------------------------------------------------

function controls() {
    const redraw = () => { stale = true, placed(), wake(); }, canvas = $('canvas'), held = new Map();
    for (const input of document.querySelectorAll('#vortices, #least, #slice, #place, #pressure, [name=axis]')) input.oninput = event => {
        if (event.target.id === 'place' || event.target.name === 'axis') $('slice').checked = true;
        redraw();
    };
    $('run').onclick = () => setRunning(!running);
    $('restart').onclick = async () => { await stop(), $('run').disabled = false, restart(), say(''), setRunning(true); };
    $('home').onclick = () => { view?.home(), redraw(); };
    dark.onchange = redraw;
    new ResizeObserver(redraw).observe(canvas);
    document.onvisibilitychange = () => { lastFrame = 0, wake(); };          // nothing runs while the page is hidden

    const turn = (yaw, pitch, zoom) => { view?.orbit(yaw, pitch, zoom), moving = performance.now() + 250, redraw(); };
    canvas.onpointerdown = event => { canvas.setPointerCapture(event.pointerId), held.set(event.pointerId, [event.clientX, event.clientY]); };
    canvas.onpointerup = canvas.onpointercancel = event => held.delete(event.pointerId);
    canvas.onpointermove = event => {
        const before = held.get(event.pointerId);
        if (!before) return;
        const apart = () => { const [a, b] = [...held.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); }, was = held.size === 2 ? apart() : 0;
        held.set(event.pointerId, [event.clientX, event.clientY]);
        if (held.size === 2) turn(0, 0, was / apart());
        else turn(-0.008 * (event.clientX - before[0]), 0.008 * (event.clientY - before[1]));
    };
    canvas.addEventListener('wheel', event => { event.preventDefault(), turn(0, 0, Math.exp(0.0015 * event.deltaY)); }, { passive: false });
    canvas.onkeydown = event => {
        const [yaw, pitch, zoom] = { ArrowLeft: [0.1, 0, 1], ArrowRight: [-0.1, 0, 1], ArrowUp: [0, 0.07, 1], ArrowDown: [0, -0.07, 1], '+': [0, 0, 0.9], '=': [0, 0, 0.9], '-': [0, 0, 1.1] }[event.key] ?? [];
        if (zoom) event.preventDefault(), turn(yaw, pitch, zoom);
    };
    $('chart').onpointermove = event => {
        const at = (event.offsetX - plot.left) / (plot.wide - plot.left - 4) * plot.span, near = plot.settled.reduce((a, s) => Math.abs(s.at - at) < Math.abs(a.at - at) ? s : a, plot.settled[0] ?? {});
        pointed = true;
        if (near.at) $('point').textContent = `${near.at.toFixed(1)} car lengths: ${cm2(near.area)}${near.mean != null ? `, average ${cm2(near.mean)}` : ''}`;
    };
    $('chart').onpointerleave = () => { pointed = false; };

    const open = async chosen => {
        if (!chosen) return;
        const before = [file, turns];
        file = { name: chosen.name, data: await chosen.arrayBuffer() }, turns = {};
        await change(() => { [file, turns] = before; });
    };
    const change = async undo => {
        if (!gpu) return;
        const was = running;
        await stop();
        try {
            await loadCar();
        } catch (error) {
            undo?.(), say(''), setRunning(was);
            $('car').textContent = `${error.message} The car before it stays.`;
            return;
        }
        await build(best = advised());
    };
    $('file').onchange = event => { open(event.target.files[0]), event.target.value = ''; };
    $('back').onclick = () => { file = null, change(); };
    $('unit').onchange = event => { const before = turns; turns = { ...turns, unit: event.target.value }, change(() => { turns = before, $('unit').value = car.unit; }); };
    $('turn').onclick = () => { turns = { ...turns, turned: !turns.turned }, change(); };
    $('roll').onclick = () => { turns = { ...turns, rolled: (turns.rolled ?? 0) + 1 }, change(); };
    const drop = $('drop');
    addEventListener('dragover', event => { event.preventDefault(), drop.hidden = false; });
    addEventListener('dragleave', event => { if (!event.relatedTarget) drop.hidden = true; });
    addEventListener('drop', event => { event.preventDefault(), drop.hidden = true, open(event.dataTransfer.files[0]); });
}

async function begin() {
    gpu = await openGpu().catch(() => null);
    if (!gpu) return say('This browser cannot use the graphics chip for calculations (WebGPU is missing), so the wind tunnel does not run here. Try a current version of Chrome, Edge or Safari.');
    gpu.device.lost.then(({ reason }) => { if (reason !== 'destroyed') running = false, say('The graphics chip stopped this page. Load it again, and choose larger cells if it happens twice.'); });
    view = await View.make(gpu, $('canvas'));
    controls();
    try {
        await loadCar();
    } catch (error) {
        if (error.message !== 'no car') throw error;
        $('car').textContent = 'No car is loaded yet.';
        return say('Open an STL file of your car, or drop it here.');
    }
    await build(COARSEN[0]);
    placed();
}
begin().catch(error => say(`It stopped: ${error.message}`));
