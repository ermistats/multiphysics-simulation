// © 2026 Ermis Tatsis. All rights reserved.
// The wind tunnel round a voxel car: src/sim4stem/cfd/tunnel.py in JavaScript, same margins, walls and faces.
//     dx = cell, dt = 0.1 cell / U,  CdA = F_x / (1/2 rho U^2)
// Nothing here touches the page or the GPU, so it runs in a worker and under node.
import { pack } from './lattice.js';

export const AIR = { speed: 20, viscosity: 1.5e-5, density: 1.2 };      // m/s, and dry air near 20 C in m2/s and kg/m3
export const LATTICE_SPEED = 0.1, MARGINS = [0.8, 1.7, 0.6, 0.75];
export const RIM = 24;                                      // fine cells round the mask: enough for cells up to 8 times larger

export const even = x => { const r = Math.round(x); return r - x === 0.5 && r % 2 ? r - 1 : r; };      // numpy's rounding

// Squared distance in cells from every cell to the nearest one where inside[n] is `to`.
function squared(inside, [nx, ny, nz], to) {
    const far = 1e6, d = new Float32Array(inside.length), most = Math.max(nx, ny, nz);
    for (let start = 0; start < d.length; start += nz) {
        let run = far;
        for (let k = 0; k < nz; k++) { run = inside[start + k] === to ? 0 : run + 1; d[start + k] = run; }
        run = far;
        for (let k = nz - 1; k >= 0; k--) { run = inside[start + k] === to ? 0 : run + 1; const best = Math.min(run, d[start + k]); d[start + k] = best >= far ? 1e12 : best * best; }
    }
    const f = new Float64Array(most), at = new Int32Array(most), from = new Float64Array(most + 1);
    const line = (start, stride, n) => {                    // lower envelope of parabolas (Felzenszwalb & Huttenlocher 2012)
        let k = 0, flat = true;
        for (let i = 0; i < n; i++) { f[i] = d[start + i * stride]; flat &&= f[i] === f[0]; }
        if (flat) return;
        at[0] = 0, from[0] = -Infinity, from[1] = Infinity;
        for (let i = 1; i < n; i++) {
            let s;
            while ((s = (f[i] - f[at[k]] + i * i - at[k] * at[k]) / (2 * (i - at[k]))) <= from[k]) k--;
            at[++k] = i, from[k] = s, from[k + 1] = Infinity;
        }
        for (let i = 0, j = 0; i < n; i++) {
            while (from[j + 1] < i) j++;
            d[start + i * stride] = (i - at[j]) ** 2 + f[at[j]];
        }
    };
    for (let x = 0; x < nx; x++) for (let z = 0; z < nz; z++) line(x * ny * nz + z, nz, ny);
    for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) line(y * nz + z, ny * nz, nx);
    return d;
}

// Distance to the surface in cells of the mask, negative inside, with RIM empty cells round the mask
// except below a car that stands on the road. Half a cell too large on both sides, like the two
// distance transforms it is made of; tunnel() takes that off.
export function distances({ solid, shape }, road = true) {
    const size = [shape[0] + 2 * RIM, shape[1] + 2 * RIM, shape[2] + (road ? 1 : 2) * RIM], below = road ? 0 : RIM;
    const inside = new Uint8Array(size[0] * size[1] * size[2]);
    for (let x = 0; x < shape[0]; x++) for (let y = 0; y < shape[1]; y++) {
        const from = (x * shape[1] + y) * shape[2];
        inside.set(solid.subarray(from, from + shape[2]), ((x + RIM) * size[1] + y + RIM) * size[2] + below);
    }
    const out = squared(inside, size, 1), back = squared(inside, size, 0);
    for (let n = 0; n < out.length; n++) out[n] = Math.sqrt(out[n]) - Math.sqrt(back[n]);
    return { field: out, size };
}

// The same mask with every wheel a solid disc. Real rims are thinner than the cells used here, and
// would fall through the grid: at 3 mm it held a tenth of the test car's wheels.
export function withDiscs(mask) {
    const { shape: [nx, ny, nz], cell } = mask, solid = mask.solid.slice();
    for (const w of mask.wheels) for (let x = 0; x < nx; x++) for (let z = 0; z < nz; z++) {
        if (((x + 0.5) * cell - w.x) ** 2 + ((z + 0.5) * cell - w.z) ** 2 > w.radius ** 2) continue;
        for (let y = 0; y < ny; y++) if (Math.abs((y + 0.5) * cell - w.y) <= w.width / 2) solid[(x * ny + y) * nz + z] = 1;
    }
    return { ...mask, solid };
}

// Everything the solver needs: `mask` is { solid, shape, cell }, `near` its distances(), and the
// solver's cells are `coarsen` times larger. `wheels` are in metres from the mask's corner.
export function tunnel(mask, near, coarsen, wheels = [], options = {}) {
    const { road = true, movingRoad = true, margins = MARGINS, speed = AIR.speed, reynolds, latticeSpeed = LATTICE_SPEED, noise = 0.01, half } = options;
    const { solid, shape: [mx, my, mz] } = mask, cell = mask.cell * coarsen;
    let first = mx, last = 0, frontal = 0;
    const seen = new Uint8Array(my * mz);
    for (let x = 0, n = 0; x < mx; x++) for (let i = 0; i < my * mz; i++, n++) if (solid[n]) first = Math.min(first, x), last = x, seen[i] = 1;
    for (const s of seen) frontal += s;
    const metres = (last + 1 - first) * mask.cell, length = +(metres / cell).toFixed(6);

    const blocks = [mx, my, mz].map(n => Math.ceil(n / coarsen)), rim = 2;
    const [ahead, behind, side, above] = margins.map(m => even(m * length)), under = road ? 0 : rim;
    const corner = [ahead, side, road ? 1 : above];
    const shape = [ahead + blocks[0] + behind, 2 * side + blocks[1], blocks[2] + above + corner[2]], [nx, ny, nz] = shape;
    const labels = new Uint8Array(nx * ny * nz), distance = new Int8Array(nx * ny * nz);
    for (let z = 0; z < nz; z++) distance[z] = road ? Math.min(127, 64 * z - 32) : 127;
    for (let n = nz; n < distance.length; n += nz) distance.copyWithin(n, 0, nz);

    const walls = [{}], rolling = road && movingRoad ? latticeSpeed : 0;
    for (const w of wheels) walls.push({ rotation: [0, -rolling * cell / w.radius, 0], centre: [w.x, w.y, w.z].map((v, k) => corner[k] + v / cell - 0.5) });
    const on = walls.map((_, i) => i + 1), [, sy, sz] = near.size, margin = 0.2 * cell;
    for (let x = -rim; x < blocks[0] + rim; x++) for (let y = -rim; y < blocks[1] + rim; y++) for (let z = -under; z < blocks[2] + rim; z++) {
        let sum = 0;
        for (let i = 0; i < coarsen; i++) for (let j = 0; j < coarsen; j++) {
            const start = ((x * coarsen + RIM + i) * sy + y * coarsen + RIM + j) * sz + z * coarsen + (road ? 0 : RIM);
            for (let k = 0; k < coarsen; k++) { const v = near.field[start + k]; sum += v > 0 ? v - 0.5 : v + 0.5; }
        }
        const d = sum / coarsen ** 4, n = ((x + corner[0]) * ny + y + corner[1]) * nz + z + corner[2];
        const kept = road ? Math.min(d, z + 0.5) : d;
        distance[n] = Math.min(Math.max(even(64 * kept), -127), 127);
        if (d > 1e-6 || x < 0 || y < 0 || z < 0 || x >= blocks[0] || y >= blocks[1] || z >= blocks[2]) continue;
        const [px, py, pz] = [x, y, z].map(i => (i + 0.5) * cell);
        labels[n] = 1;
        wheels.forEach((w, i) => { if ((px - w.x) ** 2 + (pz - w.z) ** 2 <= (w.radius + margin) ** 2 && Math.abs(py - w.y) <= w.width / 2 + margin) labels[n] = i + 2; });
    }
    if (road) {
        walls.push({ velocity: [rolling, 0, 0] });
        for (let n = 0; n < labels.length; n += nz) {
            labels[n] = walls.length;
            // The contact patch is closed with cells that stand still: air there would be pumped.
            if (!labels[n + 1] && labels[n + 2] > 1 && labels[n + 2] <= on.length) labels[n + 1] = 1;
        }
    }
    const faces = ['inlet', 'outlet', 'slip', 'slip', road ? 'wall' : 'slip', 'slip'], re = reynolds ?? speed * metres / AIR.viscosity;
    return {
        shape, faces, walls, on, inlet: [latticeSpeed, 0, 0], viscosity: latticeSpeed * length / re, sponge: Math.floor(behind / 4), spongeViscosity: 0.02,
        noise, distances: true, half, ...pack({ shape, labels, distance, faces, on }), labels, distance,
        cell, corner, length, metres, latticeSpeed, frontal: frontal * mask.cell ** 2, blocks,
    };
}

// The size of the grid tunnel() would make, for the list of resolutions.
export function sizeOf(shape, metres, fine, coarsen) {
    const length = metres / (fine * coarsen), [ahead, behind, side, above] = MARGINS.map(m => even(m * length));
    const [x, y, z] = shape.map(n => Math.ceil(n / coarsen));
    return (ahead + x + behind) * (2 * side + y) * (z + above + 1);
}
