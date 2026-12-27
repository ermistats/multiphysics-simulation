// © 2026 Ermis Tatsis. All rights reserved.
// From an STL file to solid cells: the parts of src/sim4stem/geometry (mesh, car, voxel) the wind tunnel needs.
//     unit     the longest side of a car is 140 to 270 mm, which tells mm, cm, inches and m apart
//     wheels   closed bodies that are round about an axis of the file, 20 to 45 mm across
//     frame    x downstream, y across, z up from the road; the lower end is taken as the front
//     solid    rays along z count the faces they cross; a cell is solid where the winding is not zero

export const UNITS = { mm: 1e-3, cm: 1e-2, in: 0.0254, m: 1 };
export const FINE = 0.5e-3;                 // m, cell of the mask
const LONGEST = [0.14, 0.27], LIMIT = [0.03, 0.30], ROUND = 0.02;

// Corners of the triangles, nine numbers each, in the file's unit.
export function readStl(buffer) {
    const data = new DataView(buffer), count = buffer.byteLength >= 84 ? data.getUint32(80, true) : -1;
    const text = () => new TextDecoder().decode(buffer);
    let points;
    if (count > 0 && buffer.byteLength >= 84 + 50 * count) {
        points = new Float64Array(9 * count);
        for (let i = 0; i < count; i++) for (let k = 0; k < 9; k++) points[9 * i + k] = data.getFloat32(84 + 50 * i + 12 + 4 * k, true);
    } else {
        const found = [...text().matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)];
        points = Float64Array.from(found.flatMap(m => [+m[1], +m[2], +m[3]]));
    }
    if (!points.length || points.length % 9 || !points.every(Number.isFinite)) throw new Error('This is not a complete STL file.');
    return points;
}

// Equal corners share an index, so that neighbouring faces can be found.
function weld(points) {
    const seen = new Map(), index = new Uint32Array(points.length / 3), places = [];
    for (let i = 0; i < index.length; i++) {
        const key = `${points[3 * i] + 0},${points[3 * i + 1] + 0},${points[3 * i + 2] + 0}`;
        let at = seen.get(key);
        if (at === undefined) seen.set(key, at = seen.size), places.push(points[3 * i] + 0, points[3 * i + 1] + 0, points[3 * i + 2] + 0);
        index[i] = at;
    }
    return { vertices: Float64Array.from(places), faces: index };
}

// Vertices of each connected body.
function bodies({ vertices, faces }) {
    const parent = Uint32Array.from({ length: vertices.length / 3 }, (_, i) => i);
    const root = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
    for (let f = 0; f < faces.length; f += 3) parent[root(faces[f + 1])] = root(faces[f]), parent[root(faces[f + 2])] = root(faces[f]);
    const groups = new Map();
    for (let i = 0; i < parent.length; i++) { const r = root(i); groups.has(r) ? groups.get(r).push(i) : groups.set(r, [i]); }
    return [...groups.values()];
}

// { centre, radius, low, high } of a body that is round about this axis, or null.
function roundness(vertices, members, axis) {
    const [a, b] = [0, 1, 2].filter(k => k !== axis);
    let least = Infinity, most = 0, low = Infinity, high = -Infinity;
    const middle = [0, 0], turns = 90, up = Array(turns).fill(-Infinity), down = Array(turns).fill(Infinity);
    for (const i of members) {
        const p = vertices[3 * i + a], q = vertices[3 * i + b], w = vertices[3 * i + axis];
        low = Math.min(low, w), high = Math.max(high, w);
        for (let t = 0; t < turns; t++) {
            const v = p * Math.cos(t * Math.PI / turns) + q * Math.sin(t * Math.PI / turns);
            if (v > up[t]) up[t] = v;
            if (v < down[t]) down[t] = v;
        }
    }
    for (let t = 0; t < turns; t++) {
        least = Math.min(least, up[t] - down[t]), most = Math.max(most, up[t] - down[t]);
        middle[0] += (up[t] + down[t]) * Math.cos(t * Math.PI / turns) / turns, middle[1] += (up[t] + down[t]) * Math.sin(t * Math.PI / turns) / turns;
    }
    if (most - least > ROUND * most) return null;
    const centre = [0, 0, 0];
    centre[a] = middle[0], centre[b] = middle[1], centre[axis] = (low + high) / 2;
    let radius = 0;
    for (const i of members) radius = Math.max(radius, Math.hypot(vertices[3 * i + a] - middle[0], vertices[3 * i + b] - middle[1]));
    return { centre, radius, low, high };
}

// Four wheels on a common axis of the file: [{ centre, radius, low, high }], axis. Or none.
function findWheels(vertices, shells) {
    const small = shells.filter(s => s.length >= 24);
    for (const axis of [1, 0, 2]) {
        const rounds = small.map(s => roundness(vertices, s, axis)).filter(Boolean), wheels = [];
        const large = rounds.filter(r => r.radius > 0.010 && r.radius < 0.0225 && r.high - r.low < 2 * r.radius).sort((a, b) => b.radius - a.radius);
        for (const r of large.concat(rounds.filter(r => !large.includes(r)))) {
            const home = wheels.find(w => Math.hypot(...r.centre.map((c, k) => k === axis ? 0 : c - w.centre[k])) < 5e-4
                && r.centre[axis] > w.low && r.centre[axis] < w.high && r.low > w.low - 2e-3 && r.high < w.high + 2e-3);
            if (home) home.from = Math.min(home.from, r.low), home.to = Math.max(home.to, r.high);
            else if (large.includes(r)) wheels.push({ ...r, from: r.low, to: r.high });
        }
        if (wheels.length === 4) return { wheels, axis };
    }
    return { wheels: [], axis: -1 };
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function extent(vertices, rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], members) {
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < vertices.length; i += 3) {
        if (members && !members(i / 3)) continue;
        const p = [vertices[i], vertices[i + 1], vertices[i + 2]];
        rows.forEach((row, k) => { const v = dot(row, p); if (v < low[k]) low[k] = v; if (v > high[k]) high[k] = v; });
    }
    return [low, high];
}

// The car on the road: { vertices, faces, wheels, unit, size }. `turned` swaps front and back, `rolled`
// is a number of quarter turns about the length, for files in which no wheels tell which way is up.
export function carFrom(buffer, { unit, turned = false, rolled = 0 } = {}) {
    const points = readStl(buffer);
    const [low, high] = extent(points), longest = Math.max(...high.map((h, k) => h - low[k]));
    const known = Object.keys(UNITS).find(u => longest * UNITS[u] >= LONGEST[0] && longest * UNITS[u] <= LONGEST[1]);
    unit ??= known ?? 'mm';
    for (let i = 0; i < points.length; i++) points[i] *= UNITS[unit];
    const length = longest * UNITS[unit];
    if (length < LIMIT[0] || length > LIMIT[1]) throw new Error(`In ${unit} this model is ${(1e3 * length).toFixed(0)} mm long. It must be ${1e3 * LIMIT[0]} to ${1e3 * LIMIT[1]} mm: check the unit.`);
    const { vertices, faces } = weld(points), shells = bodies({ vertices, faces }), { wheels, axis } = findWheels(vertices, shells);

    let rows;
    const unitVector = k => [0, 1, 2].map(i => +(i === k));
    if (wheels.length) {
        const across = unitVector(axis), far = wheels.map(w => w.centre).sort((a, b) => dot(a, a) - dot(b, b));
        const base = wheels.reduce((best, w) => { const d = w.centre.map((c, k) => k === axis ? 0 : c - far[0][k]); return Math.hypot(...d) > Math.hypot(...best) ? d : best; }, [0, 0, 0]);
        const x = base.map(c => c / Math.hypot(...base));
        let z = cross(x, across);
        const [[lowest], [highest]] = extent(vertices, [z]), hub = dot(z, wheels[0].centre);
        if (highest - hub < hub - lowest) z = z.map(c => -c);
        rows = [x, cross(z, x), z];
    } else {
        const size = extent(vertices), along = [0, 1, 2].reduce((a, k) => size[1][k] - size[0][k] > size[1][a] - size[0][a] ? k : a, 0);
        const up = along === 2 ? 1 : 2, x = unitVector(along), z = unitVector(up);
        rows = [x, cross(z, x), z];
        for (let i = 0; i < rolled % 4; i++) rows = [rows[0], rows[2], rows[1].map(c => -c)];
    }
    // The lower end is the front.
    const [from, to] = extent(vertices, rows), tall = [0, 1].map(end => extent(vertices, rows, i => {
        const x = (dot(rows[0], [vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]]) - from[0]) / (to[0] - from[0]);
        return end ? x > 0.85 : x < 0.15;
    })[1][2]);
    if ((tall[0] > tall[1]) !== turned) rows = [rows[0].map(c => -c), rows[1].map(c => -c), rows[2]];

    const placed = new Float64Array(vertices.length), hubs = wheels.map(w => rows.map(row => dot(row, w.centre)));
    const bounds = extent(vertices, rows), middle = hubs.length ? hubs.reduce((s, h) => s + h[1], 0) / 4 : (bounds[0][1] + bounds[1][1]) / 2;
    const offset = [-bounds[0][0], -middle, -bounds[0][2]];
    for (let i = 0; i < vertices.length; i += 3) rows.forEach((row, k) => { placed[i + k] = dot(row, [vertices[i], vertices[i + 1], vertices[i + 2]]) + offset[k]; });
    return {
        vertices: placed, faces, unit, size: bounds[1].map((h, k) => h - bounds[0][k]),
        wheels: wheels.map((w, i) => ({ x: hubs[i][0] + offset[0], y: hubs[i][1] + offset[1], z: hubs[i][2] + offset[2], radius: w.radius, width: w.to - w.from })),
    };
}

// The mask round a car that stands on the road, symmetric about y = 0, like CarGeometry.flow_grid.
export function gridOf(car, cell = FINE) {
    const whole = metres => Math.ceil(metres / cell - 1e-4);
    const [low, high] = extent(car.vertices), half = whole(Math.max(-low[1], high[1]));
    const origin = [low[0], -half * cell, 0], shape = [whole(high[0] - low[0]), 2 * half, whole(high[2])];
    const { solid, leaking } = voxelise(car.vertices, car.faces, cell, origin, shape);
    return { solid, shape, cell, leaking, wheels: car.wheels.map(w => ({ ...w, x: w.x - origin[0], y: w.y - origin[1], z: w.z - origin[2] })) };
}

// geometry/voxel.py: if some rays never come back to zero, the surface has holes and three directions vote.
export function voxelise(vertices, faces, cell, origin, shape) {
    const first = fill(vertices, faces, cell, origin, shape, [0, 1, 2]), solid = new Uint8Array(first.winding.length);
    if (!first.leaking) {
        for (let n = 0; n < solid.length; n++) solid[n] = first.winding[n] ? 1 : 0;
        return { solid, leaking: 0 };
    }
    const votes = new Int8Array(solid.length);
    for (let turn = 0; turn < 3; turn++) {
        const order = [0, 1, 2].map(k => (k + 3 - turn) % 3), { winding, sound } = turn ? fill(vertices, faces, cell, origin, shape, order) : first;
        const size = order.map(k => shape[k]), steps = [shape[1] * shape[2], shape[2], 1], at = order.map(k => steps[k]);
        for (let i = 0, n = 0; i < size[0]; i++) for (let j = 0; j < size[1]; j++) for (let k = 0; k < size[2]; k++, n++) {
            if (sound[i * size[1] + j]) votes[i * at[0] + j * at[1] + k * at[2]] += winding[n] ? 1 : -1;
        }
    }
    for (let n = 0; n < solid.length; n++) solid[n] = votes[n] > 0 ? 1 : 0;
    return { solid, leaking: first.leaking };
}

// Winding number of every cell from rays along order[2], and which rays came back to zero.
function fill(vertices, faces, cell, origin, shape, order) {
    const [nu, nv, nw] = order.map(k => shape[k]), winding = new Int16Array(nu * nv * nw), net = new Int32Array(nu * nv);
    const place = new Float64Array(vertices.length);            // cell centres are the integers
    for (let i = 0; i < vertices.length; i += 3) for (let k = 0; k < 3; k++) place[i + k] = (vertices[i + order[k]] - origin[order[k]]) / cell - 0.5;
    const weights = [0, 0, 0];
    for (let f = 0; f < faces.length; f += 3) {
        const c = [3 * faces[f], 3 * faces[f + 1], 3 * faces[f + 2]], u = c.map(i => place[i]), v = c.map(i => place[i + 1]);
        if ((u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]) === 0) continue;
        const i1 = Math.min(Math.floor(Math.max(...u)) + 1, nu), j0 = Math.max(Math.ceil(Math.min(...v)), 0), j1 = Math.min(Math.floor(Math.max(...v)) + 1, nv);
        for (let i = Math.max(Math.ceil(Math.min(...u)), 0); i < i1; i++) for (let j = j0; j < j1; j++) {
            let side = 0;
            for (let k = 0; k < 3; k++) {
                // The side of an edge is worked out with its ends in a fixed order, so both faces see the same
                // rounding; an exact hit is decided as if the ray were shifted by (e, e^2) with e -> 0.
                let a = c[(k + 1) % 3], b = c[(k + 2) % 3];
                const swap = faces[f + (k + 1) % 3] > faces[f + (k + 2) % 3];
                if (swap) [a, b] = [b, a];
                const du = place[b] - place[a], dv = place[b + 1] - place[a + 1], value = du * (j - place[a + 1]) - dv * (i - place[a]);
                const s = Math.sign(value) || (dv ? -Math.sign(dv) : Math.sign(du));
                weights[k] = swap ? -value : value;
                side += swap ? -s : s;
            }
            if (Math.abs(side) !== 3) continue;
            side /= 3;
            const level = (weights[0] * place[c[0] + 2] + weights[1] * place[c[1] + 2] + weights[2] * place[c[2] + 2]) / (weights[0] + weights[1] + weights[2]);
            const k = Math.min(Math.max(Math.floor(level) + 1, 0), nw), column = i * nv + j;
            net[column] -= side;
            if (k < nw) winding[column * nw + k] -= side;
        }
    }
    let leaking = 0;
    const sound = new Uint8Array(nu * nv);
    for (let column = 0; column < net.length; column++) {
        for (let k = 1, n = column * nw + 1; k < nw; k++, n++) winding[n] += winding[n - 1];
        sound[column] = net[column] === 0 ? 1 : 0;
        leaking += 1 - sound[column];
    }
    return { winding, sound, leaking };
}

const bits = new Uint32Array(1), real = new Float32Array(bits.buffer);
export function toHalf(x) {
    real[0] = x;
    const sign = bits[0] >>> 16 & 0x8000, size = bits[0] & 0x7fffffff;
    if (size < 0x38800000) return sign | Math.round(Math.abs(x) * 16777216);     // too small for an exponent of its own
    return sign | Math.min((size - 0x38000000 + 0x1000) >>> 13, 0x7bff);
}

// The car's surface for the picture: signed distance in mm as 16-bit floats, with the steps of the cells
// rounded over 0.8 cells. `near` comes from tunnel.js.
export function skin({ field, size }, cell, rim, keep = 10) {
    const [nx, ny, nz] = size, drop = rim - keep, shape = [nx - 2 * drop, ny - 2 * drop, nz - drop];
    const [u, w, v] = [0, 1, 2].map(d => Math.exp(-d * d / (2 * 0.8 * 0.8))).map((g, _, [p, q, r]) => g / (p + 2 * q + 2 * r));
    let now = field;
    for (const [stride, count] of [[1, nz], [nz, ny], [ny * nz, nx]]) {
        const next = new Float32Array(now.length);
        for (let block = 0; block < now.length; block += stride * count) for (let at = 0; at < count; at++) {
            const [a, b, , c, d] = [-2, -1, 0, 1, 2].map(d => stride * (Math.min(Math.max(at + d, 0), count - 1) - at));
            const start = block + at * stride;
            for (let n = start; n < start + stride; n++) next[n] = v * (now[n + a] + now[n + d]) + w * (now[n + b] + now[n + c]) + u * now[n];
        }
        now = next;
    }
    const out = new Uint16Array(shape[0] * shape[1] * shape[2]);        // x runs fastest, as a texture wants it
    for (let z = 0, i = 0; z < shape[2]; z++) for (let y = 0; y < shape[1]; y++) for (let x = 0; x < shape[0]; x++, i++) {
        out[i] = toHalf(1e3 * cell * now[((x + drop) * ny + y + drop) * nz + z]);
    }
    return { data: out, shape, low: [-keep * cell, -keep * cell, 0], cell };
}
