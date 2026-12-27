// © 2026 Ermis Tatsis. All rights reserved.
// D3Q27 cumulant lattice Boltzmann kernels: src/sim4stem/cfd/kernels.metal in WGSL, for one uniform grid.
//
// The physics, the names and the numbering are those of the Metal file. What the browser changes:
//   real, STORED     set by lattice.js: f16 where the GPU has it, else f32
//   cells            flag and wall distance share 16 bits, because WGSL has no bytes
//   sum_links        adds the wall forces up on the GPU
// Direction q = 9 (cx + 1) + 3 (cy + 1) + (cz + 1); cell n = (x * NY + y) * NZ + z; populations are f - w.

override NX: u32;
override NY: u32;
override NZ: u32;
override ODD: bool = false;             // parity of the time step
override AXIS: u32 = 0;                 // faces: normal axis ...
override UPPER: bool = false;           // ... and which end
override OUTLET: bool = false;
override DISTANCES: bool = false;       // walls placed inside the links, not half-way
override NEAR: u32 = 0;                 // cells next to a wall
override LINKS: u32 = 0;                // wall links that carry the force

const FLUID = 0u;
const NEAR_WALL = 1u;
const GHOST = 2u;
const SOLID = 16u;
const LIMITER = 0.01;                   // of the third-order cumulants

struct Params {
    force: vec3f,                       // body force per cell
    tau: f32,                           // relaxation time of the molecular viscosity
    inlet: vec3f,                       // velocity at the inlet
    smagorinsky: f32,                   // 18 sqrt(2) Cs^2
    sponge_start: f32,                  // x where the viscous sponge begins ...
    sponge_length: f32,
    sponge_tau: f32,                    // ... and the relaxation time it adds at the outlet
    noise: f32,                         // share of the inlet speed that starts as random disturbance
}

struct Wall { velocity: vec3f, rotation: vec3f, centre: vec3f }

@group(0) @binding(0) var<storage, read_write> a: array<real>;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> walls: array<Wall, 16>;
@group(0) @binding(4) var<storage, read_write> rows: array<vec2f>;      // [0].x: density excess at the outlet; then the rows
@group(0) @binding(5) var<storage, read> list: array<u32>;
@group(0) @binding(6) var<storage, read> links: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> pushes: array<f32>;
@group(0) @binding(8) var<storage, read_write> sums: array<vec4f>;
@group(0) @binding(9) var<uniform> first: u32;          // cell at which this dispatch of `step` begins

fn direction(q: u32) -> vec3i { return vec3i(i32(q / 9) - 1, i32(q / 3 % 3) - 1, i32(q % 3) - 1); }
fn W1(i: u32) -> f32 { return select(1.0 / 6.0, 2.0 / 3.0, i == 1); }
fn K1(i: u32) -> f32 { return select(select(1.0 / 3.0, 0.0, i == 1), 1.0, i == 0); }     // central moments of W1
fn weight(q: u32) -> f32 { return W1(q / 9) * W1(q / 3 % 3) * W1(q % 3); }

fn cell(at: vec3u) -> u32 { return (at.x * NY + at.y) * NZ + at.z; }
fn place(n: u32) -> vec3u { return vec3u(n / (NY * NZ), n / NZ % NY, n % NZ); }
fn info(n: u32) -> u32 { return (cells[n >> 1] >> (16 * (n & 1))) & 0xffff; }
fn flag(n: u32) -> u32 { return info(n) & 0xff; }
fn distance_of(n: u32) -> f32 { return f32(i32(info(n) << 16) >> 24); }                    // signed, in 1/64 cell

fn shifted(i: u32, c: i32, n: u32) -> u32 {     // periodic; ghost layers hide the wrap at other faces
    if (c > 0) { return select(i + 1, 0, i + 1 == n); }
    if (c < 0) { return select(i - 1, n - 1, i == 0); }
    return i;
}
fn shift(at: vec3u, c: vec3i) -> vec3u { return vec3u(shifted(at.x, c.x, NX), shifted(at.y, c.y, NY), shifted(at.z, c.z, NZ)); }

fn load(q: u32, n: u32) -> f32 { return f32(a[q * (NX * NY * NZ) + n]) * (1.0 / STORED); }
fn store(q: u32, n: u32, f: f32) { a[q * (NX * NY * NZ) + n] = real(f * STORED); }

// Where the population that left cell n along q during this step is kept (esoteric pull).
fn outgoing_slot(q: u32) -> u32 { return select(q, 26 - q, ODD); }

fn wall_velocity(solid: u32, where_: vec3f) -> vec3f {
    let w = walls[solid - SOLID];
    return w.velocity + cross(w.rotation, where_ - w.centre);
}

// Velocity and density excess of a set of shifted populations.
fn moments(f: ptr<function, array<f32, 27>>) -> vec4f {
    var rho = 0.0;
    var j = vec3f(0);
    for (var q = 0u; q < 27u; q++) {
        rho += (*f)[q];
        j += (*f)[q] * vec3f(direction(q));
    }
    return vec4f(j / (1 + rho), rho);
}

// Maxwell-Boltzmann equilibrium of the full D3Q27 product form, shifted by w.
fn equilibrium(q: u32, excess: f32, u: vec3f) -> f32 {
    let c = vec3f(direction(q));
    let s = 1.5 * u * u;
    let g = select(3 * c * u + 2 * s, -s, c == vec3f(0));       // equilibrium / weight - 1 along each axis
    let product = g.x + g.y + g.z + g.x * g.y + g.y * g.z + g.z * g.x + g.x * g.y * g.z;
    return weight(q) * (excess + (1 + excess) * product);
}

// One axis of the transform to central moments about u, and back. K is the resting moment.
fn forward(f: vec3f, u: f32, K: f32) -> vec3f {
    let s = f.x + f.z;
    let d = f.z - f.x;
    let m = s + f.y;
    let um = u * (m + K);
    return vec3f(m, d - um, s - 2 * u * d + u * um);
}

fn backward(m: vec3f, u: f32, K: f32) -> vec3f {
    let uu = u * u;
    let full = m.x + K;
    return vec3f(0.5 * (full * (uu - u) + m.y * (2 * u - 1) + m.z),
                 m.x - full * uu - 2 * u * m.y - m.z,
                 0.5 * (full * (uu + u) + m.y * (2 * u + 1) + m.z));
}

// A third-order cumulant relaxes at `rate`, and at nearly 1 once it is large against LIMITER.
fn limited(cumulant: f32, rate: f32) -> f32 {
    let size = abs(cumulant);
    return cumulant * (1 - rate) * (1 - size / (size + LIMITER));
}

// Cumulant collision with the rates that make diffusion fourth-order accurate (Geier et al. 2017),
// valid for omega > 1.75; thicker fluid relaxes every higher cumulant at 1.
fn collide(f: ptr<function, array<f32, 27>>, tau0: f32) {
    let state = moments(f);
    let excess = state.w;
    let rho = 1 + excess;
    let inverse = 1 / rho;
    let force = p.force;
    let u = state.xyz + 0.5 * force * inverse;

    // f[9 i + 3 j + k] becomes the central moment of order (i, j, k), less its value at rest.
    for (var y = 0u; y < 3u; y++) {
        for (var z = 0u; z < 3u; z++) {
            let m = forward(vec3f((*f)[y * 3 + z], (*f)[9 + y * 3 + z], (*f)[18 + y * 3 + z]), u.x, W1(y) * W1(z));
            (*f)[y * 3 + z] = m.x; (*f)[9 + y * 3 + z] = m.y; (*f)[18 + y * 3 + z] = m.z;
        }
    }
    for (var i = 0u; i < 3u; i++) {
        for (var z = 0u; z < 3u; z++) {
            let m = forward(vec3f((*f)[i * 9 + z], (*f)[i * 9 + 3 + z], (*f)[i * 9 + 6 + z]), u.y, K1(i) * W1(z));
            (*f)[i * 9 + z] = m.x; (*f)[i * 9 + 3 + z] = m.y; (*f)[i * 9 + 6 + z] = m.z;
        }
    }
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let m = forward(vec3f((*f)[i * 9 + j * 3], (*f)[i * 9 + j * 3 + 1], (*f)[i * 9 + j * 3 + 2]), u.z, K1(i) * K1(j));
            (*f)[i * 9 + j * 3] = m.x; (*f)[i * 9 + j * 3 + 1] = m.y; (*f)[i * 9 + j * 3 + 2] = m.z;
        }
    }

    var xx = (*f)[18]; var yy = (*f)[6]; var zz = (*f)[2];
    var xy = (*f)[12]; var xz = (*f)[10]; var yz = (*f)[4];
    let trace = xx + yy + zz;
    let deviator = vec3f(xx, yy, zz) - trace / 3;
    let stress = sqrt(dot(deviator, deviator) + 2 * (xy * xy + xz * xz + yz * yz));
    let o = 2 / (tau0 + sqrt(tau0 * tau0 + p.smagorinsky * stress * inverse));

    // Second order: the bulk rate is 1; the velocity gradients cancel the cubic Galilean error.
    let keep = 1 - o;
    let dx = -0.5 * inverse * (o * (2 * xx - yy - zz) + trace - excess);
    let dy = dx + 1.5 * o * inverse * (xx - yy);
    let dz = dx + 1.5 * o * inverse * (xx - zz);
    let ex = u.x * u.x * dx; let ey = u.y * u.y * dy; let ez = u.z * u.z * dz;
    let da = keep * (xx - yy) - 3 * rho * (1 - 0.5 * o) * (ex - ey);
    let db = keep * (xx - zz) - 3 * rho * (1 - 0.5 * o) * (ex - ez);
    let t = excess - 1.5 * rho * (ex + ey + ez);
    let thin = o > 1.75;
    let r = select(1.9, o, thin);           // both sides of a select are computed, so keep off the poles
    let rr = r * r;
    let diffusion = 2.0 / 3.0 * (1 / r - 0.5);
    let scale = 1 / (2 - 7 * r + 5 * rr);
    let A = select(0.0, diffusion * (4 + 2 * r - 3 * rr) * scale * rho, thin);
    let B = select(0.0, 0.5 * diffusion * (4 + 28 * r - 14 * rr) * scale * r, thin);
    let cyz = B * yz; let cxz = B * xz; let cxy = B * xy;         // fourth-order cumulants after collision
    xx = (da + db + t) / 3;
    yy = xx - da;
    zz = xx - db;
    xy *= keep;
    xz *= keep;
    yz *= keep;

    // Third order.
    let plus = select(1.0, 8 * (r - 2) * (1 + 2 * r) / (7 * rr - 14 * r - 8), thin);
    let minus = select(1.0, 8 * (r - 2) * (4 * r - 7) / (56 - 50 * r + 9 * rr), thin);
    let mixed = select(1.0, 24 * (r - 2) * (3 * rr - 7 * r - 2) / (48 + 152 * r - 130 * rr + 29 * rr * r), thin);
    let xyz = limited((*f)[13], mixed);
    var s = limited((*f)[21] + (*f)[5], plus); var d = limited((*f)[21] - (*f)[5], minus);
    let xxy = 0.5 * (s + d); let yzz = 0.5 * (s - d);
    s = limited((*f)[19] + (*f)[7], plus); d = limited((*f)[19] - (*f)[7], minus);
    let xxz = 0.5 * (s + d); let yyz = 0.5 * (s - d);
    s = limited((*f)[15] + (*f)[11], plus); d = limited((*f)[15] - (*f)[11], minus);
    let xyy = 0.5 * (s + d); let xzz = 0.5 * (s - d);

    // Back from cumulants to central moments; X, Y, Z are the full second moments.
    let X = xx + 1.0 / 3.0; let Y = yy + 1.0 / 3.0; let Z = zz + 1.0 / 3.0;
    let xxyz = (X * yz + 2 * xy * xz) * inverse + cyz;
    let xyyz = (Y * xz + 2 * xy * yz) * inverse + cxz;
    let xyzz = (Z * xy + 2 * xz * yz) * inverse + cxy;
    let xxyy = (xx * yy + (xx + yy - excess / 3) / 3 + 2 * xy * xy) * inverse - A * (dx + dy);
    let xxzz = (xx * zz + (xx + zz - excess / 3) / 3 + 2 * xz * xz) * inverse - A * (dx + dz);
    let yyzz = (yy * zz + (yy + zz - excess / 3) / 3 + 2 * yz * yz) * inverse - A * (dy + dz);
    (*f)[0] = excess;
    (*f)[9] += force.x; (*f)[3] += force.y; (*f)[1] += force.z;      // from -F/2 to F/2, added so that rounding does not push the air
    (*f)[18] = xx; (*f)[6] = yy; (*f)[2] = zz; (*f)[12] = xy; (*f)[10] = xz; (*f)[4] = yz;
    (*f)[13] = xyz;
    (*f)[21] = xxy; (*f)[5] = yzz; (*f)[19] = xxz; (*f)[7] = yyz; (*f)[15] = xyy; (*f)[11] = xzz;
    (*f)[24] = xxyy; (*f)[20] = xxzz; (*f)[8] = yyzz;
    (*f)[22] = xxyz; (*f)[16] = xyyz; (*f)[14] = xyzz;
    (*f)[17] = (Z * xyy + Y * xzz + 4 * yz * xyz + 2 * (xz * yyz + xy * yzz)) * inverse;
    (*f)[23] = (Z * xxy + X * yzz + 4 * xz * xyz + 2 * (yz * xxz + xy * xzz)) * inverse;
    (*f)[25] = (Y * xxz + X * yyz + 4 * xy * xyz + 2 * (yz * xxy + xz * xyy)) * inverse;
    (*f)[26] = (4 * xyz * xyz + X * (yyzz + 1.0 / 9.0) + Y * (xxzz + 1.0 / 9.0) + Z * (xxyy + 1.0 / 9.0)
                + 4 * (yz * xxyz + xz * xyyz + xy * xyzz) + 2 * (xyy * xzz + xxy * yzz + xxz * yyz)
                - (16 * xy * xz * yz + 4 * (xz * xz * Y + yz * yz * X + xy * xy * Z) + 2 * X * Y * Z) * inverse) * inverse - 1.0 / 27.0;

    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let m = backward(vec3f((*f)[i * 9 + j * 3], (*f)[i * 9 + j * 3 + 1], (*f)[i * 9 + j * 3 + 2]), u.z, K1(i) * K1(j));
            (*f)[i * 9 + j * 3] = m.x; (*f)[i * 9 + j * 3 + 1] = m.y; (*f)[i * 9 + j * 3 + 2] = m.z;
        }
    }
    for (var i = 0u; i < 3u; i++) {
        for (var z = 0u; z < 3u; z++) {
            let m = backward(vec3f((*f)[i * 9 + z], (*f)[i * 9 + 3 + z], (*f)[i * 9 + 6 + z]), u.y, K1(i) * W1(z));
            (*f)[i * 9 + z] = m.x; (*f)[i * 9 + 3 + z] = m.y; (*f)[i * 9 + 6 + z] = m.z;
        }
    }
    for (var y = 0u; y < 3u; y++) {
        for (var z = 0u; z < 3u; z++) {
            let m = backward(vec3f((*f)[y * 3 + z], (*f)[9 + y * 3 + z], (*f)[18 + y * 3 + z]), u.x, W1(y) * W1(z));
            (*f)[y * 3 + z] = m.x; (*f)[9 + y * 3 + z] = m.y; (*f)[18 + y * 3 + z] = m.z;
        }
    }
}

// What comes back along the wall link q of cell n; `before` left the cell upstream one step earlier.
// The wall is a fraction s of the link away (Geier et al. 2015), or half-way without distances, and
// reflects in its own frame, which keeps a road moving with the air stable.
fn reflected(q: u32, at: vec3u, before: f32, out: f32, back: f32, air: vec4f, solid: u32, n: u32, next: u32) -> f32 {
    let c = vec3f(direction(q));
    var s = 0.5;
    if (DISTANCES) { s = distance_of(n) / (distance_of(n) - distance_of(next)); }
    let wall = wall_velocity(solid, vec3f(at) + s * c);
    let moving = equilibrium(q, air.w, air.xyz) - equilibrium(26 - q, air.w, 2 * wall - air.xyz);
    return ((1 - s) * before + s * (out + back) - moving) / (1 + s);
}

fn relaxation(x: u32) -> f32 {
    let depth = max(0.0, (f32(x) - p.sponge_start) / p.sponge_length);
    return p.tau + p.sponge_tau * depth * depth;
}

// One step of a cell with no wall around it: gather, collide, send in place. The cells are taken in
// the order of memory, in dispatches of one row: rows and columns are visited in tiles, which was a
// third slower on 18 million cells.
@compute @workgroup_size(256) fn step(@builtin(global_invocation_id) gid: vec3u) {
    let n = first + gid.x;
    if (n >= NX * NY * NZ || flag(n) != FLUID) { return; }
    let at = place(n);
    var f: array<f32, 27>;
    var next: array<u32, 27>;
    f[13] = load(13, n);
    for (var q = 14u; q < 27u; q++) {
        next[q] = cell(shift(at, direction(q)));
        f[q] = load(26 - outgoing_slot(q), n);
        f[26 - q] = load(outgoing_slot(q), next[q]);
    }
    collide(&f, relaxation(at.x));
    store(13, n, f[13]);
    for (var q = 14u; q < 27u; q++) {
        store(outgoing_slot(q), next[q], f[q]);
        store(26 - outgoing_slot(q), n, f[26 - q]);
    }
}

// The same next to walls, over a list of cells. The cell also writes what each solid neighbour
// sends back, in the place where that neighbour would have written it.
@compute @workgroup_size(64) fn step_near(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= NEAR) { return; }
    let n = list[gid.x];
    let at = place(n);
    var f: array<f32, 27>;
    var before: array<f32, 27>;
    for (var q = 0u; q < 27u; q++) {
        before[q] = load(26 - outgoing_slot(q), select(n, cell(shift(at, -direction(q))), q < 13));
        f[q] = before[q];
    }
    collide(&f, relaxation(at.x));
    let air = moments(&f);
    for (var q = 0u; q < 27u; q++) {
        let next = cell(shift(at, direction(q)));
        let kept = select(n, next, q > 13);
        let solid = flag(next);
        store(outgoing_slot(q), kept, f[q]);
        if (solid >= SOLID) { store(26 - outgoing_slot(q), kept, reflected(q, at, before[q], f[q], f[26 - q], air, solid, n, next)); }
    }
}

// The populations that left cell `at` in the step just taken.
fn departed(q: u32, at: vec3u) -> f32 { return load(outgoing_slot(q), select(cell(at), cell(shift(at, direction(q))), q > 13)); }

fn departed_moments(at: vec3u) -> vec4f {
    var f: array<f32, 27>;
    for (var q = 0u; q < 27u; q++) { f[q] = departed(q, at); }
    return moments(&f);
}

fn on_face(gid: vec3u, layer: u32) -> vec3u {       // layer 0 = ghost, 1 = first inside
    let extent = vec3u(NX, NY, NZ)[AXIS];
    let normal = select(layer, extent - 1 - layer, UPPER);
    if (AXIS == 0) { return vec3u(normal, gid.y, gid.x); }
    if (AXIS == 1) { return vec3u(gid.y, normal, gid.x); }
    return vec3u(gid.y, gid.x, normal);
}

fn off_face(gid: vec3u) -> bool { return gid.x >= select(NZ, NY, AXIS == 2) || gid.y >= select(NX, NY, AXIS == 0); }

// Inlet: set velocity, density from inside. Outlet: set density, velocity and stress from inside.
@compute @workgroup_size(8, 8) fn open_face(@builtin(global_invocation_id) gid: vec3u) {
    if (off_face(gid)) { return; }
    let ghost = on_face(gid, 0);
    let inside = on_face(gid, 1);
    if (flag(cell(ghost)) != GHOST || flag(cell(inside)) > NEAR_WALL) { return; }
    let inward = select(1, -1, UPPER);
    let m = departed_moments(inside);
    let u = select(p.inlet, m.xyz, OUTLET);
    let excess = select(m.w, rows[0].x, OUTLET);
    for (var q = 0u; q < 27u; q++) {
        let c = direction(q);
        if (c[AXIS] != inward) { continue; }
        var f = equilibrium(q, excess, u);
        if (OUTLET) { f += departed(q, inside) - equilibrium(q, m.w, m.xyz); }
        store(outgoing_slot(q), select(cell(ghost), cell(shift(ghost, c)), q > 13), f);
    }
}

// Frictionless wall half a cell outside the first layer: specular reflection.
@compute @workgroup_size(8, 8) fn slip_face(@builtin(global_invocation_id) gid: vec3u) {
    if (off_face(gid)) { return; }
    let ghost = on_face(gid, 0);
    let inside = on_face(gid, 1);
    if (flag(cell(ghost)) != GHOST) { return; }
    let inward = select(1, -1, UPPER);
    let stride = select(select(1, 3, AXIS == 1), 9, AXIS == 0);
    for (var q = 0u; q < 27u; q++) {
        let c = direction(q);
        if (c[AXIS] != inward) { continue; }
        store(outgoing_slot(q), select(cell(ghost), cell(shift(ghost, c)), q > 13), departed(u32(i32(q) - 2 * inward * stride), inside));
    }
}

// Mean axial velocity one layer inside the outlet, row by row and then over the rows.
@compute @workgroup_size(8) fn outlet_rows(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= NY) { return; }
    var sum = vec2f(0);
    for (var z = 0u; z < NZ; z++) {
        let at = vec3u(NX - 2, gid.x, z);
        if (flag(cell(at)) <= NEAR_WALL) { sum += vec2f(departed_moments(at).x, 1); }
    }
    rows[1 + gid.x] = sum;
}

// Plane sound waves leave when p' = rho c u' at the outlet, with u' the mean over the section.
@compute @workgroup_size(1) fn outlet_mean() {
    var sum = vec2f(0);
    for (var y = 0u; y < NY; y++) { sum += rows[1 + y]; }
    rows[0] = vec2f(sqrt(3.0) * (sum.x / sum.y - p.inlet.x), 0);
}

// Momentum exchange: what left along each wall link plus what came back.
@compute @workgroup_size(64) fn wall_links(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= LINKS) { return; }
    let link = links[gid.x];
    let out = outgoing_slot(link.y);
    pushes[gid.x] += load(out, link.x) + load(26 - out, link.x);
}

// The same added up over 256 links at a time; the rest of the sum is done in JavaScript.
@compute @workgroup_size(8) fn sum_links(@builtin(global_invocation_id) gid: vec3u) {
    var sum = vec3f(0);
    for (var i = 256 * gid.x; i < min(256 * gid.x + 256, LINKS); i++) { sum += pushes[i] * vec3f(direction(links[i].y)); }
    if (gid.x < arrayLength(&sums)) { sums[gid.x] = vec4f(sum, 0); }
}

// Equilibrium populations of a (velocity, density excess), laid out for a first even step.
fn begin(n: u32, state: vec4f) {
    let at = place(n);
    store(13, n, equilibrium(13, state.w, state.xyz));
    for (var q = 14u; q < 27u; q++) {
        store(26 - q, n, equilibrium(q, state.w, state.xyz));
        store(q, cell(shift(at, direction(q))), equilibrium(26 - q, state.w, state.xyz));
    }
}

fn scramble(v: vec3u) -> vec3u {        // PCG3D (Jarzynski & Olano 2020)
    var r = v * 1664525 + 1013904223;
    r.x += r.y * r.z; r.y += r.z * r.x; r.z += r.x * r.y;
    r ^= r >> vec3u(16);
    r.x += r.y * r.z; r.y += r.z * r.x; r.z += r.x * r.y;
    return r;
}

// Uniform wind with a little fixed noise, so that no wake stays symmetric by accident.
@compute @workgroup_size(256) fn start(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= NY * NZ) { return; }
    let n = gid.y * (NY * NZ) + gid.x;
    let noise = p.noise * (vec3f(scramble(vec3u(gid.y, gid.x / NZ, gid.x % NZ))) / 2147483648.0 - 1);
    begin(n, select(vec4f(p.inlet + length(p.inlet) * noise, 0), vec4f(0), flag(n) >= SOLID));
}

@group(1) @binding(0) var<storage, read_write> state: array<vec4f>;

@compute @workgroup_size(256) fn initialise(@builtin(global_invocation_id) gid: vec3u) {
    let n = gid.y * (NY * NZ) + gid.x;
    if (gid.x < NY * NZ) { begin(n, state[n]); }
}

fn observed(at: vec3u) -> vec4f {
    if (flag(cell(at)) > NEAR_WALL) { return vec4f(0); }
    let m = departed_moments(at);
    return vec4f(m.xyz - 0.5 * p.force / (1 + m.w), m.w);
}

// Velocity and density excess of every cell.
@compute @workgroup_size(256) fn observe(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x < NY * NZ) { state[gid.y * (NY * NZ) + gid.x] = observed(vec3u(gid.y, gid.x / NZ, gid.x % NZ)); }
}

// The box round the car for the picture: velocity / U, and Cp averaged over the recent past.
struct Look {
    corner: vec3u, blend: f32,          // blend: share of the new pressure in the average
    size: vec3u, scale: f32,            // scale: 1 / U in lattice units
    length: f32,                        // of the car, in cells
}
@group(1) @binding(1) var<uniform> look: Look;
@group(1) @binding(2) var<storage, read_write> mean: array<f32>;
@group(1) @binding(3) var air_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(4) var air_in: texture_3d<f32>;

@compute @workgroup_size(4, 4, 4) fn look_round(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid >= look.size)) { return; }
    let m = observed(look.corner + gid);
    let i = (gid.x * look.size.y + gid.y) * look.size.z + gid.z;
    mean[i] = mix(mean[i], m.w * 2 / 3 * look.scale * look.scale, look.blend);
    textureStore(air_out, gid, vec4f(m.xyz * look.scale, mean[i]));
}

fn slope(at: vec3i, along: vec3i) -> vec3f {
    let last = vec3i(look.size) - 1;
    return 0.5 * look.length * (textureLoad(air_in, min(at + along, last), 0).xyz - textureLoad(air_in, max(at - along, vec3i(0)), 0).xyz);
}

// (Q in (U / L)^2, speed / U, Cp, 1 in the air). Q = -tr(G G) / 2 with G the velocity gradient, and it is
// left at 0 within two cells of a surface, where differences reach into the solid.
@compute @workgroup_size(4, 4, 4) fn vortices(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid >= look.size)) { return; }
    let at = vec3i(gid);
    let n = cell(look.corner + gid);
    let here = textureLoad(air_in, at, 0);
    var q = 0.0;
    if (flag(n) == FLUID && distance_of(n) > 126) {
        let x = slope(at, vec3i(1, 0, 0));
        let y = slope(at, vec3i(0, 1, 0));
        let z = slope(at, vec3i(0, 0, 1));
        q = -0.5 * (x.x * x.x + y.y * y.y + z.z * z.z) - x.y * y.x - y.z * z.y - x.z * z.x;
    }
    textureStore(air_out, gid, vec4f(clamp(q, -60000.0, 60000.0), length(here.xyz), here.w, select(0.0, 1.0, flag(n) <= NEAR_WALL)));
}
