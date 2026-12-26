// © 2026 Ermis Tatsis. All rights reserved.
// D3Q27 cumulant lattice Boltzmann kernels. The method is described in lattice.py.
//
// Direction q = 9 (cx + 1) + 3 (cy + 1) + (cz + 1), so 26 - q is the opposite of q and 13 is rest.
// Cell index n = (x * NY + y) * NZ + z, the C order of a numpy array [x, y, z].
// Populations are stored as f - w (w = resting weight), which keeps the pressure's digits.

#include <metal_stdlib>
using namespace metal;

constant uint NX [[function_constant(0)]];
constant uint NY [[function_constant(1)]];
constant uint NZ [[function_constant(2)]];
constant bool ODD [[function_constant(3)]];         // parity of the time step
constant uint AXIS [[function_constant(4)]];        // faces: normal axis ...
constant bool UPPER [[function_constant(5)]];       // ... and which end
constant bool OUTLET [[function_constant(6)]];
constant bool DISTANCES [[function_constant(7)]];   // walls placed inside the links, not half-way

constant uint N = NX * NY * NZ;
constant uchar FLUID = 0, NEAR_WALL = 1, GHOST = 2, SOLID = 16;

struct Params {
    float tau;              // relaxation time of the molecular viscosity
    float smagorinsky;      // 18 sqrt(2) Cs^2
    float force[3];         // body force per cell
    float inlet[3];         // velocity at the inlet
    float sponge_start;     // x where the viscous sponge begins ...
    float sponge_length;
    float sponge_tau;       // ... and the relaxation time it adds at the outlet
};

struct Wall {
    float velocity[3];
    float rotation[3];      // angular velocity
    float centre[3];
};

#ifdef HALF_STORAGE
typedef half real;
constant float STORED = 32768.0f;       // puts f - w (at most about 0.3) in the range of a half
#else
typedef float real;
constant float STORED = 1.0f;
#endif

constant float LIMITER = 0.01f;      // of the third-order cumulants
constant float W1[3] = {1.0f / 6, 2.0f / 3, 1.0f / 6};
constant float K1[3] = {1.0f, 0.0f, 1.0f / 3};      // central moments of W1

inline int3 direction(uint q) { return int3(int(q) / 9 - 1, int(q) / 3 % 3 - 1, int(q) % 3 - 1); }
inline float weight(uint q) { return W1[q / 9] * W1[q / 3 % 3] * W1[q % 3]; }

inline uint cell(uint3 p) { return (p.x * NY + p.y) * NZ + p.z; }

inline uint3 shift(uint3 p, int3 c) {       // periodic; ghost layers hide the wrap at other faces
    return uint3(c.x > 0 ? (p.x + 1 == NX ? 0 : p.x + 1) : c.x < 0 ? (p.x == 0 ? NX - 1 : p.x - 1) : p.x,
                 c.y > 0 ? (p.y + 1 == NY ? 0 : p.y + 1) : c.y < 0 ? (p.y == 0 ? NY - 1 : p.y - 1) : p.y,
                 c.z > 0 ? (p.z + 1 == NZ ? 0 : p.z + 1) : c.z < 0 ? (p.z == 0 ? NZ - 1 : p.z - 1) : p.z);
}

inline float load(const device real* a, uint q, uint n) { return float(a[q * N + n]) * (1.0f / STORED); }
inline void store(device real* a, uint q, uint n, float f) { a[q * N + n] = real(f * STORED); }

// Where the population that left cell n along q during this step is kept (esoteric pull).
inline uint outgoing_slot(uint q) { return ODD ? 26 - q : q; }

inline float3 wall_velocity(constant Wall* walls, uchar flag, float3 where) {
    constant Wall& w = walls[flag - SOLID];
    float3 spin(w.rotation[0], w.rotation[1], w.rotation[2]), centre(w.centre[0], w.centre[1], w.centre[2]);
    return float3(w.velocity[0], w.velocity[1], w.velocity[2]) + cross(spin, where - centre);
}

// Density excess and velocity of a set of shifted populations.
inline float4 moments(thread const float* f) {
    float rho = 0;
    float3 j(0);
    for (uint q = 0; q < 27; q++) {
        rho += f[q];
        j += f[q] * float3(direction(q));
    }
    return float4(j / (1.0f + rho), rho);
}

// Maxwell-Boltzmann equilibrium of the full D3Q27 product form, shifted by w.
inline float equilibrium(uint q, float excess, float3 u) {
    float3 c = float3(direction(q)), a = 1.5f * u * u;
    float3 g;                               // equilibrium / weight - 1 along each axis
    for (uint i = 0; i < 3; i++) g[i] = c[i] == 0 ? -a[i] : 3 * c[i] * u[i] + 2 * a[i];
    float product = g.x + g.y + g.z + g.x * g.y + g.y * g.z + g.z * g.x + g.x * g.y * g.z;
    return weight(q) * (excess + (1 + excess) * product);
}

// One axis of the transform to central moments about u, and back. K is the resting moment.
inline void forward(thread float& a, thread float& b, thread float& c, float u, float K) {
    float s = a + c, d = c - a, m = s + b, um = u * (m + K);
    a = m;
    b = d - um;
    c = s - 2 * u * d + u * um;
}

inline void backward(thread float& a, thread float& b, thread float& c, float u, float K) {
    float m0 = a, m1 = b, m2 = c, uu = u * u, full = m0 + K;
    a = 0.5f * (full * (uu - u) + m1 * (2 * u - 1) + m2);
    b = m0 - full * uu - 2 * u * m1 - m2;
    c = 0.5f * (full * (uu + u) + m1 * (2 * u + 1) + m2);
}

#define UNROLL _Pragma("clang loop unroll(full)")

// A third-order cumulant relaxes at `rate`, and at nearly 1 once it is large against LIMITER.
inline float limited(float cumulant, float rate) {
    float size = abs(cumulant);
    return cumulant * (1 - rate) * (1 - size / (size + LIMITER));
}

// Cumulant collision with the rates that make diffusion fourth-order accurate (Geier et al. 2017).
// Those rates are between 0 and 1 only for omega > 1.75 (viscosity < 0.024); thicker fluid
// relaxes every higher cumulant at 1.
inline void collide(thread float* f, constant Params& p, float tau0) {
    float4 state = moments(f);
    float excess = state.w, rho = 1 + excess, inverse = 1 / rho;
    float3 force(p.force[0], p.force[1], p.force[2]);
    float3 u = state.xyz + 0.5f * force * inverse;

    // f[9 i + 3 j + k] becomes the central moment of order (i, j, k), less its value at rest.
    UNROLL for (uint y = 0; y < 3; y++)
        UNROLL for (uint z = 0; z < 3; z++) forward(f[y * 3 + z], f[9 + y * 3 + z], f[18 + y * 3 + z], u.x, W1[y] * W1[z]);
    UNROLL for (uint i = 0; i < 3; i++)
        UNROLL for (uint z = 0; z < 3; z++) forward(f[i * 9 + z], f[i * 9 + 3 + z], f[i * 9 + 6 + z], u.y, K1[i] * W1[z]);
    UNROLL for (uint i = 0; i < 3; i++)
        UNROLL for (uint j = 0; j < 3; j++) forward(f[i * 9 + j * 3], f[i * 9 + j * 3 + 1], f[i * 9 + j * 3 + 2], u.z, K1[i] * K1[j]);

    float xx = f[18], yy = f[6], zz = f[2], xy = f[12], xz = f[10], yz = f[4];
    float trace = xx + yy + zz;
    float3 deviator = float3(xx, yy, zz) - trace / 3;
    float stress = sqrt(dot(deviator, deviator) + 2 * (xy * xy + xz * xz + yz * yz));
    float o = 2 / (tau0 + sqrt(tau0 * tau0 + p.smagorinsky * stress * inverse)), oo = o * o;

    // Second order: the bulk rate is 1; the velocity gradients cancel the cubic Galilean error.
    float keep = 1 - o;
    float dx = -0.5f * inverse * (o * (2 * xx - yy - zz) + trace - excess);
    float dy = dx + 1.5f * o * inverse * (xx - yy), dz = dx + 1.5f * o * inverse * (xx - zz);
    float ex = u.x * u.x * dx, ey = u.y * u.y * dy, ez = u.z * u.z * dz;
    float a = keep * (xx - yy) - 3 * rho * (1 - 0.5f * o) * (ex - ey);
    float b = keep * (xx - zz) - 3 * rho * (1 - 0.5f * o) * (ex - ez);
    float t = excess - 1.5f * rho * (ex + ey + ez);
    float diffusion = 2.0f / 3 * (1 / o - 0.5f), scale = 1 / (2 - 7 * o + 5 * oo);
    bool thin = o > 1.75f;
    float A = thin ? diffusion * (4 + 2 * o - 3 * oo) * scale * rho : 0;
    float B = thin ? diffusion * (4 + 28 * o - 14 * oo) * scale * o : 0;
    float cyz = B * yz, cxz = B * xz, cxy = B * xy;         // fourth-order cumulants after collision
    xx = (a + b + t) / 3;
    yy = xx - a;
    zz = xx - b;
    xy *= keep;
    xz *= keep;
    yz *= keep;

    // Third order.
    float plus = thin ? 8 * (o - 2) * (1 + 2 * o) / (7 * oo - 14 * o - 8) : 1;
    float minus = thin ? 8 * (o - 2) * (4 * o - 7) / (56 - 50 * o + 9 * oo) : 1;
    float mixed = thin ? 24 * (o - 2) * (3 * oo - 7 * o - 2) / (48 + 152 * o - 130 * oo + 29 * oo * o) : 1;
    float xyz = limited(f[13], mixed);
    float s = limited(f[21] + f[5], plus), d = limited(f[21] - f[5], minus);
    float xxy = 0.5f * (s + d), yzz = 0.5f * (s - d);
    s = limited(f[19] + f[7], plus), d = limited(f[19] - f[7], minus);
    float xxz = 0.5f * (s + d), yyz = 0.5f * (s - d);
    s = limited(f[15] + f[11], plus), d = limited(f[15] - f[11], minus);
    float xyy = 0.5f * (s + d), xzz = 0.5f * (s - d);

    // Back from cumulants to central moments; X, Y, Z are the full second moments.
    float X = xx + 1.0f / 3, Y = yy + 1.0f / 3, Z = zz + 1.0f / 3;
    float xxyz = (X * yz + 2 * xy * xz) * inverse + cyz;
    float xyyz = (Y * xz + 2 * xy * yz) * inverse + cxz;
    float xyzz = (Z * xy + 2 * xz * yz) * inverse + cxy;
    float xxyy = (xx * yy + (xx + yy - excess / 3) / 3 + 2 * xy * xy) * inverse - A * (dx + dy);
    float xxzz = (xx * zz + (xx + zz - excess / 3) / 3 + 2 * xz * xz) * inverse - A * (dx + dz);
    float yyzz = (yy * zz + (yy + zz - excess / 3) / 3 + 2 * yz * yz) * inverse - A * (dy + dz);
    f[0] = excess;
    f[9] = 0.5f * force.x; f[3] = 0.5f * force.y; f[1] = 0.5f * force.z;
    f[18] = xx; f[6] = yy; f[2] = zz; f[12] = xy; f[10] = xz; f[4] = yz;
    f[13] = xyz;
    f[21] = xxy; f[5] = yzz; f[19] = xxz; f[7] = yyz; f[15] = xyy; f[11] = xzz;
    f[24] = xxyy; f[20] = xxzz; f[8] = yyzz;
    f[22] = xxyz; f[16] = xyyz; f[14] = xyzz;
    f[17] = (Z * xyy + Y * xzz + 4 * yz * xyz + 2 * (xz * yyz + xy * yzz)) * inverse;
    f[23] = (Z * xxy + X * yzz + 4 * xz * xyz + 2 * (yz * xxz + xy * xzz)) * inverse;
    f[25] = (Y * xxz + X * yyz + 4 * xy * xyz + 2 * (yz * xxy + xz * xyy)) * inverse;
    f[26] = (4 * xyz * xyz + X * (yyzz + 1.0f / 9) + Y * (xxzz + 1.0f / 9) + Z * (xxyy + 1.0f / 9)
             + 4 * (yz * xxyz + xz * xyyz + xy * xyzz) + 2 * (xyy * xzz + xxy * yzz + xxz * yyz)
             - (16 * xy * xz * yz + 4 * (xz * xz * Y + yz * yz * X + xy * xy * Z) + 2 * X * Y * Z) * inverse) * inverse - 1.0f / 27;

    UNROLL for (uint i = 0; i < 3; i++)
        UNROLL for (uint j = 0; j < 3; j++) backward(f[i * 9 + j * 3], f[i * 9 + j * 3 + 1], f[i * 9 + j * 3 + 2], u.z, K1[i] * K1[j]);
    UNROLL for (uint i = 0; i < 3; i++)
        UNROLL for (uint z = 0; z < 3; z++) backward(f[i * 9 + z], f[i * 9 + 3 + z], f[i * 9 + 6 + z], u.y, K1[i] * W1[z]);
    UNROLL for (uint y = 0; y < 3; y++)
        UNROLL for (uint z = 0; z < 3; z++) backward(f[y * 3 + z], f[9 + y * 3 + z], f[18 + y * 3 + z], u.x, W1[y] * W1[z]);
}

// What comes back along the wall link q of cell n; `before` left the cell upstream one step earlier.
// The wall is a fraction s of the link away and one cell is enough (Geier et al. 2015); without
// distances s is 1/2.
// The usual term for a moving wall, m = 6 w c.u_wall, is not Galilean invariant, and with little
// viscosity the air next to a road moving with it goes unstable. Seen from the wall, air at the
// speed v comes back at -v; so here m turns the equilibrium of the cell's air into the one for
// 2 u_wall - u_air. It is the usual term to first order, and zero at a wall at rest.
inline float reflected(uint q, uint3 at, float before, thread const float* f, float4 air, uchar solid, uint n,
                       uint next, constant Wall* walls, const device char* distance) {
    float3 c = float3(direction(q));
    float s = DISTANCES ? float(distance[n]) / float(distance[n] - distance[next]) : 0.5f;
    float3 wall = wall_velocity(walls, solid, float3(at) + s * c);
    float moving = equilibrium(q, air.w, air.xyz) - equilibrium(26 - q, air.w, 2 * wall - air.xyz);
    return ((1 - s) * before + s * (f[q] + f[26 - q]) - moving) / (1 + s);
}

inline float relaxation(constant Params& p, uint x) {
    float depth = max(0.0f, (float(x) - p.sponge_start) / p.sponge_length);
    return p.tau + p.sponge_tau * depth * depth;
}

// One step of a cell with no wall around it: gather, collide, send in place.
kernel void step(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                 constant Params& p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
    uint3 at = gid.zyx;                     // threads advance along z, the contiguous axis
    uint n = cell(at);
    if (flags[n] != FLUID) return;
    float f[27];
    uint next[13];
    f[13] = load(a, 13, n);
    UNROLL for (uint k = 0; k < 13; k++) {
        uint q = 14 + k;
        next[k] = cell(shift(at, direction(q)));
        f[q] = load(a, 26 - outgoing_slot(q), n);
        f[26 - q] = load(a, outgoing_slot(q), next[k]);
    }
    collide(f, p, relaxation(p, at.x));
    store(a, 13, n, f[13]);
    UNROLL for (uint k = 0; k < 13; k++) {
        uint q = 14 + k;
        store(a, outgoing_slot(q), next[k], f[q]);
        store(a, 26 - outgoing_slot(q), n, f[26 - q]);
    }
}

// The same next to walls, over a list of cells. The cell also writes what each solid neighbour
// sends back, in the place where that neighbour would have written it.
kernel void step_near(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                      constant Params& p [[buffer(2)]], constant Wall* walls [[buffer(3)]],
                      const device char* distance [[buffer(11)]], const device uint* list [[buffer(12)]],
                      uint i [[thread_position_in_grid]]) {
    uint n = list[i];
    uint3 at(n / (NY * NZ), n / NZ % NY, n % NZ);
    float before[27], f[27];
    for (uint q = 0; q < 27; q++) f[q] = before[q] = load(a, 26 - outgoing_slot(q), cell(q < 13 ? shift(at, -direction(q)) : at));
    collide(f, p, relaxation(p, at.x));
    float4 air = moments(f);
    for (uint q = 0; q < 27; q++) {
        int3 c = direction(q);
        uint next = cell(shift(at, c)), kept = q > 13 ? next : n;
        store(a, outgoing_slot(q), kept, f[q]);
        if (flags[next] >= SOLID)
            store(a, 26 - outgoing_slot(q), kept, reflected(q, at, before[q], f, air, flags[next], n, next, walls, distance));
    }
}

// The populations that left cell `at` in the step just taken.
inline float departed(const device real* a, uint q, uint3 at) {
    return load(a, outgoing_slot(q), cell(q > 13 ? shift(at, direction(q)) : at));
}

inline float4 departed_moments(const device real* a, uint3 at) {
    float f[27];
    for (uint q = 0; q < 27; q++) f[q] = departed(a, q, at);
    return moments(f);
}

inline uint3 on_face(uint2 gid, uint layer) {       // layer 0 = ghost, 1 = first inside
    uint extent = AXIS == 0 ? NX : AXIS == 1 ? NY : NZ, normal = UPPER ? extent - 1 - layer : layer;
    return AXIS == 0 ? uint3(normal, gid.y, gid.x) : AXIS == 1 ? uint3(gid.y, normal, gid.x) : uint3(gid.y, gid.x, normal);
}

// Inlet: set velocity, density from inside. Outlet: set density, velocity and stress from inside.
kernel void open_face(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                      constant Params& p [[buffer(2)]], const device float* outlet_excess [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint3 ghost = on_face(gid, 0), inside = on_face(gid, 1);
    if (flags[cell(ghost)] != GHOST || flags[cell(inside)] > NEAR_WALL) return;
    int inward = UPPER ? -1 : 1;
    float4 m = departed_moments(a, inside);
    float3 u = OUTLET ? m.xyz : float3(p.inlet[0], p.inlet[1], p.inlet[2]);
    float excess = OUTLET ? *outlet_excess : m.w;
    for (uint q = 0; q < 27; q++) {
        int3 c = direction(q);
        if (c[AXIS] != inward) continue;
        float f = equilibrium(q, excess, u);
        if (OUTLET) f += departed(a, q, inside) - equilibrium(q, m.w, m.xyz);
        store(a, outgoing_slot(q), cell(q > 13 ? shift(ghost, c) : ghost), f);
    }
}

// Frictionless wall half a cell outside the first layer: specular reflection.
kernel void slip_face(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint3 ghost = on_face(gid, 0), inside = on_face(gid, 1);
    if (flags[cell(ghost)] != GHOST) return;
    int inward = UPPER ? -1 : 1;
    int stride = AXIS == 0 ? 9 : AXIS == 1 ? 3 : 1;
    for (uint q = 0; q < 27; q++) {
        int3 c = direction(q);
        if (c[AXIS] != inward) continue;
        store(a, outgoing_slot(q), cell(q > 13 ? shift(ghost, c) : ghost), departed(a, uint(int(q) - 2 * inward * stride), inside));
    }
}

// Mean axial velocity one layer inside the outlet, row by row and then over the rows.
kernel void outlet_rows(const device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                        device float2* rows [[buffer(5)]], uint y [[thread_position_in_grid]]) {
    float2 sum(0);
    for (uint z = 0; z < NZ; z++) {
        uint3 at(NX - 2, y, z);
        if (flags[cell(at)] <= NEAR_WALL) sum += float2(departed_moments(a, at).x, 1);
    }
    rows[y] = sum;
}

// Plane sound waves leave when p' = rho c u' at the outlet, with u' the mean over the section.
kernel void outlet_mean(constant Params& p [[buffer(2)]], device float* outlet_excess [[buffer(4)]],
                        const device float2* rows [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    float2 sum(0);
    for (uint y = 0; y < NY; y++) sum += rows[y];
    *outlet_excess = sqrt(3.0f) * (sum.x / sum.y - p.inlet[0]);
}

// Momentum exchange: what left along each wall link plus what came back.
kernel void wall_links(const device real* a [[buffer(0)]], const device uint2* links [[buffer(6)]],
                       device float* total [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    uint where = links[i].x, out = outgoing_slot(links[i].y);
    total[i] += load(a, out, where) + load(a, 26 - out, where);
}

// Equilibrium populations of a given (velocity, density excess), laid out for a first even step.
kernel void initialise(device real* a [[buffer(0)]], const device float4* state [[buffer(8)]],
                       uint3 gid [[thread_position_in_grid]]) {
    uint3 at = gid.zyx;
    uint n = cell(at);
    store(a, 13, n, equilibrium(13, state[n].w, state[n].xyz));
    for (uint q = 14; q < 27; q++) {
        store(a, 26 - q, n, equilibrium(q, state[n].w, state[n].xyz));
        store(a, q, cell(shift(at, direction(q))), equilibrium(26 - q, state[n].w, state[n].xyz));
    }
}

// Velocity and density excess of a block of cells.
kernel void observe(const device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]],
                    constant Params& p [[buffer(2)]], constant uint* box [[buffer(9)]],
                    device float4* out [[buffer(10)]], uint3 gid [[thread_position_in_grid]],
                    uint3 size [[threads_per_grid]]) {
    uint3 at = gid.zyx + uint3(box[0], box[1], box[2]);
    float4 m(0);
    if (flags[cell(at)] <= NEAR_WALL) {
        m = departed_moments(a, at);
        m.xyz -= 0.5f * float3(p.force[0], p.force[1], p.force[2]) / (1 + m.w);
    }
    out[(gid.z * size.y + gid.y) * size.x + gid.x] = m;
}
