// © 2026 Ermis Tatsis. All rights reserved.
// Kernels for a sparse grid made of blocks of 8 x 8 x 8 cells. sparse.py compiles this text after
// kernels.metal, whose collision, equilibrium and storage type it uses.
//
// Cell n = 512 b + 64 x + 8 y + z lies in block b, and its populations start at (27 b + q) 512.
// beside[27 b + 13 + 9 i + 3 j + k] is the block next to b in the direction (i, j, k). Blocks that
// do not exist are all the last one, a spare: what is written there is never used.

constant bool TALLY [[function_constant(8)]];       // add this step to the statistics
constant bool WEIGH [[function_constant(9)]];       // add up the push of the air on the walls
constant bool SPONGE [[function_constant(10)]];
constant bool CALM [[function_constant(12)]];        // swallow the sound near the outer faces
constant bool YIELD [[function_constant(13)]];       // the inlet gives way to sound
constant float MEMORY = 1.0f / 2000;                // steps over which the air there is averaged: slow for sound, quick for a run
constant bool WALLED [[function_constant(14)]];      // some cells that a seam fills here touch a wall
constant bool SINGLE [[function_constant(11)]];     // a seam patch fills one cell, not eight

constant int EDGE = 8;
constant uint CELLS = 512, NONE = 0xffffffff, ROAD = 63, EIGHTH = 1 << 16;
constant uint FIELDS = 11, SKIN = 6;

struct Near {               // a cell with at least one link that a wall cuts
    uint cell;
    uint cut;               // bit q is set when the link along q is cut
    uint first;             // of its links, which follow in the order of q
    uint part;              // the wall that it feels most, plus EIGHTH for each eighth of it that another grid counts
};

struct Skin {
    packed_float3 normal;   // of the nearest wall, out of the solid
    float distance;         // to it, in cells
};

struct Patch {              // cells of one grid to fill from a cube of eight cells of the other
    uint notes[8];          // x is high for 4-7, y for 2, 3, 6, 7, z for odd
    uint target[8];         // in the same order, NONE where there is nothing to fill
    uint near[8];           // their places in the list of cells at walls, or NONE
    float offset[3];        // of the middle of the targets from the middle of the cube, in source cells
};

inline uint slot_of(uint q, uint n) { return ((n / CELLS) * 27 + q) * CELLS + n % CELLS; }
inline float take(const device real* a, uint q, uint n) { return float(a[slot_of(q, n)]) * (1.0f / STORED); }
inline void put(device real* a, uint q, uint n, float f) { a[slot_of(q, n)] = real(f * STORED); }

inline int3 within(uint n) { return int3(n % CELLS / 64, n / 8 % 8, n % 8); }

// The cell at `at` counted from the corner of block b; it may lie up to a block outside.
inline uint beyond(const device uint* beside, uint b, int3 at) {
    int3 out = at >> 3;
    int3 in = at & 7;
    return beside[b * 27 + uint(13 + 9 * out.x + 3 * out.y + out.z)] * CELLS + uint(in.x * 64 + in.y * 8 + in.z);
}

inline uint next_to(const device uint* beside, uint n, int3 c) { return beyond(beside, n / CELLS, within(n) + c); }

inline float thickened(constant Params& p, const device int4* corner, uint n) {
    return SPONGE ? relaxation(p, uint(max(0, corner[n / CELLS].x + within(n).x))) : p.tau;
}

inline void add_fields(device float* tally, uint n, float4 air) {
    device float* sum = tally + n / CELLS * CELLS * FIELDS + n % CELLS;
    float value[FIELDS] = {air.w, air.x, air.y, air.z, air.w * air.w, air.x * air.x, air.y * air.y, air.z * air.z,
                           air.x * air.y, air.x * air.z, air.y * air.z};
    for (uint k = 0; k < FIELDS; k++) sum[k * CELLS] += value[k];
}

// Where population 0 of the 13 neighbours in the directions 14 to 26 lies; population q is 512 q further.
// The same as next_to, but each axis is looked at once: this is the solver's innermost loop.
inline void neighbours(const device uint* beside, uint block, uint cell, thread uint* next) {
    uint3 at(cell / 64, cell / 8 % 8, cell % 8);
    uint x[2] = {at.x, (at.x + 1) & 7}, y[3] = {(at.y + 7) & 7, at.y, (at.y + 1) & 7}, z[3] = {(at.z + 7) & 7, at.z, (at.z + 1) & 7};
    uint i[2] = {9, at.x == 7 ? 18u : 9u};                                              // the block in the list of 27
    uint j[3] = {at.y == 0 ? 0u : 3u, 3, at.y == 7 ? 6u : 3u}, k[3] = {at.z == 0 ? 0u : 1u, 1, at.z == 7 ? 2u : 1u};
    const device uint* own = beside + block * 27;
    UNROLL for (uint n = 0; n < 13; n++) {
        uint q = 14 + n, a = q / 9 - 1, b = q / 3 % 3, c = q % 3;
        next[n] = own[i[a] + j[b] + k[c]] * (27 * CELLS) + x[a] * 64 + y[b] * 8 + z[c];
    }
}

// The places of cell n and of its 13 neighbours in the directions 14 to 26. A population that crosses the link between
// two of them is kept by the one further along.
struct Star {
    uint own;
    uint next[13];

    uint keeper(uint q) const thread { return q > 13 ? next[q - 14] : own; }
    float arrives(const device real* a, uint q) const thread {          // from the cell behind, for the step to be taken
        return float(a[(q < 13 ? next[12 - q] : own) + (26 - outgoing_slot(q)) * CELLS]) * (1.0f / STORED);
    }
    float left(const device real* a, uint q) const thread {             // what the cell sent in the step just taken
        return float(a[keeper(q) + outgoing_slot(q) * CELLS]) * (1.0f / STORED);
    }
    void send(device real* a, uint q, float f) const thread { a[keeper(q) + outgoing_slot(q) * CELLS] = real(f * STORED); }
};

inline Star star_of(const device uint* beside, uint n) {
    Star star;
    star.own = n / CELLS * (27 * CELLS) + n % CELLS;
    neighbours(beside, n / CELLS, n % CELLS, star.next);
    return star;
}

// One step of the cells that no wall touches: gather, collide, send in place.
kernel void sparse_step(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], constant Params& p [[buffer(2)]],
                        const device uint* beside [[buffer(3)]], const device int4* corner [[buffer(4)]],
                        device float* tally [[buffer(5)]], const device float* calm [[buffer(21), function_constant(CALM)]],
                        device float4* slow [[buffer(22), function_constant(CALM)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y * CELLS + gid.x, own = gid.y * (27 * CELLS) + gid.x;
    if (flags[n] != FLUID) return;
    float f[27];
    uint next[13];
    neighbours(beside, gid.y, gid.x, next);
    f[13] = float(a[own + 13 * CELLS]) * (1.0f / STORED);
    UNROLL for (uint k = 0; k < 13; k++) {
        uint q = 14 + k;
        f[q] = float(a[own + (26 - outgoing_slot(q)) * CELLS]) * (1.0f / STORED);
        f[26 - q] = float(a[next[k] + outgoing_slot(q) * CELLS]) * (1.0f / STORED);
    }
    collide(f, p, thickened(p, corner, n));
    if (CALM && calm[n] > 0) {                              // back to its own slow average, which sound does not have
        float4 air = moments(f), mean = slow[n] + MEMORY * (air - slow[n]);
        slow[n] = mean;
        for (uint q = 0; q < 27; q++) f[q] += calm[n] * (equilibrium(q, mean.w, mean.xyz) - equilibrium(q, air.w, air.xyz));
    }
    a[own + 13 * CELLS] = real(f[13] * STORED);
    UNROLL for (uint k = 0; k < 13; k++) {
        uint q = 14 + k;
        a[next[k] + outgoing_slot(q) * CELLS] = real(f[q] * STORED);
        a[own + (26 - outgoing_slot(q)) * CELLS] = real(f[26 - q] * STORED);
    }
    if (TALLY) add_fields(tally, n, moments(f));
}

// --- Walls ---------------------------------------------------------------------------------------

// A link: 16 bits for the share of it that lies in the air, 6 for the part, one for a wall between two cells of air, 16 + 16 for the normal. Pressure is some
// 200 times friction, so a normal that is off by half a degree would turn it into as much friction again.
inline float share(uint2 link) { return (float(link.x & 0xffff) + 0.5f) / 65536; }
inline uint part_of(uint2 link) { return link.x >> 16 & 63; }
inline bool is_thin(uint2 link) { return link.x >> 31; }           // air on both sides of the wall

inline float3 normal_of(uint2 link) {
    float2 e = float2(link.y & 0xffff, link.y >> 16) / 32767.0f - 1;
    float3 n(e, 1 - abs(e.x) - abs(e.y));
    if (n.z < 0) n.xy = (1 - abs(n.yx)) * select(float2(-1), float2(1), n.xy >= 0);
    return normalize(n);
}

inline bool moves(constant Wall& w) {
    return w.velocity[0] != 0 || w.velocity[1] != 0 || w.velocity[2] != 0 || w.rotation[0] != 0 || w.rotation[1] != 0 || w.rotation[2] != 0;
}

// A part that spins is frozen in shape, so its skin slides along itself and blows nothing through it.
inline float3 skin_velocity(constant Wall* walls, uint part, float3 where, float3 normal) {
    constant Wall& w = walls[part];
    float3 spin = cross(float3(w.rotation[0], w.rotation[1], w.rotation[2]), where - float3(w.centre[0], w.centre[1], w.centre[2]));
    return float3(w.velocity[0], w.velocity[1], w.velocity[2]) + spin - dot(spin, normal) * normal;
}

// Collides a cell at a wall and sends its populations, and writes what the walls send back to it. The wall
// may stand between two cells of air. Then each keeps only its own echo, and always in the same one of the
// link's two places: the place where a cell would find it by the usual turn is read by the other cell in this very step.
// `push` receives the momentum given to the walls and `press` the part of it along their normals. What a cell that touches
// the road and a body gives to the road goes into `tread` instead (along x): it is no force on the body, but the air has lost it.
inline float4 collide_at_wall(device real* a, const device uchar* flags, constant Params& p, constant Wall* walls,
                              const device uint* beside, const device int4* corner, const device uint2* links,
                              Near near, device float* gone, thread float* f, thread float3& push, thread float3& press, thread float& tread) {
    float before[27], back[27], made = 0, whole = 0;
    for (uint rest = near.cut; rest; rest &= rest - 1) { uint q = ctz(rest); before[q] = f[q]; }
    uint n = near.cell;
    Star star = star_of(beside, n);
    collide(f, p, thickened(p, corner, n));
    float4 air = moments(f);
    float3 centre = float3(corner[n / CELLS].xyz + within(n));
    push = press = float3(0);
    tread = 0;
    bool floor = near.part % EIGHTH == ROAD;                // a cell that touches the road alone
    // What a wall sends back is a blend of two steps and not quite what it got, so a gust makes or loses a little mass
    // there. A cell on the road takes the difference off its echoes. On a slanted wall that would be wrong: there some
    // mass does pass through each single cell and cancels along the wall, and tilted channels lost 5 % of their flow.
    uint thin = 0, k = near.first;
    for (uint rest = near.cut; rest; rest &= rest - 1, k++) {
        uint q = ctz(rest);
        uint2 link = links[k];
        float s = share(link), moving = 0;                  // a wall that stands still adds nothing: the equilibria are alike
        if (moves(walls[part_of(link)])) {
            float3 u = skin_velocity(walls, part_of(link), centre + s * float3(direction(q)), normal_of(link));
            moving = equilibrium(q, air.w, air.xyz) - equilibrium(26 - q, air.w, 2 * u - air.xyz);
        }
        back[q] = ((1 - s) * before[q] + s * (f[q] + f[26 - q]) - moving) / (1 + s);
        made += back[q] - (f[q] - moving);
        whole += weight(q);
        if (is_thin(link)) { thin |= 1 << q; gone[k] = f[q]; }                         // its place is taken, but a seam may want to know what left
    }
    for (uint q = 0; q < 27; q++) if (!(thin >> q & 1)) star.send(a, q, f[q]);
    k = near.first;
    for (uint rest = near.cut; rest; rest &= rest - 1, k++) {
        uint q = ctz(rest);
        float echo = floor ? back[q] - weight(q) / whole * made : back[q];
        a[star.keeper(q) + (thin >> q & 1 ? q : 26 - outgoing_slot(q)) * CELLS] = real(echo * STORED);
        if (!WEIGH) continue;
        uint2 link = links[k];
        if (floor || part_of(link) != ROAD) {
            float3 normal = normal_of(link), given = (f[q] + echo) * float3(direction(q));
            push += given;
            press += dot(given, normal) * normal;
        }
        else tread += (f[q] + echo) * direction(q).x;
    }
    return air;
}

// Shear of the air at the wall, du/dn, from the speed at the cell and the shear that its stresses carry:
// u(d) = w d + k d^2 / 2 and u'(d) = w + k d give w = 2 u(d) / d - u'(d).
inline float3 wall_shear(thread float* f, constant Params& p, float4 air, float3 wall, Skin skin) {
    float3 normal = skin.normal, u = air.xyz;
    to_central(f, u);
    float3 traction = float3(f[18] * normal.x + f[12] * normal.y + f[10] * normal.z,
                             f[12] * normal.x + f[6] * normal.y + f[4] * normal.z,
                             f[10] * normal.x + f[4] * normal.y + f[2] * normal.z);
    float3 slope = -3 / (p.tau * (1 + air.w)) * (traction - dot(traction, normal) * normal);
    float3 along = u - wall;
    along -= dot(along, normal) * normal;
    float d = max(skin.distance, 0.05f), trust = smoothstep(0.1f, 0.5f, d);
    return mix(slope, 2 * along / d - slope, trust);
}

kernel void sparse_near(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], constant Params& p [[buffer(2)]],
                        const device uint* beside [[buffer(3)]], const device int4* corner [[buffer(4)]],
                        device float* tally [[buffer(5)]], constant Wall* walls [[buffer(6)]], const device Near* list [[buffer(7)]],
                        const device uint2* links [[buffer(8)]], device float4* airs [[buffer(9)]], device float* load [[buffer(10)]],
                        const device Skin* skins [[buffer(11)]], device float* skin_sum [[buffer(12)]], device float2* treads [[buffer(24)]], device float* gone [[buffer(25)]],
                        uint i [[thread_position_in_grid]]) {
    Near near = list[i];
    uint n = near.cell;
    if (flags[n] != NEAR_WALL) return;
    float f[27], arrived[27];
    Star star = star_of(beside, n);
    for (uint q = 0; q < 27; q++) f[q] = star.arrives(a, q);
    uint k = near.first;
    for (uint rest = near.cut; rest; rest &= rest - 1, k++) {
        uint q = ctz(rest);
        if (is_thin(links[k])) f[26 - q] = float(a[star.keeper(q) + q * CELLS]) * (1.0f / STORED);      // its own echo, not its neighbour's
    }
    if (TALLY) for (uint q = 0; q < 27; q++) arrived[q] = f[q];
    float3 push, press;
    float tread;
    float4 air = collide_at_wall(a, flags, p, walls, beside, corner, links, near, gone, f, push, press, tread);
    airs[i] = air;
    float own = max(0.0f, 1 - float(near.part / EIGHTH) / 8);        // of the force; the rest is counted by the grid beside it
    if (WEIGH) for (uint k = 0; k < 3; k++) { load[6 * i + k] += own * push[k]; load[6 * i + 3 + k] += own * press[k]; }
    if (WEIGH) treads[i].x += own * tread;
    if (TALLY) {
        add_fields(tally, n, air);
        Skin skin = skins[i];
        float3 foot = float3(corner[n / CELLS].xyz + within(n)) - skin.distance * float3(skin.normal);
        float3 shear = (p.tau - 0.5f) / 3 * wall_shear(arrived, p, air, skin_velocity(walls, near.part % EIGHTH, foot, skin.normal), skin);
        float value[SKIN] = {air.w, air.w * air.w, shear.x, shear.y, shear.z, length(shear)};
        for (uint k = 0; k < SKIN; k++) skin_sum[SKIN * i + k] += value[k];
    }
}

struct Chunk { uint first, count; };

// Sums the push on some cells of one part: force, its share along the normals, moment about a point.
// While statistics are kept, the sums of a sample also go into the long ones.
kernel void sparse_gather(const device int4* corner [[buffer(4)]], const device Near* list [[buffer(7)]], device float* load [[buffer(10)]],
                          const device Skin* skins [[buffer(11)]], device float* whole [[buffer(13)]], const device Chunk* chunks [[buffer(14)]],
                          device float* sums [[buffer(15)]], constant float* about [[buffer(16)]], constant uint& keep [[buffer(20)]], device float2* treads [[buffer(24)]],
                          uint i [[thread_position_in_grid]]) {
    float3 push(0), press(0), twist(0), point(about[0], about[1], about[2]);
    for (uint j = chunks[i].first; j < chunks[i].first + chunks[i].count; j++) {
        float3 own(load[6 * j], load[6 * j + 1], load[6 * j + 2]);
        uint n = list[j].cell;
        float3 foot = float3(corner[n / CELLS].xyz + within(n)) - skins[j].distance * float3(skins[j].normal);
        push += own;
        press += float3(load[6 * j + 3], load[6 * j + 4], load[6 * j + 5]);
        twist += cross(foot - point, own);
        for (uint k = 0; k < 6; k++) { if (keep) whole[6 * j + k] += load[6 * j + k]; load[6 * j + k] = 0; }
        treads[j] = float2(0, treads[j].y + (keep ? treads[j].x : 0));
    }
    for (uint k = 0; k < 3; k++) { sums[9 * i + k] = push[k]; sums[9 * i + 3 + k] = press[k]; sums[9 * i + 6 + k] = twist[k]; }
}

// --- Faces of the coarsest grid: the same conditions as open_face and slip_face, over a list of cells ----

inline float left(const device real* a, const device uint* beside, uint q, uint n) {      // what left cell n in the step just taken
    return take(a, outgoing_slot(q), q > 13 ? next_to(beside, n, direction(q)) : n);
}

inline float4 left_moments(const device real* a, const device uint* beside, uint n) {
    float f[27];
    for (uint q = 0; q < 27; q++) f[q] = left(a, beside, q, n);
    return moments(f);
}

inline int3 inward() { int3 c(0); c[AXIS] = UPPER ? -1 : 1; return c; }

inline void enter(device real* a, const device uint* beside, uint q, uint ghost, float f) {
    put(a, outgoing_slot(q), q > 13 ? next_to(beside, ghost, direction(q)) : ghost, f);
}

kernel void sparse_open(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], constant Params& p [[buffer(2)]],
                        const device uint* beside [[buffer(3)]], const device float* outlet_excess [[buffer(17)]],
                        const device uint* list [[buffer(18)]], device float* slow [[buffer(23), function_constant(YIELD)]],
                        uint i [[thread_position_in_grid]]) {
    uint ghost = list[i], inside = next_to(beside, ghost, inward());
    if (flags[inside] > NEAR_WALL) return;
    float4 m = left_moments(a, beside, inside);
    float3 u = OUTLET ? m.xyz : float3(p.inlet[0], p.inlet[1], p.inlet[2]);
    if (YIELD) {                // sound that runs into the inlet has u' = -p' / (rho c): give way to it, and it does not come back
        slow[i] += MEMORY * (m.w - slow[i]);
        u[AXIS] -= (UPPER ? -1 : 1) * (m.w - slow[i]) / sqrt(3.0f);
    }
    float excess = OUTLET ? *outlet_excess : m.w;
    for (uint q = 0; q < 27; q++) {
        if (direction(q)[AXIS] != inward()[AXIS]) continue;
        float f = equilibrium(q, excess, u);
        if (OUTLET) f += left(a, beside, q, inside) - equilibrium(q, m.w, m.xyz);
        enter(a, beside, q, ghost, f);
    }
}

kernel void sparse_slip(device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]],
                        const device uint* list [[buffer(18)]], uint i [[thread_position_in_grid]]) {
    uint ghost = list[i], inside = next_to(beside, ghost, inward());
    int stride = AXIS == 0 ? 9 : AXIS == 1 ? 3 : 1;
    for (uint q = 0; q < 27; q++) {
        if (direction(q)[AXIS] != inward()[AXIS]) continue;
        enter(a, beside, q, ghost, left(a, beside, uint(int(q) - 2 * inward()[AXIS] * stride), inside));
    }
}

// Mean axial velocity one layer inside the outlet, 64 cells at a time and then over all.
kernel void sparse_outlet(const device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], const device uint* beside [[buffer(3)]],
                          const device uint* list [[buffer(18)]], device float2* rows [[buffer(19)]], constant uint& count [[buffer(20)]],
                          uint i [[thread_position_in_grid]]) {
    float2 sum(0);
    for (uint j = 64 * i; j < min(64 * i + 64, count); j++) {
        uint inside = next_to(beside, list[j], int3(-1, 0, 0));
        if (flags[inside] <= NEAR_WALL) sum += float2(left_moments(a, beside, inside).x, 1);
    }
    rows[i] = sum;
}

kernel void sparse_outlet_mean(constant Params& p [[buffer(2)]], device float* outlet_excess [[buffer(17)]],
                               const device float2* rows [[buffer(19)]], constant uint& count [[buffer(20)]], uint i [[thread_position_in_grid]]) {
    float2 sum(0);
    for (uint j = 0; j < (count + 63) / 64; j++) sum += rows[j];
    *outlet_excess = sqrt(3.0f) * (sum.x / sum.y - p.inlet[0]);
}

// --- State ---------------------------------------------------------------------------------------

// Equilibrium populations of a given (velocity, density excess), laid out for a first even step.
kernel void sparse_start(device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device float4* state [[buffer(18)]],
                         constant uint& first [[buffer(20)]], uint2 gid [[thread_position_in_grid]]) {
    uint n = (gid.y + first) * CELLS + gid.x;
    float4 air = state[gid.y * CELLS + gid.x];
    put(a, 13, n, equilibrium(13, air.w, air.xyz));
    for (uint q = 14; q < 27; q++) {
        put(a, 26 - q, n, equilibrium(q, air.w, air.xyz));
        put(a, q, next_to(beside, n, direction(q)), equilibrium(26 - q, air.w, air.xyz));
    }
}

// Velocity and density excess of the cells list[i].x; those at walls (list[i].y) have kept their own.
kernel void sparse_look(const device real* a [[buffer(0)]], constant Params& p [[buffer(2)]], const device uint* beside [[buffer(3)]],
                        const device float4* airs [[buffer(9)]], const device uint2* list [[buffer(18)]], device float4* out [[buffer(19)]],
                        uint i [[thread_position_in_grid]]) {
    float4 m = list[i].y != NONE ? airs[list[i].y] : left_moments(a, beside, list[i].x);
    m.xyz -= 0.5f * body_force(p) / (1 + m.w);
    out[i] = m;
}

// --- Seams between a grid and one with half its cell and time step -------------------------------

kernel void sparse_read(const device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], constant Params& p [[buffer(2)]],
                        const device uint* beside [[buffer(3)]], const device Near* walls [[buffer(7)]], const device uint2* links [[buffer(8)]],
                        const device float* gone [[buffer(25)]],
                        const device uint2* list [[buffer(18)]], device Note* notes [[buffer(19)]], uint i [[thread_position_in_grid]]) {
    float f[27];
    uint n = list[i].x;
    Star star = star_of(beside, n);
    for (uint q = 0; q < 27; q++) f[q] = star.left(a, q);
    if (list[i].y != NONE) {                                // through a thin wall nothing left: the cell kept it
        Near near = walls[list[i].y];
        for (uint q = 0, k = near.first; q < 27; q++) {
            if (!(near.cut >> q & 1)) continue;
            if (is_thin(links[k])) f[q] = gone[k];
            k++;
        }
    }
    float4 m = moments(f);
    float rho = 1 + m.w, o = 1 / p.tau;
    float3 u = m.xyz - 0.5f * body_force(p) / rho;
    to_central(f, u);
    // These stresses have been relaxed: C* = (1 - omega) C, and C = -rho strain / (3 omega).
    float strain = 3 * o / ((o - 1) * rho);
    float a_ = f[18] - f[6], b_ = f[18] - f[2];
    float3 d(0);
    for (uint turn = 0; turn < 2; turn++) {     // the second turn takes off the Galilean term
        float3 e = 3 * rho * (1 - 0.5f * o) * u * u * d;
        float xy = 0.5f * strain * (a_ + e.x - e.y), xz = 0.5f * strain * (b_ + e.x - e.z);
        d = float3(xy + xz, xz - 2 * xy, xy - 2 * xz) / 3;
    }
    device Note& note = notes[i];
    note.excess = m.w;
    note.shear[0] = strain * f[12]; note.shear[1] = strain * f[10]; note.shear[2] = strain * f[4];
    for (uint k = 0; k < 3; k++) { note.u[k] = u[k]; note.stretch[k] = d[k]; }
    for (uint k = 0; k < 7; k++) note.third[k] = f[THIRD[k]];
}

// Compact quadratic interpolation over a cube of eight cells (Kutscher, Geier & Krafczyk 2018, equations 79 to
// 103), as in seam_write of kernels.metal, but the polynomial is made once for all the cells it fills.
kernel void sparse_write(device real* a [[buffer(0)]], const device uchar* flags [[buffer(1)]], constant Params& p [[buffer(2)]],
                         const device uint* beside [[buffer(3)]], const device int4* corner [[buffer(4)]], constant Wall* walls [[buffer(6)]],
                         const device Near* list [[buffer(7)]], const device uint2* links [[buffer(8)]], const device Patch* patches [[buffer(18)]],
                         const device Note* notes [[buffer(19)]], device float* gone [[buffer(25)]], uint i [[thread_position_in_grid]]) {
    const device Patch& patch = patches[i];
    float3 mean(0), gx(0), gy(0), gz(0), xy(0), xz(0), yz(0), xyz(0);   // coefficients of u, v, w
    float3 shear_x(0), shear_y(0), shear_z(0), stretch(0);              // differences across the cube
    float scalar[8][8];                                                 // density excess and third-order cumulants of each corner
    for (uint k = 0; k < 8; k++) {
        const device Note& note = notes[patch.notes[k]];
        float3 s(k & 4 ? 1 : -1, k & 2 ? 1 : -1, k & 1 ? 1 : -1);
        float3 u(note.u[0], note.u[1], note.u[2]), shear(note.shear[0], note.shear[1], note.shear[2]);
        scalar[k][0] = note.excess;
        for (uint j = 0; j < 7; j++) scalar[k][j + 1] = note.third[j];
        mean += u / 8;
        gx += s.x * u / 4; gy += s.y * u / 4; gz += s.z * u / 4;
        xy += s.x * s.y * u / 2; xz += s.x * s.z * u / 2; yz += s.y * s.z * u / 2;
        xyz += s.x * s.y * s.z * u;
        shear_x += s.x * shear / 4; shear_y += s.y * shear / 4; shear_z += s.z * shear / 4;
        stretch += s * float3(note.stretch[0], note.stretch[1], note.stretch[2]) / 4;
    }
    float3 xx = 0.5f * float3(stretch.x, shear_x.x - xy.x, shear_x.y - xz.x);
    float3 yy = 0.5f * float3(shear_y.x - xy.y, stretch.y, shear_y.z - yz.y);
    float3 zz = 0.5f * float3(shear_z.y - xz.z, shear_z.z - yz.z, stretch.z);
    float cells = SINGLE ? 2.0f : 0.5f;                                 // cell of the target over cell of the source
    float3 force = body_force(p);

    for (uint t = 0; t < (SINGLE ? 1u : 8u); t++) {
        uint n = patch.target[t];
        if (n == NONE) continue;
        float3 at(patch.offset[0], patch.offset[1], patch.offset[2]);
        if (!SINGLE) at += 0.25f * float3(t & 4 ? 1 : -1, t & 2 ? 1 : -1, t & 1 ? 1 : -1);
        float excess = 0, f[27];
        for (uint q = 0; q < 27; q++) f[q] = 0;
        for (uint k = 0; k < 8; k++) {
            float3 weight = 0.5f + float3(k & 4 ? 1 : -1, k & 2 ? 1 : -1, k & 1 ? 1 : -1) * at;
            float part = weight.x * weight.y * weight.z;
            excess += part * scalar[k][0];
            for (uint j = 0; j < 7; j++) f[THIRD[j]] += part * cells * cells * scalar[k][j + 1];
        }
        float x = at.x, y = at.y, z = at.z;
        float3 u = mean - (xx + yy + zz) / 4 + x * gx + y * gy + z * gz + x * y * xy + x * z * xz + y * z * yz
                   + x * x * xx + y * y * yy + z * z * zz + x * y * z * xyz;
        float3 along_x = gx + y * xy + z * xz + 2 * x * xx + y * z * xyz;
        float3 along_y = gy + x * xy + z * yz + 2 * y * yy + x * z * xyz;
        float3 along_z = gz + x * xz + y * yz + 2 * z * zz + x * y * xyz;

        float stress = -(1 + excess) * p.tau / 3 * cells;               // C = -rho strain / (3 omega)
        float third = (along_x.x + along_y.y + along_z.z) / 3;
        f[0] = excess;
        f[9] = -0.5f * force.x; f[3] = -0.5f * force.y; f[1] = -0.5f * force.z;
        f[18] = excess / 3 + 2 * stress * (along_x.x - third);
        f[6] = excess / 3 + 2 * stress * (along_y.y - third);
        f[2] = excess / 3 + 2 * stress * (along_z.z - third);
        f[12] = stress * (along_x.y + along_y.x);
        f[10] = stress * (along_x.z + along_z.x);
        f[4] = stress * (along_y.z + along_z.y);
        from_cumulants(f, u);
        if (WALLED && patch.near[t] != NONE) {
            float3 push, press;
            float tread;
            collide_at_wall(a, flags, p, walls, beside, corner, links, list[patch.near[t]], gone, f, push, press, tread);
            continue;
        }
        collide(f, p, thickened(p, corner, n));
        Star star = star_of(beside, n);
        for (uint q = 0; q < 27; q++) star.send(a, q, f[q]);
    }
}

// --- What crosses a seam ---------------------------------------------------------------------------
//
// Interpolated states do not carry the same mass and momentum on both sides of a seam. Gusts smaller than a coarse cell
// push on the air through their mean square, and that push is lost where they are. So what is about to cross each
// coarse face of the seam is counted on both grids, and a coarse cell beside it is given the difference.
//
// A diagonal link goes round the corners by all of its ways alike, so that every face of an even flow carries the same,
// whatever the seam's shape. The 25 ways through a face are numbered by the link's steps a and b to the side and by which
// of them it takes before the face; sparse.py counts them in the same order.

struct Face {
    uint inside;            // the covered coarse cell; the coarse cell on the other side is one step away ...
    uint way;               // ... along x, y, z (0-2) or against them (3-5)
    uint fine[4];           // the fine cells behind the face
};

// A face of either grid with a wall near it. Some links there end in the wall and carry nothing across. In air at rest their
// share of the pressure would then be missing, and the two grids miss different shares.
struct WallFace {
    uint inside, way;
    uint real;              // the ways that lead from air to air
    uint account;
};

// So the coarse cell that is paid for such faces adds that share with its own pressure: `fill` per unit of its density excess,
// and `fixed` for a road that moves. The wall is charged with it (`booked`), because the links do not hold it.
struct Fill {
    uint cell, seat;        // the cell, and its place among those at walls or NONE
    float fill[4], fixed[4];
};

inline float4 through(const device real* a, const device uint* beside, uint n, uint way, uint real_ways) {
    int3 e(0), s(0), t(0);
    e[way % 3] = way < 3 ? 1 : -1; s[(way + 1) % 3] = 1; t[(way + 2) % 3] = 1;
    // The 9 cells round n on its side of the face and the 9 on the other: a link's two populations are both kept by the end further along.
    uint cells[2][9];
    int3 at = within(n);
    for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) {
        cells[0][3 * i + j + 4] = beyond(beside, n / CELLS, at + i * s + j * t);
        cells[1][3 * i + j + 4] = beyond(beside, n / CELLS, at + e + i * s + j * t);
    }
    float4 total(0);
    uint k = 0;
    for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) {
        int3 c = e + i * s + j * t;
        uint q = uint(13 + 9 * c.x + 3 * c.y + c.z), up = outgoing_slot(q) * CELLS, down = outgoing_slot(26 - q) * CELLS;
        float2 sum(0);
        for (int before = 0; before < (i ? 2 : 1); before++) for (int after = 0; after < (j ? 2 : 1); after++, k++) {
            if (!(real_ways >> k & 1)) continue;
            float part = i && j ? (before == after ? 1.0f / 3 : 1.0f / 6) : i || j ? 0.5f : 1.0f;
            uint keeper = q > 13 ? cells[1][3 * (i - before * i) + (j - after * j) + 4] : cells[0][3 * (-before * i) - after * j + 4];
            uint slot = keeper / CELLS * (27 * CELLS) + keeper % CELLS;
            sum += part * float2(a[slot + up], a[slot + down]);
        }
        total += float4((sum.x + sum.y) * float3(c), sum.x - sum.y);
    }
    return total * (1.0f / STORED);
}

constant uint EVERY = (1 << 25) - 1;

kernel void sparse_cross(const device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device Face* faces [[buffer(18)]],
                         device float4* pool [[buffer(19)]], uint i [[thread_position_in_grid]]) {
    Face face = faces[i];
    if (SINGLE) pool[i] -= through(a, beside, face.inside, face.way, EVERY);            // on the coarse grid
    else for (uint k = 0; k < 4; k++) pool[i] += through(a, beside, face.fine[k], face.way, EVERY) / 8;
}

kernel void sparse_cross_wall(const device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device WallFace* faces [[buffer(18)]],
                              device float4* pool [[buffer(19)]], uint i [[thread_position_in_grid]]) {
    WallFace face = faces[i];
    pool[face.account] += (SINGLE ? -1.0f : 1.0f / 8) * through(a, beside, face.inside, face.way, face.real);
}

kernel void sparse_fill(const device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device float4* airs [[buffer(9)]],
                        const device Fill* fills [[buffer(18)]], device float4* pool [[buffer(19)]], device float4* booked [[buffer(20)]],
                        constant uint& first [[buffer(21)]], uint i [[thread_position_in_grid]]) {
    Fill fill = fills[i];
    float excess = fill.seat == NONE ? left_moments(a, beside, fill.cell).w : airs[fill.seat].w;
    float4 filled(0);
    for (uint k = 0; k < 4; k++) filled[k] = fill.fill[k] * excess + fill.fixed[k];
    pool[first + i] += filled;
    booked[i] += filled;
}

struct Receiver {
    uint cell, first, count;                            // a coarse cell at the seam and its faces in the lists `whose` and `shares`
    uint cut;                                           // its links that a wall cuts
    float solve[10];                                    // upper half of the matrix from what is due to what each link gets
};

// Gives the coarse cells beside the seam `rate` of what they are owed, along the links that no wall cuts.
kernel void sparse_repay(device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device Receiver* cells [[buffer(18)]],
                         const device float4* pool [[buffer(19)]], constant float& rate [[buffer(20)]], const device uint* whose [[buffer(22)]],
                         const device float* shares [[buffer(23)]], uint i [[thread_position_in_grid]]) {
    Receiver cell = cells[i];
    float4 due(0);
    for (uint k = cell.first; k < cell.first + cell.count; k++) due += rate * shares[k] * pool[whose[k]];
    float4 give(0);                                         // for momentum along x, y, z and for mass
    for (uint row = 0, k = 0; row < 4; row++) for (uint column = row; column < 4; column++, k++) {
        give[row] += cell.solve[k] * due[column];
        if (column != row) give[column] += cell.solve[k] * due[row];
    }
    Star star = star_of(beside, cell.cell);
    for (uint q = 0; q < 27; q++) {
        if (cell.cut >> q & 1) continue;
        star.send(a, q, star.left(a, q) + weight(q) * (give.w + dot(float3(direction(q)), give.xyz)));
    }
}

// Takes what was paid out of the accounts, and with no rate everything: then they only measure. `owed` adds it up.
kernel void sparse_settle(device float4* pool [[buffer(19)]], constant float& rate [[buffer(20)]], device float4* owed [[buffer(21)]],
                          uint i [[thread_position_in_grid]]) {
    float4 now = rate > 0 ? rate * pool[i] : pool[i];
    pool[i] -= now;
    owed[i] += now;
}

// --- Turbulence of the oncoming air ---------------------------------------------------------------

struct Wave {
    packed_float3 speed;    // amplitude, across the wave: such waves have no divergence
    float phase;
    packed_float3 wave;     // wave number per cell
    float spare;
};

struct Stir { float moved, low, length, steps; uint count; };       // how far the pattern has gone, where the slab begins and how long it is, cells

// Air that crosses a slab leaves it with the velocities of a pattern that moves with it: each step gives its share.
kernel void sparse_stir(device real* a [[buffer(0)]], const device uint* beside [[buffer(3)]], const device int4* corner [[buffer(4)]],
                        const device uint* list [[buffer(18)]], const device Wave* waves [[buffer(19)]], constant Stir& stir [[buffer(20)]],
                        uint i [[thread_position_in_grid]]) {
    uint n = list[i];
    float3 at = float3(corner[n / CELLS].xyz + within(n)) + 0.5f, kick(0);
    float s = sinpi((at.x - stir.low) / stir.length), share = 2 * s * s / stir.steps;
    for (uint k = 0; k < stir.count; k++)
        kick += float3(waves[k].speed) * cos(dot(float3(waves[k].wave), at - float3(stir.moved, 0, 0)) + waves[k].phase);
    kick *= share;
    Star star = star_of(beside, n);
    for (uint q = 0; q < 27; q++) star.send(a, q, star.left(a, q) + 3 * weight(q) * dot(float3(direction(q)), kick));
}
