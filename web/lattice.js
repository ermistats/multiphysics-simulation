// © 2026 Ermis Tatsis. All rights reserved.
// The solver on WebGPU: src/sim4stem/cfd/lattice.py for one uniform grid, kernels in lattice.wgsl.
// Works on what tunnel.js or check.js describe: { shape, cells, near, links, walls, faces, ... }.

const DIRECTIONS = [...Array(27).keys()].map(q => [Math.floor(q / 9) - 1, Math.floor(q / 3) % 3 - 1, q % 3 - 1]);
export const FACES = ['x-', 'x+', 'y-', 'y+', 'z-', 'z+'];
export const GHOST = 2, SOLID = 16;

const ROW = 65535;                          // work groups in one dispatch, the least every WebGPU allows
export const bytesPerCell = half => 27 * (half ? 2 : 4) + 2;

export class Lattice {
    static async make(device, spec, half) {
        const made = new Lattice();
        await made.#build(device, spec, half);
        return made;
    }

    async #build(device, spec, half) {
        Object.assign(this, { device, spec, half, time: 0, counted: 0 });
        const [nx, ny, nz] = spec.shape, count = nx * ny * nz, groups = Math.ceil(count / 256), rows = Math.ceil(groups / ROW), usage = GPUBufferUsage;
        this.count = count;
        device.pushErrorScope('validation');
        device.pushErrorScope('out-of-memory');
        const room = (size, extra = 0) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: usage.STORAGE | usage.COPY_DST | usage.COPY_SRC | extra });
        const filled = data => {
            const buffer = room(data.byteLength);
            device.queue.writeBuffer(buffer, 0, data);
            return buffer;
        };
        const params = new Float32Array(12), walls = new Float32Array(16 * 12);
        params.set([...(spec.force ?? [0, 0, 0]), 3 * spec.viscosity + 0.5, ...(spec.inlet ?? [0, 0, 0]), 18 * Math.SQRT2 * (spec.smagorinsky ?? 0) ** 2,
            nx - 1 - (spec.sponge ?? 0), Math.max(spec.sponge ?? 0, 1), 3 * (spec.spongeViscosity ?? 0), spec.noise ?? 0]);
        spec.walls.forEach((w, i) => [w.velocity, w.rotation, w.centre].forEach((v, k) => walls.set(v ?? [0, 0, 0], 12 * i + 4 * k)));
        this.linkCount = spec.links.length / 2;
        const batches = Math.max(1, Math.ceil(this.linkCount / 256));
        const buffers = this.buffers = [
            room(27 * count * (half ? 2 : 4)), filled(spec.cells),
            device.createBuffer({ size: 48, usage: usage.UNIFORM | usage.COPY_DST }), device.createBuffer({ size: 768, usage: usage.UNIFORM | usage.COPY_DST }),
            room(8 * (ny + 1)), filled(spec.near), filled(spec.links), room(4 * this.linkCount), room(16 * batches),
            device.createBuffer({ size: 256 * rows, usage: usage.UNIFORM | usage.COPY_DST })];
        device.queue.writeBuffer(buffers[2], 0, params);
        device.queue.writeBuffer(buffers[3], 0, walls);
        for (let i = 0; i < rows; i++) device.queue.writeBuffer(buffers[9], 256 * i, new Uint32Array([i * ROW * 256]));
        const layout = device.createBindGroupLayout({ entries: buffers.map((_, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE,
            buffer: { type: [1, 5, 6].includes(binding) ? 'read-only-storage' : [2, 3, 9].includes(binding) ? 'uniform' : 'storage', hasDynamicOffset: binding === 9 } })) });
        this.group = device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer, size: binding === 9 ? 16 : undefined } })) });
        this.stateLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
        const visibility = GPUShaderStage.COMPUTE, box = { binding: 1, visibility, buffer: { type: 'uniform' } };
        const drawn = { binding: 3, visibility, storageTexture: { format: 'rgba16float', viewDimension: '3d' } };
        this.lookLayout = device.createBindGroupLayout({ entries: [box, { binding: 2, visibility, buffer: { type: 'storage' } }, drawn] });
        this.vortexLayout = device.createBindGroupLayout({ entries: [box, drawn, { binding: 4, visibility, texture: { viewDimension: '3d' } }] });

        const head = half ? 'enable f16;\nalias real = f16;\nconst STORED = 32768.0;\n' : 'alias real = f32;\nconst STORED = 1.0;\n';
        const source = await (await fetch(new URL('lattice.wgsl', import.meta.url))).text();
        const module = device.createShaderModule({ code: head + source });
        const base = { NX: nx, NY: ny, NZ: nz, DISTANCES: spec.distances ? 1 : 0, NEAR: spec.near.length, LINKS: this.linkCount };
        const pipeline = (entryPoint, constants = {}, extra = []) => device.createComputePipelineAsync({
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout, ...extra] }), compute: { module, entryPoint, constants: { ...base, ...constants } } });
        const kept = {}, both = (name, constants, extra) => kept[name + JSON.stringify(constants)] ??= Promise.all([0, 1].map(ODD => pipeline(name, { ...constants, ODD }, extra)));

        const plan = [];
        for (let i = 0; i < rows; i++) plan.push(['step', {}, [Math.min(ROW, groups - i * ROW)], i]);
        if (spec.near.length) plan.push(['step_near', {}, [Math.ceil(spec.near.length / 64)]]);
        if (spec.faces[1] === 'outlet') plan.push(['outlet_rows', {}, [Math.ceil(ny / 8)]], ['outlet_mean', {}, [1]]);
        spec.faces.forEach((kind, i) => {           // x first, so that edges mirror finished ghosts
            const across = [nz, ny, nx].filter((_, k) => k !== 2 - (i >> 1)).map(n => Math.ceil(n / 8));
            const which = { AXIS: i >> 1, UPPER: i & 1, OUTLET: kind === 'outlet' ? 1 : 0 };
            if (kind === 'inlet' || kind === 'outlet') plan.push(['open_face', which, across]);
            if (kind === 'slip') plan.push(['slip_face', which, across]);
        });
        const work = plan.map(([name, constants, size, row = 0]) => both(name, constants).then(made => ({ made, size, first: [256 * row] })));
        const others = [both('wall_links'), pipeline('sum_links'), pipeline('start'), pipeline('initialise', {}, [this.stateLayout]),
            both('observe', {}, [this.stateLayout]), both('look_round', {}, [this.lookLayout]), pipeline('vortices', {}, [this.vortexLayout])];
        this.plan = await Promise.all(work);
        [this.wallLinks, this.sumLinks, this.start, this.initialise, this.observing, this.looking, this.vortices] = await Promise.all(others);
        this.batches = batches;
        const memory = await device.popErrorScope(), wrong = await device.popErrorScope();
        if (memory || wrong) {
            this.destroy();
            throw new Error(memory ? 'memory' : wrong.message);
        }
    }

    destroy() { this.buffers?.forEach(b => b.destroy()); }

    #submit(encode) {
        const encoder = this.device.createCommandEncoder();
        encode(encoder);
        this.device.queue.submit([encoder.finish()]);
    }

    // Start again: from uniform wind with a little noise, or from (velocity, density excess) per cell.
    reset(state) {
        this.time = this.counted = 0;
        const buffer = state && this.device.createBuffer({ size: state.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        if (state) this.device.queue.writeBuffer(buffer, 0, state);
        this.#submit(encoder => {
            encoder.clearBuffer(this.buffers[7]);
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, this.group, [0]);
            if (state) pass.setBindGroup(1, this.device.createBindGroup({ layout: this.stateLayout, entries: [{ binding: 0, resource: { buffer } }] }));
            pass.setPipeline(state ? this.initialise : this.start);
            pass.dispatchWorkgroups(Math.ceil(this.spec.shape[1] * this.spec.shape[2] / 256), this.spec.shape[0]);
            pass.end();
        });
        buffer?.destroy();
    }

    steps(count, withForce = true) {
        this.#submit(encoder => {
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, this.group, [0]);
            for (let i = 0; i < count; i++) {
                const odd = this.time++ % 2;
                for (const { made, size, first } of this.plan) {
                    pass.setBindGroup(0, this.group, first);
                    pass.setPipeline(made[odd]);
                    pass.dispatchWorkgroups(...size);
                }
                if (withForce && this.linkCount) {
                    pass.setPipeline(this.wallLinks[odd]);
                    pass.dispatchWorkgroups(Math.ceil(this.linkCount / 64));
                }
            }
            pass.end();
        });
        if (withForce) this.counted += count;
    }

    // Mean force on the car, in lattice units, over the steps since the last call.
    async force() {
        const size = 16 * this.batches, over = this.counted;
        const held = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        this.counted = 0;
        this.#submit(encoder => {
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, this.group, [0]);
            pass.setPipeline(this.sumLinks);
            pass.dispatchWorkgroups(Math.ceil(this.batches / 8));
            pass.end();
            encoder.copyBufferToBuffer(this.buffers[8], 0, held, 0, size);
            encoder.clearBuffer(this.buffers[7]);
        });
        await held.mapAsync(GPUMapMode.READ);
        const parts = new Float32Array(held.getMappedRange()), sum = [0, 0, 0];
        for (let i = 0; i < parts.length; i++) if (i % 4 < 3) sum[i % 4] += parts[i];
        held.destroy();
        return sum.map(s => s / over);
    }

    // (velocity, density excess) of every cell, for the checks.
    async observe() {
        const size = 16 * this.count, usage = GPUBufferUsage;
        const buffer = this.device.createBuffer({ size, usage: usage.STORAGE | usage.COPY_SRC });
        const held = this.device.createBuffer({ size, usage: usage.MAP_READ | usage.COPY_DST });
        this.#submit(encoder => {
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, this.group, [0]);
            pass.setBindGroup(1, this.device.createBindGroup({ layout: this.stateLayout, entries: [{ binding: 0, resource: { buffer } }] }));
            pass.setPipeline(this.observing[(this.time + 1) % 2]);
            pass.dispatchWorkgroups(Math.ceil(this.spec.shape[1] * this.spec.shape[2] / 256), this.spec.shape[0]);
            pass.end();
            encoder.copyBufferToBuffer(buffer, 0, held, 0, size);
        });
        await held.mapAsync(GPUMapMode.READ);
        const field = new Float32Array(held.getMappedRange()).slice();
        held.destroy(), buffer.destroy();
        return field;
    }

    // Fill the picture's textures: view.js holds them and their two bind groups.
    look(pass, groups, size) {
        const across = size.map(n => Math.ceil(n / 4));
        pass.setBindGroup(0, this.group, [0]);
        [this.looking[(this.time + 1) % 2], this.vortices].forEach((pipeline, i) => {
            pass.setPipeline(pipeline);
            pass.setBindGroup(1, groups[i]);
            pass.dispatchWorkgroups(...across);
        });
    }
}

// Flags, wall distances, near cells and wall links from labels: 0 in the air, i + 1 in the solid that
// moves like walls[i]. `distance` is in 1/64 cell. `on` lists the labels whose force is wanted.
export function pack({ shape, labels, distance, faces, on = [] }) {
    const [nx, ny, nz] = shape, count = nx * ny * nz, strides = [ny * nz, nz, 1];
    const flags = new Uint8Array(count), near = new Uint8Array(count);
    for (let n = 0; n < count; n++) if (labels[n]) flags[n] = labels[n] + SOLID - 1, near[n] = 1;
    const along = (axis, visit) => {                // visit(start, stride, length) for each line of cells
        const [u, v] = [0, 1, 2].filter(k => k !== axis);
        for (let i = 0; i < shape[u]; i++) for (let j = 0; j < shape[v]; j++) visit(i * strides[u] + j * strides[v], strides[axis], shape[axis]);
    };
    for (let axis = 0; axis < 3; axis++) for (const end of [0, 1]) {
        if (faces[2 * axis + end] === 'periodic') continue;
        along(axis, (start, stride, length) => { const n = start + end * (length - 1) * stride; if (flags[n] < SOLID) flags[n] = GHOST; });
    }
    for (let axis = 0; axis < 3; axis++) along(axis, (start, stride, length) => {
        let before = near[start + (length - 1) * stride];
        const first = near[start];
        for (let i = 0, n = start; i < length; i++, n += stride) {
            const here = near[n], next = i + 1 < length ? near[n + stride] : first;
            near[n] = here | before | next;
            before = here;
        }
    });
    let nearCount = 0, fluid = 0;
    for (let n = 0; n < count; n++) {
        if (near[n] && !flags[n]) flags[n] = 1, nearCount++;
        if (flags[n] < GHOST) fluid++;
    }
    const list = new Uint32Array(nearCount), cells = new Uint32Array(Math.ceil(count / 2));
    for (let n = 0, i = 0; n < count; n++) {
        if (flags[n] === 1) list[i++] = n;
        const d = distance ? (labels[n] ? Math.min(Math.max(distance[n], -127), 0) : Math.min(Math.max(distance[n], 6), 127)) : 0;
        cells[n >> 1] |= (flags[n] | (d & 0xff) << 8) << 16 * (n & 1);
    }
    const links = [], wanted = new Uint8Array(256);
    on.forEach(label => { wanted[label] = 1; });
    if (on.length) for (let i = 0; i < nearCount; i++) {
        const n = list[i], x = Math.floor(n / strides[0]), y = Math.floor(n / nz) % ny, z = n % nz;
        for (let q = 0; q < 27; q++) {
            const [cx, cy, cz] = DIRECTIONS[q];
            const next = ((x + cx + nx) % nx * ny + (y + cy + ny) % ny) * nz + (z + cz + nz) % nz;
            if (wanted[labels[next]]) links.push(q > 13 ? next : n, q);
        }
    }
    return { cells, near: list, links: new Uint32Array(links), fluid };
}
