// © 2026 Ermis Tatsis. All rights reserved.
// The picture: textures of the air and the car, a camera that orbits, and one draw call (view.wgsl).

const BOX = { ahead: 0.12, behind: 1.25, aside: 0.28, above: 0.35 };        // drawn air round the car, in car lengths
const HOME = { yaw: -0.68, pitch: 0.43, away: 0.58, target: [0.168, 0, 0.018] }, ANGLE = 29;
export const RAMPS = {
    speed: ['#0e3d7e', '#1b64be', '#338ced', '#84b9f3', '#e8f3ff'],         // still to fast, one hue
    pressure: ['#1757ac', '#338ced', '#9dc8f7', '#c9cbd0', '#f3a9a0', '#eb6263', '#b52a2c'],        // suction, none, push
};
export const RANGE = [0, 1.2, -0.6, 0.6];
const LOOKS = { dark: { sky: [0.010, 0.014, 0.022], road: [0.030, 0.036, 0.046], line: 0.55 }, light: { sky: [0.60, 0.64, 0.70], road: [0.52, 0.55, 0.60], line: -0.22 } };

const unit = v => v.map(c => c / Math.hypot(...v));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export class View {
    static async make({ device }, canvas) {
        const view = new View(), format = navigator.gpu.getPreferredCanvasFormat();
        Object.assign(view, { device, canvas, camera: structuredClone(HOME) });
        view.context = canvas.getContext('webgpu');
        view.context.configure({ device, format, alphaMode: 'opaque' });
        const module = device.createShaderModule({ code: await (await fetch(new URL('view.wgsl', import.meta.url))).text() });
        view.pipeline = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format }] } });
        view.scene = device.createBuffer({ size: 15 * 16 + 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        view.box = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        view.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        view.shades = device.createTexture({ size: [256, 2], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const pixels = new Uint8Array(256 * 2 * 4);
        Object.values(RAMPS).forEach((stops, row) => {
            const colours = stops.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
            for (let i = 0; i < 256; i++) {
                const at = i / 255 * (stops.length - 1), k = Math.min(Math.floor(at), stops.length - 2);
                pixels.set([...colours[k].map((c, j) => Math.round(c + (at - k) * (colours[k + 1][j] - c))), 255], 4 * (256 * row + i));
            }
        });
        device.queue.writeTexture({ texture: view.shades }, pixels, { bytesPerRow: 1024 }, [256, 2]);
        return view;
    }

    #texture(size, format, usage) {
        return this.device.createTexture({ size, dimension: '3d', format, usage: GPUTextureUsage.TEXTURE_BINDING | usage });
    }

    setCar(car) {
        this.car?.texture.destroy();
        const { data, shape, low, cell } = car.surface, texture = this.#texture(shape, 'r16float', GPUTextureUsage.COPY_DST);
        this.device.queue.writeTexture({ texture }, data, { bytesPerRow: 2 * shape[0], rowsPerImage: shape[1] }, shape);
        this.car = { ...car, texture, low, cell, high: low.map((v, k) => v + shape[k] * cell) };
        this.camera.target[1] = car.shape[1] * car.cell / 2;
    }

    // Cells of the drawn box round a car of this many cells: [corner, size].
    static boxOf({ corner, blocks, length, shape }) {
        const low = corner.map((c, k) => Math.max(1, c - Math.floor([BOX.ahead, BOX.aside, 0][k] * length)));
        const high = corner.map((c, k) => Math.min(shape[k] - 1, c + blocks[k] + Math.floor([BOX.behind, BOX.aside, BOX.above][k] * length)));
        return [low, high.map((h, k) => h - low[k])];
    }

    setLattice(lattice) {
        this.release();
        const { spec } = lattice, [corner, size] = View.boxOf(spec), { device } = this;
        const air = this.#texture(size, 'rgba16float', GPUTextureUsage.STORAGE_BINDING), flow = this.#texture(size, 'rgba16float', GPUTextureUsage.STORAGE_BINDING);
        const mean = device.createBuffer({ size: 4 * size[0] * size[1] * size[2], usage: GPUBufferUsage.STORAGE });
        const box = { binding: 1, resource: { buffer: this.box } };
        const groups = [
            device.createBindGroup({ layout: lattice.lookLayout, entries: [box, { binding: 2, resource: { buffer: mean } }, { binding: 3, resource: air.createView() }] }),
            device.createBindGroup({ layout: lattice.vortexLayout, entries: [box, { binding: 3, resource: flow.createView() }, { binding: 4, resource: air.createView() }] })];
        const drawn = device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: this.scene } }, { binding: 1, resource: flow.createView() }, { binding: 2, resource: this.car.texture.createView() },
            { binding: 3, resource: this.shades.createView() }, { binding: 4, resource: this.sampler }] });
        const low = corner.map((c, k) => (c - spec.corner[k]) * spec.cell), high = low.map((v, k) => v + size[k] * spec.cell);
        this.air = { lattice, corner, size, low, high, held: [air, flow, mean], groups, drawn };
    }

    // m along the slice's axis for `at` from 0 to 1; half-way across is the middle of the car.
    placeOf({ axis, at }) {
        const { low, high } = this.air, middle = this.camera.target[1], reach = Math.min(middle - low[1], high[1] - middle);
        return axis === 1 ? middle + (2 * at - 1) * reach : low[axis] + at * (high[axis] - low[axis]);
    }

    release() { this.air?.held.forEach(h => h.destroy()); this.air = null; }

    home() { this.camera = { ...structuredClone(HOME), target: [HOME.target[0], this.camera.target[1], HOME.target[2]] }; }

    orbit(yaw, pitch, zoom = 1) {
        const c = this.camera;
        c.yaw += yaw, c.pitch = Math.min(Math.max(c.pitch + pitch, 0.03), 1.5), c.away = Math.min(Math.max(c.away * zoom, 0.12), 1.6);
    }

    // `blend` is the share of the new pressure in its average; `show` is { vortices, least, slice, pressure, theme }.
    draw({ blend, road, show }) {
        const { device, air, car, camera, canvas } = this, { spec } = air.lattice;
        const box = new ArrayBuffer(48), whole = new Uint32Array(box), real = new Float32Array(box);
        whole.set(air.corner), whole.set(air.size, 4), real[3] = blend, real[7] = 1 / spec.latticeSpeed, real[8] = spec.length;
        device.queue.writeBuffer(this.box, 0, box);

        const wide = canvas.width / canvas.height, away = camera.away * Math.max(1, 1.75 / wide), flat = Math.cos(camera.pitch);
        const back = [Math.sin(camera.yaw) * flat, -Math.cos(camera.yaw) * flat, Math.sin(camera.pitch)];
        const eye = camera.target.map((t, k) => t + away * back[k]), forward = back.map(v => -v);
        const right = unit(cross(forward, [0, 0, 1])), up = cross(right, forward), look = LOOKS[show.theme], { slice } = show;
        const wheels = car.wheels.slice(0, 8), end = car.cartridge ?? [9, 0, 0];
        device.queue.writeBuffer(this.scene, 0, new Float32Array([
            ...eye, Math.tan(ANGLE * Math.PI / 360), ...forward, wide, ...right, show.least, ...up, show.vortices ? 0.82 : 0, ...unit([-0.45, -0.55, 0.85]), 0.8,
            ...air.low, spec.cell, ...air.high, show.pressure ? 1 : 0, ...car.low, car.cell, ...car.high, road, ...look.sky, look.line, ...look.road, 0, ...RANGE,
            slice ? slice.axis : -1, slice ? this.placeOf(slice) : 0, 0.92, wheels.length, canvas.width, canvas.height, 0, 0, ...end, 0.0095,
            ...wheels.flatMap(w => [w.x, w.y, w.z, w.radius, w.width, 0, 0, 0])]));

        const encoder = device.createCommandEncoder();
        if (blend > 0) {
            const pass = encoder.beginComputePass();
            air.lattice.look(pass, air.groups, air.size);
            pass.end();
        }
        const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, air.drawn);
        pass.draw(3);
        pass.end();
        device.queue.submit([encoder.finish()]);
    }
}
