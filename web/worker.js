// © 2026 Ermis Tatsis. All rights reserved.
// Reads the car and builds the solver's grid away from the page, which stays responsive.
import { distances, tunnel, withDiscs, RIM } from './tunnel.js';
import { carFrom, gridOf, skin } from './shape.js';
import { ownCar } from './mask.js';

let mask, near;

onmessage = async ({ data }) => {
    const { id, what } = data;
    try {
        if (what === 'car') {
            const read = data.file ? carFrom(data.file, data) : null, own = read ? gridOf(read) : await ownCar();
            if (!own) throw new Error('no car');
            const made = withDiscs(own);
            if (!made.solid.includes(1)) throw new Error('No solid cells were found inside this model.');
            mask = made, near = distances(mask);
            let first = made.shape[0], last = 0;
            const slab = made.shape[1] * made.shape[2];
            made.solid.forEach((s, n) => { if (s) { const x = Math.floor(n / slab); first = Math.min(first, x), last = Math.max(last, x); } });
            const surface = skin(near, mask.cell, RIM);
            postMessage({ id, car: { shape: made.shape, cell: made.cell, wheels: made.wheels, cartridge: made.cartridge, leaking: made.leaking ?? 0,
                unit: read?.unit, size: read?.size ?? made.shape.map(n => n * made.cell), metres: (last + 1 - first) * made.cell, surface } }, [surface.data.buffer]);
        } else {
            const { labels, distance, ...spec } = tunnel(mask, near, data.coarsen, mask.wheels);
            postMessage({ id, spec }, [spec.cells.buffer, spec.near.buffer, spec.links.buffer]);
        }
    } catch (error) {
        postMessage({ id, error: error.message });
    }
};
