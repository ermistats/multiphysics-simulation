// © 2026 Ermis Tatsis. All rights reserved.
// Cars as packed cells, written by export.py: your own car, which stays on this computer, and the block that check.html measures.

export async function inflate(text) {
    const packed = Uint8Array.from(atob(text), c => c.charCodeAt(0));
    return new Uint8Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
}

const OWN = 'private/car.json', BLOCK = 'check.json';

// null if there is no car of your own beside the page.
export const ownCar = () => unpack(OWN).catch(() => null);
export const checkBlock = () => unpack(BLOCK);

async function unpack(name) {
    const { mask, ...car } = await (await fetch(new URL(name, import.meta.url))).json();
    const bits = await inflate(mask), solid = new Uint8Array(car.shape.reduce((a, b) => a * b));
    for (let n = 0; n < solid.length; n++) solid[n] = bits[n >> 3] >> (7 - n % 8) & 1;
    return { ...car, solid };
}
