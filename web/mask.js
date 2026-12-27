// © 2026 Ermis Tatsis. All rights reserved.
// The generated test car, from testcar.json (written by export.py).

export async function inflate(text) {
    const packed = Uint8Array.from(atob(text), c => c.charCodeAt(0));
    return new Uint8Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
}

export async function testCar() {
    const { mask, ...car } = await (await fetch(new URL('testcar.json', import.meta.url))).json();
    const bits = await inflate(mask), solid = new Uint8Array(car.shape.reduce((a, b) => a * b));
    for (let n = 0; n < solid.length; n++) solid[n] = bits[n >> 3] >> (7 - n % 8) & 1;
    return { ...car, solid };
}
