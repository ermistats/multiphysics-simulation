// © 2026 Ermis Tatsis. All rights reserved.

// { device, half, most } or null. `half`: 16-bit storage works. `most`: bytes one buffer may hold.
export async function openGpu() {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits, half = adapter.features.has('shader-f16');
    const device = await adapter.requestDevice({ requiredFeatures: half ? ['shader-f16'] : [], requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
    return { device, half, most: Math.min(maxBufferSize, maxStorageBufferBindingSize) };
}
