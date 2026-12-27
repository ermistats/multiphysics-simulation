// © 2026 Ermis Tatsis. All rights reserved.
// One ray per pixel through the car's signed distance and the air round it: src/sim4stem/figures/render.metal
// as a fragment shader, with a slice through the air and marks on the wheels and the road that move with them.

struct Scene {
    eye: vec4f, forward: vec4f, right: vec4f, up: vec4f, light: vec4f,  // m; w: tan(half angle), aspect, least Q drawn, vortex opacity, step in cells
    flow_low: vec4f, flow_high: vec4f,                                  // m; w: cell, 1 to colour the car by pressure
    car_low: vec4f, car_high: vec4f,                                    // m; w: cell of the car's grid, distance the road has moved
    sky: vec4f, road: vec4f,                                            // w: brightness of the road's lines, unused
    range: vec4f,                                                       // colour limits: speed low, high, pressure low, high
    slice: vec4f,                                                       // axis (-1 for none), place in m, opacity; number of wheels
    size: vec4f,                                                        // pixels
    cartridge: vec4f,                                                   // m, where it leaves the body; radius
    wheels: array<vec4f, 16>,                                           // x, y, z, radius; then width
}

@group(0) @binding(0) var<uniform> s: Scene;
@group(0) @binding(1) var air: texture_3d<f32>;         // Q, speed / U, Cp, 1 in the air
@group(0) @binding(2) var car: texture_3d<f32>;         // signed distance, mm
@group(0) @binding(3) var shades: texture_2d<f32>;      // row 0: speed, row 1: pressure
@group(0) @binding(4) var smooth_: sampler;

fn span(eye: vec3f, ray: vec3f, low: vec3f, high: vec3f) -> vec2f {
    let a = (low - eye) / ray;
    let b = (high - eye) / ray;
    let near = min(a, b);
    let far = max(a, b);
    return vec2f(max(max(near.x, max(near.y, near.z)), 0.0), min(far.x, min(far.y, far.z)));
}

fn air_at(p: vec3f) -> vec4f { return textureSampleLevel(air, smooth_, (p - s.flow_low.xyz) / (s.flow_high.xyz - s.flow_low.xyz), 0); }

fn body(p: vec3f) -> f32 {
    let inside = clamp(p, s.car_low.xyz, s.car_high.xyz);
    return 1e-3 * textureSampleLevel(car, smooth_, (inside - s.car_low.xyz) / (s.car_high.xyz - s.car_low.xyz), 0).x + distance(p, inside);
}

fn body_slope(p: vec3f, reach: f32) -> vec3f {
    let e = vec2f(reach, 0);
    return normalize(vec3f(body(p + e.xyy) - body(p - e.xyy), body(p + e.yxy) - body(p - e.yxy), body(p + e.yyx) - body(p - e.yyx)) + 1e-12);
}

// The steps of the cells fade with the distance from the surface, so a flat side takes its direction
// from 2 mm outside. Edges and thin plates, where the two directions differ, keep their own.
fn body_normal(p: vec3f) -> vec3f {
    let near = body_slope(p, 1.5 * s.car_low.w);
    let far = body_slope(p + 2e-3 * near, 3 * s.car_low.w);
    return normalize(mix(near, far, smoothstep(0.5, 0.8, dot(near, far))));
}

fn shadow(p: vec3f) -> f32 {
    var lit = 1.0;
    var t = 2e-3;
    for (var i = 0; i < 40 && t < 0.2; i++) {
        let d = body(p + t * s.light.xyz);
        if (d < 5e-5) { return 0; }
        lit = min(lit, 14 * d / t);
        t += clamp(d, 1e-3, 0.02);
    }
    return lit;
}

fn open_sky(p: vec3f, normal: vec3f) -> f32 {
    var closed = 0.0;
    var weight = 1.0;
    for (var i = 1; i <= 5; i++) {
        let reach = 1.6e-3 * f32(i * i);
        let free = min(body(p + reach * normal), p.z + reach * normal.z);
        closed += weight * max(reach - free, 0.0) / reach;
        weight *= 0.72;
    }
    return clamp(1 - 0.42 * closed, 0.0, 1.0);
}

fn colour(row: f32, value: f32, low: f32, high: f32) -> vec3f {
    let kept = textureSampleLevel(shades, smooth_, vec2f(0.5 / 256 + 255.0 / 256 * clamp((value - low) / (high - low), 0.0, 1.0), (row + 0.5) / 2), 0).xyz;
    return pow(kept, vec3f(2.2));          // to linear light
}

fn lit(base: vec3f, normal: vec3f, ray: vec3f, sun: f32, sky: f32, shine: f32) -> vec3f {
    let half_way = normalize(s.light.xyz - ray);
    let direct = max(dot(normal, s.light.xyz), 0.0) * sun;
    let around = (0.62 + 0.38 * normal.z) * sky;
    let edge = pow(1 - max(-dot(normal, ray), 0.0), 4.0);
    return base * (0.85 * direct + 0.42 * around) + shine * (pow(max(dot(normal, half_way), 0.0), 48.0) * sun + 0.35 * edge * sky);
}

// The car's paint and shine. The wheels carry light marks, drawn on so that their turning can be seen.
fn paint(p: vec3f) -> vec4f {
    for (var i = 0u; i < u32(s.slice.w); i++) {
        let w = s.wheels[2 * i];
        let arm = vec2f(p.x - w.x, p.z - w.z);
        let r = length(arm);
        if (r < w.w + 1e-3 && abs(p.y - w.y) < s.wheels[2 * i + 1].x / 2 + 1e-3) {
            let turn = fract((atan2(arm.y, arm.x) - s.car_high.w / w.w) / 6.2831853 * 6);
            let mark = smoothstep(0.42, 0.45, turn) * smoothstep(0.58, 0.55, turn) * step(0.35 * w.w, r);
            return vec4f(mix(vec3f(0.035, 0.038, 0.045), vec3f(0.45), mark), 0.3);
        }
    }
    if (p.x > s.cartridge.x && distance(p.yz, s.cartridge.yz) < s.cartridge.w) { return vec4f(0.55, 0.42, 0.16, 0.55); }
    return vec4f(0.62, 0.65, 0.70, 0.25);
}

fn sliced(p: vec3f) -> vec4f {
    let here = air_at(p);
    if (here.w < 0.5) { return vec4f(0); }
    let speed = here.y / here.w;
    let edge = min(p - s.flow_low.xyz, s.flow_high.xyz - p) / s.flow_low.w;
    let fade = smoothstep(0.0, 12.0, min(edge.x, min(edge.y, select(edge.z, s.flow_high.z / s.flow_low.w, p.z < 0.5 * s.flow_high.z))));
    return vec4f(colour(0, speed, 0.0, s.range.y), s.slice.z * fade);
}

@vertex fn corners(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1) * 4 - 1, f32(i >> 1) * 4 - 1, 0, 1);
}

@fragment fn draw(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let at = pixel.xy / s.size.xy * 2 - 1;
    let ray = normalize(s.forward.xyz + s.eye.w * (at.x * s.forward.w * s.right.xyz - at.y * s.up.xyz));
    let eye = s.eye.xyz;
    let road = select(1e9, -eye.z / ray.z, ray.z < 0);

    // The solid things.
    var end = min(road, 5.0);
    var hit = false;
    let inside = span(eye, ray, s.car_low.xyz, s.car_high.xyz);
    if (inside.x < inside.y) {
        var t = inside.x;
        for (var i = 0; i < 200 && t < min(inside.y, end); i++) {
            let d = body(eye + t * ray);
            if (d < 4e-5) { hit = true; end = t; break; }
            t += max(0.8 * d, 4e-5);
        }
    }
    var behind = s.sky.xyz * (0.72 + 0.55 * smoothstep(-0.5, 0.9, ray.z + 0.25));
    if (hit) {
        let p = eye + end * ray;
        let normal = body_normal(p);
        var skin = paint(p);
        if (s.flow_high.w > 0) {
            let push = air_at(p + 1.6 * s.flow_low.w * normal);
            skin = vec4f(colour(1, push.z / max(push.w, 0.2), s.range.z, s.range.w), 0.05);
        }
        let off = p + 6e-4 * normal;
        behind = lit(skin.xyz, normal, ray, shadow(off), open_sky(off, normal), skin.w);
    } else if (road < 5) {
        let p = eye + road * ray;
        let tile = abs(fract(vec2f(p.x - s.car_high.w, p.y) / 0.05 + 0.5) - 0.5) * 0.05;
        let wide = 0.6 * road * s.eye.w / s.size.y;                 // a line never gets thinner than a pixel
        let line = 1 - smoothstep(2.5e-4 + wide, 9e-4 + 2 * wide, min(tile.x, tile.y));
        let base = s.road.xyz * (1 + s.sky.w * line);
        let fade = exp(-2.2 * max(distance(p.xy, 0.5 * (s.car_low.xy + s.car_high.xy)) - 0.25, 0.0));
        behind = mix(behind, base * (0.35 + 0.65 * shadow(p + vec3f(0, 0, 2e-4))) * (0.45 + 0.55 * open_sky(p, vec3f(0, 0, 1))) * 1.25, fade);
    }

    // The air in front of them.
    var gathered = vec3f(0);
    var clear = 1.0;
    let through = span(eye, ray, s.flow_low.xyz, s.flow_high.xyz);
    let stop = min(through.y, end);
    var cut = 1e9;
    if (s.slice.x >= 0) {
        let axis = u32(s.slice.x);
        let t = (s.slice.y - eye[axis]) / ray[axis];
        if (t > through.x && t < stop) { cut = t; }
    }
    let iso = s.right.w;
    if (s.up.w > 0) {
        let stride = s.light.w * s.flow_low.w;
        // A fixed offset for each pixel hides the rings that equal steps would draw.
        let jitter = fract(52.9829189 * fract(dot(floor(pixel.xy), vec2f(0.06711056, 0.00583715))));
        var before = -1.0;
        for (var t = through.x + jitter * stride; t < stop && clear > 0.03; t += stride) {
            if (t > cut) {
                let sheet = sliced(eye + cut * ray);
                gathered += clear * sheet.w * sheet.xyz;
                clear *= 1 - sheet.w;
                cut = 1e9;
            }
            let now = air_at(eye + t * ray).x - iso;
            if (before < 0 && now >= 0 && t > through.x + 1.5 * stride) {
                var a = t - stride;
                var b = t;
                for (var i = 0; i < 4; i++) {
                    let m = 0.5 * (a + b);
                    if (air_at(eye + m * ray).x > iso) { b = m; } else { a = m; }
                }
                let p = eye + b * ray;
                let e = vec2f(1.2 * s.flow_low.w, 0);
                var normal = -normalize(vec3f(air_at(p + e.xyy).x - air_at(p - e.xyy).x, air_at(p + e.yxy).x - air_at(p - e.yxy).x,
                                              air_at(p + e.yyx).x - air_at(p - e.yyx).x) + 1e-12);
                if (dot(normal, ray) > 0) { normal = -normal; }
                gathered += clear * s.up.w * lit(colour(0, air_at(p).y, s.range.x, s.range.y), normal, ray, 1, 1, 0.16);
                clear *= 1 - s.up.w;
            }
            before = now;
        }
    }
    if (cut < 1e9) {
        let sheet = sliced(eye + cut * ray);
        gathered += clear * sheet.w * sheet.xyz;
        clear *= 1 - sheet.w;
    }
    return vec4f(pow(clamp(gathered + clear * behind, vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}
