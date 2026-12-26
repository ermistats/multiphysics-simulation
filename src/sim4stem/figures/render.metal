// © 2026 Ermis Tatsis. All rights reserved.
// One ray per pixel through two fields: the car's signed distance and the air around it.
//   car      sphere tracing, soft shadow and ambient occlusion from the same distance field
//   air      fixed steps; each crossing of Q = iso is a lit, partly transparent skin
//   road     the plane z = 0 with the car's shadow
#include <metal_stdlib>
using namespace metal;

struct Scene {
    float4 eye, forward, right, up, light;      // m; w: tan(half angle), aspect, iso, skin opacity, step (cells)
    float4 flow_low, flow_high;                 // m; w: cell, haze per m
    float4 car_low, car_high;                   // m; w: cell, colour the car by its paint (0), pressure (1) or drag (2)
    float4 range;                               // colour limits: air low, high, pressure low, high
    uint4 size;                                 // width, height
};

constexpr sampler smooth(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler blunt(coord::normalized, address::clamp_to_edge, filter::nearest);

static float2 span(float3 eye, float3 ray, float3 low, float3 high) {
    float3 a = (low - eye) / ray, b = (high - eye) / ray;
    float3 near = min(a, b), far = max(a, b);
    return float2(max(max3(near.x, near.y, near.z), 0.0f), min3(far.x, far.y, far.z));
}

static float3 place(float3 at, float4 low, float4 high) { return (at - low.xyz) / (high.xyz - low.xyz); }

static float body(texture3d<float> car, constant Scene& s, float3 at) {
    float3 inside = clamp(at, s.car_low.xyz, s.car_high.xyz);
    return car.sample(smooth, place(inside, s.car_low, s.car_high)).x + distance(at, inside);
}

static float3 body_normal(texture3d<float> car, constant Scene& s, float3 at) {
    float h = 3 * s.car_low.w;
    float2 e = float2(h, 0);
    return normalize(float3(body(car, s, at + e.xyy) - body(car, s, at - e.xyy),
                            body(car, s, at + e.yxy) - body(car, s, at - e.yxy),
                            body(car, s, at + e.yyx) - body(car, s, at - e.yyx)) + 1e-12f);
}

static float shadow(texture3d<float> car, constant Scene& s, float3 at) {
    float lit = 1, t = 2e-3f;
    for (int i = 0; i < 90 && t < 0.25f; ++i) {
        float d = body(car, s, at + t * s.light.xyz);
        if (d < 5e-5f) return 0;
        lit = min(lit, 14 * d / t);
        t += clamp(d, 4e-4f, 0.02f);
    }
    return lit;
}

static float open_sky(texture3d<float> car, constant Scene& s, float3 at, float3 normal) {
    float closed = 0, weight = 1;
    for (int i = 1; i <= 5; ++i) {
        float reach = 1.6e-3f * i * i;
        float free = min(body(car, s, at + reach * normal), at.z + reach * normal.z);
        closed += weight * max(reach - free, 0.0f) / reach;
        weight *= 0.72f;
    }
    return clamp(1 - 0.42f * closed, 0.0f, 1.0f);
}

static float3 colour(constant float4* map, float value, float low, float high) {
    float at = 255 * clamp((value - low) / (high - low), 0.0f, 1.0f);
    uint i = min(uint(at), 254u);
    return mix(map[i].xyz, map[i + 1].xyz, at - i);
}

static float3 lit(float3 base, float3 normal, float3 ray, float3 light, float sun, float sky, float shine) {
    float3 half_way = normalize(light - ray);
    float direct = max(dot(normal, light), 0.0f) * sun;
    float around = (0.62f + 0.38f * normal.z) * sky;
    float edge = pow(1 - max(-dot(normal, ray), 0.0f), 4.0f);
    return base * (0.85f * direct + 0.42f * around) + shine * (pow(max(dot(normal, half_way), 0.0f), 48.0f) * sun + 0.35f * edge * sky);
}

kernel void draw(texture3d<float> air [[texture(0)]],          // Q (L/U)^2, colour field, pressure, haze
                 texture3d<float> car [[texture(1)]],          // signed distance (m), part
                 constant Scene& s [[buffer(0)]],
                 constant float4* air_map [[buffer(1)]],
                 constant float4* pressure_map [[buffer(2)]],
                 constant float4* paint [[buffer(3)]],         // by part; the last two are sky and road
                 device float4* image [[buffer(4)]],
                 uint2 pixel [[thread_position_in_grid]]) {
    float2 at = (float2(pixel) + 0.5f) / float2(s.size.xy) * 2 - 1;
    float3 ray = normalize(s.forward.xyz + s.eye.w * (at.x * s.forward.w * s.right.xyz - at.y * s.up.xyz));
    float3 eye = s.eye.xyz;
    float road = ray.z < 0 ? -eye.z / ray.z : INFINITY;

    // The solid things.
    float end = min(road, 5.0f), t = 0;
    bool hit = false;
    float2 inside = span(eye, ray, s.car_low.xyz, s.car_high.xyz);
    if (inside.x < inside.y) {
        t = inside.x;
        for (int i = 0; i < 400 && t < min(inside.y, end); ++i) {
            float d = body(car, s, eye + t * ray);
            if (d < 4e-5f) { hit = true; end = t; break; }
            t += max(0.8f * d, 4e-5f);
        }
    }
    float3 sky = paint[4].xyz * (0.72f + 0.55f * smoothstep(-0.5f, 0.9f, ray.z + 0.25f)), behind = sky;
    if (hit) {
        float3 p = eye + end * ray, normal = body_normal(car, s, p);
        uint part = uint(round(car.sample(blunt, place(p, s.car_low, s.car_high)).y));
        float3 base = paint[min(part, 3u)].xyz;
        if (s.car_high.w > 0) {
            float3 out = p + 1.6f * s.flow_low.w * normal;
            float push = air.sample(smooth, place(out, s.flow_low, s.flow_high)).z;
            if (s.car_high.w > 1.5f) push *= -normal.x;          // the share of it that points backwards: drag
            base = colour(pressure_map, push, s.range.z, s.range.w);
        }
        float3 off = p + 6e-4f * normal;
        behind = lit(base, normal, ray, s.light.xyz, shadow(car, s, off), open_sky(car, s, off, normal), s.car_high.w > 0 ? 0.05f : paint[min(part, 3u)].w);
    } else if (road < 5.0f) {
        float3 p = eye + road * ray;
        float sun = shadow(car, s, p + float3(0, 0, 2e-4f)), open = open_sky(car, s, p, float3(0, 0, 1));
        float2 cell = abs(fract(p.xy / 0.05f + 0.5f) - 0.5f) * 0.05f;
        float line = 1 - smoothstep(2.5e-4f, 9e-4f, min(cell.x, cell.y));
        float3 base = paint[5].xyz * (1 + 0.55f * line);
        float fade = exp(-2.2f * max(distance(p.xy, 0.5f * (s.car_low.xy + s.car_high.xy)) - 0.25f, 0.0f));
        behind = mix(sky, base * (0.35f + 0.65f * sun) * (0.45f + 0.55f * open) * 1.25f, fade);
    }

    // The air in front of them.
    float3 gathered = 0;
    float clear = 1;
    float2 through = span(eye, ray, s.flow_low.xyz, s.flow_high.xyz);
    float stop = min(through.y, end), step = s.light.w * s.flow_low.w;
    float iso = s.right.w, before = -1;
    // A fixed per-pixel offset hides the rings that equal steps would draw.
    float jitter = fract(52.9829189f * fract(dot(float2(pixel), float2(0.06711056f, 0.00583715f))));
    for (t = through.x + jitter * step; t < stop && clear > 0.02f; t += step) {
        float4 here = air.sample(smooth, place(eye + t * ray, s.flow_low, s.flow_high));
        if (s.flow_high.w > 0) {
            float thick = 1 - exp(-s.flow_high.w * step * max(here.w, 0.0f));
            gathered += clear * thick * colour(air_map, here.y, s.range.x, s.range.y);
            clear *= 1 - thick;
        }
        float now = here.x - iso;
        if (iso > 0 && before < 0 && now >= 0 && t > through.x + 1.5f * step) {
            float a = t - step, b = t;
            for (int i = 0; i < 6; ++i) {
                float m = 0.5f * (a + b);
                if (air.sample(smooth, place(eye + m * ray, s.flow_low, s.flow_high)).x > iso) b = m; else a = m;
            }
            float3 p = eye + b * ray, unit = float3(1.2f * s.flow_low.w, 0, 0);
            #define Q(o) air.sample(smooth, place(p + (o), s.flow_low, s.flow_high)).x
            float3 slope = float3(Q(unit.xyy) - Q(-unit.xyy), Q(unit.yxy) - Q(-unit.yxy), Q(unit.yyx) - Q(-unit.yyx));
            float3 normal = -normalize(slope + 1e-12f);
            if (dot(normal, ray) > 0) normal = -normal;
            float3 skin = lit(colour(air_map, air.sample(smooth, place(p, s.flow_low, s.flow_high)).y, s.range.x, s.range.y),
                              normal, ray, s.light.xyz, shadow(car, s, p + 1e-3f * normal), 1, 0.16f);
            gathered += clear * s.up.w * skin;
            clear *= 1 - s.up.w;
        }
        before = now;
    }
    float3 out = gathered + clear * behind;
    image[pixel.y * s.size.x + pixel.x] = float4(pow(clamp(out, 0.0f, 1.0f), 1 / 2.2f), 1);
}
