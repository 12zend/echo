struct Draw {
    clip: mat4x4<f32>,
    normal: mat3x3<f32>,
    // Position of the origin of the object relative to the eye, and the model matrix.
    model: mat3x4<f32>,
    color: vec4<f32>,
    // metallic, roughness, kind (0 lit, 1 unlit line, 2 emitter), selected
    info: vec4<f32>,
    uv: mat2x4<f32>,
}
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var tile: sampler;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) view: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>,
      @location(3) color: vec4<f32>) -> Out {
    var o: Out;
    let q = vec4(p, 1.0);
    o.view = q * draw.model;
    o.clip = draw.clip * q;
    o.normal = draw.normal * n;
    let h = vec4(uv, 1.0, 0.0);
    o.uv = vec2(dot(draw.uv[0], h), dot(draw.uv[1], h));
    o.color = color;
    return o;
}

fn encode(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3(0.0), vec3(1.0));
    return select(1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3(0.0031308));
}

@fragment
fn fs(i: Out) -> @location(0) vec4<f32> {
    if draw.info.z == 1.0 {
        // Lines fade with the distance.
        let fade = 1.0 / (1.0 + dot(i.view, i.view) * draw.info.x);
        return vec4(i.color.rgb, 1.0) * i.color.a * fade;
    }
    let texel = textureSample(image, tile, i.uv);
    let flat_normal = cross(dpdx(i.view), dpdy(i.view));
    let base = draw.color.rgb * i.color.rgb * texel.rgb;
    if texel.a * draw.color.a * i.color.a < 0.35 { discard; }
    let v = normalize(-i.view);
    var n = i.normal;
    if dot(n, n) < 1e-12 { n = flat_normal; }
    n = normalize(n);
    if dot(n, v) < 0.0 { n = -n; }
    var c = base;
    if draw.info.z == 0.0 {
        // Working light: a lamp at the eye's shoulder and a sky-to-ground gradient.
        let l = normalize(v + vec3(0.3, 0.7, 0.1));
        let sky = mix(0.28, 0.75, 0.5 + 0.5 * n.y);
        let d = max(dot(n, l), 0.0);
        let h = pow(max(dot(n, normalize(l + v)), 0.0), mix(120.0, 6.0, draw.info.y));
        let m = draw.info.x;
        let f = mix(vec3(0.04), base, m);
        let r = reflect(-v, n);
        let mirror = mix(0.15, 0.95, smoothstep(-0.3, 0.6, r.y));
        c = base * (1.0 - m) * (sky * 0.75 + d * 0.45) + f * (h * 1.2 + mirror * m);
    }
    c = encode(c);
    if draw.info.w > 0.0 {
        let rim = pow(1.0 - max(dot(n, v), 0.0), 2.0);
        c = mix(c, vec3(1.0, 0.62, 0.2), 0.12 + 0.5 * rim);
    }
    return vec4(c, 1.0);
}
