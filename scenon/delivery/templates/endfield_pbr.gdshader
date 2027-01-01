shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform vec4 facet : source_color = vec4(1.);
uniform vec4 tint : source_color = vec4(1.);
uniform vec4 shadow_tint : source_color = vec4(.45882,.54510,.63137,1.);
uniform bool has_color;
uniform float selected = 0.;
uniform int family;
uniform float wind_strength = 0.0;
uniform int cull;
uniform int alpha_mode; // 0 OPAQUE, 1 MASK
uniform float cutoff = -1.;
uniform float roughness = 1.;
uniform float metallic = 0.;
uniform float ao_strength = 1.;
uniform float normal_scale = 1.;
uniform vec3 emission_factor = vec3(0.);
uniform float emission_gain = 1.0;
uniform float macro_variation = 0.0;
uniform float night_window_glow = 0.0;
uniform sampler2D albedo_texture : source_color, hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D normal_texture : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D ao_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D roughness_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D metallic_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D emission_texture : source_color, hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform int albedo_uv;
uniform int normal_uv;
uniform int ao_uv;
uniform int roughness_uv;
uniform int metallic_uv;
uniform int emission_uv;
uniform int ao_channel;
uniform int roughness_channel;
uniform int metallic_channel;
uniform bool has_normal;
varying vec3 world_pos;
varying vec3 world_nrm;

float _hash21(vec2 p) {
    vec3 v = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    v += dot(v, v.yzx + 33.33);
    return fract((v.x + v.y) * v.z);
}

float _wash2(vec2 p) {
    vec2 f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 q = floor(p);
    return mix(mix(_hash21(q), _hash21(q + vec2(1.0, 0.0)), f.x),
               mix(_hash21(q + vec2(0.0, 1.0)), _hash21(q + vec2(1.0, 1.0)), f.x), f.y);
}

float _macro_fbm(vec2 p) {
    mat2 rot = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8));
    return 0.56 * _wash2(p * 0.18) + 0.30 * _wash2(rot * p * 0.43 + 5.3) + 0.14 * _wash2(rot * rot * p * 0.91 - 3.7);
}

// Imported channels may be separate images or a single packed ORM tile.
float channel(vec4 texel, int index) {
    return index == 4 ? dot(texel.rgb, vec3(.333333)) : texel[clamp(index, 0, 3)];
}

// The scalar insert colors are linear here. Use the untinted swatch so
// repainting an indicator never changes its rated intensity.
float insert_gain(vec3 swatch) {
    if (swatch.r < .3 && swatch.b > .5) {
        return 2.4;
    }
    if (swatch.r > .8 && swatch.b < .3) {
        return 2.1;
    }
    return .85;
}

void vertex() {
    if (wind_strength > 0.0 && family == 5) {
        float phase = dot(MODEL_MATRIX[3].xz, vec2(1.31, 0.87));
        float sway = 0.012 * wind_strength * clamp(VERTEX.y, 0.0, 2.0);
        VERTEX.xz += sway * vec2(sin(TIME * 1.35 + phase), cos(TIME * 0.91 + phase));
    }
    world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
    world_nrm = MODEL_NORMAL_MATRIX * NORMAL;
}

void fragment() {
    if ((cull == 0 && !FRONT_FACING) || (cull == 1 && FRONT_FACING)) {
        discard;
    }
    vec2 a_uv = albedo_uv == 0 ? UV : UV2;
    vec4 pigment = texture(albedo_texture, a_uv) * facet * tint;
    if (has_color) {
        pigment *= COLOR;
    }
    if (alpha_mode == 1 && pigment.a < cutoff) {
        discard;
    }
    if (macro_variation > 0.0 && family != 7 && family != 9) {
        vec3 wn = normalize(world_nrm);
        vec3 an = abs(wn);
        vec2 wp = an.y > max(an.x, an.z) ? world_pos.xz : (an.x > an.z ? world_pos.zy : world_pos.xy);
        float patch_t = smoothstep(0.22, 0.78, _macro_fbm(wp));
        if (family == 5 && wn.y > 0.65) {
            vec2 uv_rot = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8)) * a_uv * 0.57 + vec2(0.31, 0.17);
            vec3 macro_rgb = texture(albedo_texture, uv_rot).rgb * facet.rgb * tint.rgb;
            if (has_color) { macro_rgb *= COLOR.rgb; }
            pigment.rgb = mix(pigment.rgb, macro_rgb, mix(0.38, 0.68, patch_t) * macro_variation);
            pigment.rgb *= mix(vec3(1.0), mix(vec3(0.82, 0.91, 0.85), vec3(1.15, 1.09, 0.88), patch_t), macro_variation);
        } else {
            pigment.rgb *= mix(vec3(1.0), mix(vec3(0.93, 0.94, 0.96), vec3(1.06, 1.04, 1.00), patch_t), macro_variation);
        }
    }
    ALBEDO = pigment.rgb;

    // The exporter supplies a tangent frame for the normal chart and
    // per-finish scale. Retain the imported scale for third-party charts.
    vec3 normal_texel = texture(normal_texture, normal_uv == 0 ? UV : UV2).rgb;
    if (has_normal) {
        vec3 mapped = normal_texel * 2.0 - 1.0;
        mapped.xy *= normal_scale;
        NORMAL_MAP = normalize(mapped) * 0.5 + 0.5;
    }

    float occlusion = channel(texture(ao_texture, ao_uv == 0 ? UV : UV2), ao_channel);
    float microfacet = channel(texture(roughness_texture, roughness_uv == 0 ? UV : UV2), roughness_channel);
    float conductor = channel(texture(metallic_texture, metallic_uv == 0 ? UV : UV2), metallic_channel);
    AO = mix(1., occlusion, ao_strength);
    AO_LIGHT_AFFECT = 0.12;
    ROUGHNESS = clamp(roughness * microfacet, .16, .96);
    METALLIC = clamp(metallic * conductor, 0., 1.);
    SPECULAR = .50;
    ANISOTROPY = family == 3 && ROUGHNESS < .4 ? .28 : 0.;
    ANISOTROPY_FLOW = vec2(1., 0.);

    EMISSION = emission_factor * texture(emission_texture, emission_uv == 0 ? UV : UV2).rgb;
    if (family == 9 || family == 7) {
        // Unlit graphics and luminous inserts are independent of scene lighting.
        if (family == 9) {
            EMISSION += pigment.rgb;
        } else if (length(emission_factor) == 0.) {
            EMISSION += pigment.rgb * insert_gain(facet.rgb);
        }
        ALBEDO = vec3(0.);
        METALLIC = 0.;
        SPECULAR = 0.;
        EMISSION *= emission_gain;
    } else {
        EMISSION *= emission_gain;
        if (family != 5 && family != 6) {
            float edge = 1. - clamp(dot(NORMAL, VIEW), 0., 1.);
            float rim = .025 * pow(edge, 4.);
            EMISSION += rim * mix(shadow_tint.rgb, vec3(1.), .55) * AO;
        }
    }
    if (family == 6 && night_window_glow > 0.0) {
        vec2 cell = floor(world_pos.xz * 0.45) + floor(world_pos.y * 0.35) * vec2(13.7, 7.3);
        float seed = _hash21(cell);
        float lit = smoothstep(0.18, 0.42, seed);
        float vgrad = clamp(1.12 - 0.30 * fract(world_pos.y * 0.5), 0.75, 1.12);
        vec3 warm = mix(vec3(1.0, 0.74, 0.40), vec3(1.0, 0.88, 0.64), fract(seed * 7.13));
        ALBEDO *= 1.0 - 0.35 * night_window_glow;
        EMISSION += warm * (0.18 + 0.64 * lit) * vgrad * night_window_glow * emission_gain;
    }
    EMISSION += selected * vec3(0.045, 0.15, 0.19);
}
