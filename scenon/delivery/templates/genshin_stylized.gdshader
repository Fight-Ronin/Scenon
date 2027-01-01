shader_type spatial;
render_mode cull_disabled;

uniform vec4 facet : source_color = vec4(1.);
uniform vec4 tint : source_color = vec4(1.);
uniform vec4 shadow_tint : source_color = vec4(.53333,.54118,.78431,1.);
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
varying vec3 brushing;
varying float metalness;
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

float channel(vec4 texel, int index) {
    return index == 4 ? dot(texel.rgb, vec3(.333333)) : texel[clamp(index, 0, 3)];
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
    if ((cull == 0 && !FRONT_FACING) || (cull == 1 && FRONT_FACING)) { discard; }
    vec2 a_uv = albedo_uv == 0 ? UV : UV2;
    vec4 pigment = texture(albedo_texture, a_uv) * facet * tint;
    if (has_color) { pigment *= COLOR; }
    if (alpha_mode == 1 && pigment.a < cutoff) { discard; }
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
    brushing = TANGENT;
    vec3 base_tint = facet.rgb * tint.rgb;
    float base_max = max(base_tint.r, max(base_tint.g, base_tint.b));
    float base_min = min(base_tint.r, min(base_tint.g, base_tint.b));
    float paint_sat = (base_max - base_min) / max(base_max, 0.001);
    bool brass_hue = base_tint.r >= base_tint.g && base_tint.g > base_tint.b && base_tint.g > 0.20 * base_tint.r;
    float paint_coat = (family == 3 && !brass_hue) ? smoothstep(0.84, 0.95, paint_sat) : 0.0;
    vec3 normal_texel = texture(normal_texture, normal_uv == 0 ? UV : UV2).rgb;
    if (has_normal) {
        vec3 mapped = normal_texel * 2.0 - 1.0;
        mapped.xy *= normal_scale * mix(1.0, 0.30, paint_coat);
        NORMAL_MAP = normalize(mapped) * 0.5 + 0.5;
    }
    AO = mix(1., channel(texture(ao_texture, ao_uv == 0 ? UV : UV2), ao_channel), ao_strength);
    ROUGHNESS = roughness * channel(texture(roughness_texture, roughness_uv == 0 ? UV : UV2), roughness_channel);
    ROUGHNESS = mix(ROUGHNESS, clamp(ROUGHNESS * 0.72 + 0.08, 0.16, 0.36), paint_coat);
    metalness = metallic * channel(texture(metallic_texture, metallic_uv == 0 ? UV : UV2), metallic_channel);
    metalness = mix(metalness, metalness * 0.35, paint_coat);
    METALLIC = metalness * .72;
    float y = dot(pigment.rgb, vec3(.2126, .7152, .0722));
    float chroma = family == 5 ? 1.12 : 1.075;
    ALBEDO = max(mix(vec3(y), pigment.rgb, chroma), vec3(0.));
    EMISSION = emission_factor * texture(emission_texture, emission_uv == 0 ? UV : UV2).rgb;
    if (family == 9 || family == 7) {
        EMISSION = (EMISSION + pigment.rgb * (family == 7 ? 1.85 : 1.)) * emission_gain;
        ALBEDO = vec3(0.);
        METALLIC = 0.;
    } else {
        // Diffuse bounce remains visible on the occluded side of a form.
        EMISSION = EMISSION * emission_gain + pigment.rgb * shadow_tint.rgb * .055 * AO;
        if (family == 6 && night_window_glow > 0.0) {
            vec2 cell = floor(world_pos.xz * 0.45) + floor(world_pos.y * 0.35) * vec2(13.7, 7.3);
            float seed = _hash21(cell);
            float lit = smoothstep(0.18, 0.42, seed);
            float vgrad = clamp(1.12 - 0.30 * fract(world_pos.y * 0.5), 0.75, 1.12);
            vec3 warm = mix(vec3(1.0, 0.74, 0.40), vec3(1.0, 0.88, 0.64), fract(seed * 7.13));
            ALBEDO *= 1.0 - 0.35 * night_window_glow;
            EMISSION += warm * (0.18 + 0.64 * lit) * vgrad * night_window_glow * emission_gain;
        }
    }
    EMISSION += selected * vec3(.26,.143,.032);
}

void light() {
    if (family != 7 && family != 9) {
        float nl = dot(NORMAL, LIGHT);
        float wrap = family == 5 ? .26 : .035;
        float facing = (nl + wrap) / (1. + wrap);
        float band = .24*smoothstep(-.045,.075,facing) + .44*smoothstep(.275,.365,facing)
                   + .32*smoothstep(.640,.735,facing);
        vec3 key = mix(shadow_tint.rgb, vec3(1.16,1.025,.84), smoothstep(.10,.88,band));
        vec3 radiance = LIGHT_COLOR * ATTENUATION / PI;
        DIFFUSE_LIGHT += radiance * key * (.018 + 1.08*band);
        if (family == 5) {
            DIFFUSE_LIGHT += radiance * vec3(.34,.48,.105) * smoothstep(.08,.80,-nl);
        }
        vec3 h = normalize(VIEW+LIGHT);
        float nh = max(dot(NORMAL,h),0.);
        float edge = 1. - clamp(dot(NORMAL,VIEW),0.,1.);
        float fresnel = edge*edge*edge;
        float gloss = 1. - ROUGHNESS;
        float shine = .035 * pow(nh, 7. + 38.*gloss);
        if (family == 1) {
            shine = (.035+.10*gloss)*smoothstep(.855,.995,nh) + .022*fresnel;
        } else if (family == 2) {
            shine = .045*edge*edge + .018*pow(nh,5.);
        } else if (family == 4 || family == 6) {
            shine = (.65+.65*gloss)*smoothstep(.976,.998,nh) + .095*fresnel;
        } else if (family == 3) {
            float line = 1. - smoothstep(.018, .075+.14*ROUGHNESS, abs(dot(normalize(brushing),h)));
            shine = (.35+1.35*gloss)*line*smoothstep(.58,.95,nh) + .20*fresnel;
        } else if (family == 5) {
            shine = .045 * smoothstep(.91,.995,nh);
        }
        vec3 spec_color = mix(vec3(1.), mix(ALBEDO, vec3(1.,.76,.38), .24), metalness);
        SPECULAR_LIGHT += radiance * spec_color
                        * shine * smoothstep(-.08,.24,nl);
    }
}
