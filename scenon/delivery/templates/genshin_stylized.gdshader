shader_type spatial;
render_mode cull_disabled;

uniform vec4 facet : source_color = vec4(1.);
uniform vec4 tint : source_color = vec4(1.);
uniform vec4 shadow_tint : source_color = vec4(.53333,.54118,.78431,1.);
uniform bool has_color;
uniform float selected = 0.;
uniform int family;
uniform int cull;
uniform int alpha_mode; // 0 OPAQUE, 1 MASK
uniform float cutoff = -1.;
uniform float roughness = 1.;
uniform float metallic = 0.;
uniform float ao_strength = 1.;
uniform float normal_scale = 1.;
uniform vec3 emission_factor = vec3(0.);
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

float channel(vec4 texel, int index) {
    return index == 4 ? dot(texel.rgb, vec3(.333333)) : texel[clamp(index, 0, 3)];
}

void fragment() {
    if ((cull == 0 && !FRONT_FACING) || (cull == 1 && FRONT_FACING)) { discard; }
    vec4 pigment = texture(albedo_texture, albedo_uv == 0 ? UV : UV2) * facet * tint;
    if (has_color) { pigment *= COLOR; }
    if (alpha_mode == 1 && pigment.a < cutoff) { discard; }
    brushing = TANGENT;
    vec3 normal_texel = texture(normal_texture, normal_uv == 0 ? UV : UV2).rgb;
    if (has_normal) {
        vec3 mapped = normal_texel * 2.0 - 1.0;
        mapped.xy *= normal_scale;
        NORMAL_MAP = normalize(mapped) * 0.5 + 0.5;
    }
    AO = mix(1., channel(texture(ao_texture, ao_uv == 0 ? UV : UV2), ao_channel), ao_strength);
    ROUGHNESS = roughness * channel(texture(roughness_texture, roughness_uv == 0 ? UV : UV2), roughness_channel);
    metalness = metallic * channel(texture(metallic_texture, metallic_uv == 0 ? UV : UV2), metallic_channel);
    METALLIC = metalness * .72;
    float y = dot(pigment.rgb, vec3(.2126, .7152, .0722));
    float chroma = family == 5 ? 1.12 : 1.075;
    ALBEDO = max(mix(vec3(y), pigment.rgb, chroma), vec3(0.));
    EMISSION = emission_factor * texture(emission_texture, emission_uv == 0 ? UV : UV2).rgb;
    if (family == 9 || family == 7) {
        EMISSION += pigment.rgb * (family == 7 ? 1.85 : 1.);
        ALBEDO = vec3(0.);
        METALLIC = 0.;
    } else {
        // Diffuse bounce remains visible on the occluded side of a form.
        EMISSION += pigment.rgb * shadow_tint.rgb * .055 * AO;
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
