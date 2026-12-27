shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform vec4 facet : source_color = vec4(1.);
uniform vec4 tint : source_color = vec4(1.);
uniform vec4 shadow_tint : source_color = vec4(.45882,.54510,.63137,1.);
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

void fragment() {
    if ((cull == 0 && !FRONT_FACING) || (cull == 1 && FRONT_FACING)) {
        discard;
    }
    vec4 pigment = texture(albedo_texture, albedo_uv == 0 ? UV : UV2) * facet * tint;
    if (has_color) {
        pigment *= COLOR;
    }
    if (alpha_mode == 1 && pigment.a < cutoff) {
        discard;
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
    } else if (family != 5 && family != 6) {
        float edge = 1. - clamp(dot(NORMAL, VIEW), 0., 1.);
        float rim = .025 * pow(edge, 4.);
        EMISSION += rim * mix(shadow_tint.rgb, vec3(1.), .55) * AO;
    }
    EMISSION += selected * vec3(0.045, 0.15, 0.19);
}
