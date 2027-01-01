extends RefCounted

const SEGMENTS = 64
const HILL_RINGS = 18

# Both shaders use continuous value noise. Rotate each octave to hide the lattice.
const _NOISE = """
const mat2 ROT = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8));

float hash21(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

float wash(vec2 p) {
    vec2 cell = floor(p);
    vec2 f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash21(cell), hash21(cell + vec2(1.0, 0.0)), f.x),
               mix(hash21(cell + vec2(0.0, 1.0)), hash21(cell + vec2(1.0)), f.x), f.y);
}
"""

const _SKY_SHADER = """
shader_type sky;
uniform vec3 sky_top_color : source_color;
uniform vec3 sky_horizon_color : source_color;
uniform vec3 ground_horizon_color : source_color;
uniform vec3 ground_bottom_color : source_color;
uniform vec3 ground_color : source_color;
uniform float cloud_style;
uniform float night_t;
""" + _NOISE + """
float fbm(vec2 p) {
    float total = 0.0;
    float weight = 0.5333333;
    for (int i = 0; i < 4; i++) {
        total += weight * wash(p);
        p = ROT * p * 2.07 + vec2(13.7, 7.2);
        weight *= 0.5;
    }
    return total;
}

float mountains(vec2 p) {
    float n = fbm(p * 4.7 + 19.4);
    float ridge = 1.0 - abs(2.0 * n - 1.0);
    float spur = 1.0 - abs(2.0 * wash(p * 17.0) - 1.0);
    return 0.030 + 0.115 * ridge * (0.37 + 0.42 * wash(p * 2.9) + 0.21 * spur);
}

float highlands(vec2 p) {
    return 0.012 + 0.073 * (0.72 * wash(p * 4.2 - 7.0) + 0.28 * wash(p * 10.0));
}

float canopy(vec2 p) {
    // Overlap rounded crowns on two oblique grids on the unit circle.
    vec2 arc = fract(p) * 2.0 - 1.0;
    vec2 height = sqrt(max(vec2(0.0), 1.0 - arc * arc));
    return max(height.x, height.y * 0.88) * (0.52 + 0.48 * wash(p * 0.6));
}

float silhouette(float h, float y) {
    return 1.0 - smoothstep(h - 0.0025, h + 0.0025, y);
}

vec3 landscape(vec3 sky_rgb, vec3 dir, vec3 sun_dir, vec3 sunlight) {
    vec2 ring_p = normalize(dir.xz + vec2(1e-5));
    vec2 tangent = vec2(-ring_p.y, ring_p.x);
    vec2 next_p = normalize(ring_p + tangent * 0.006);
    float sun_side = dot(sun_dir.xz, tangent);
    vec3 meadow = mix(ground_color, ground_bottom_color * 0.42, night_t);
    vec3 warm = sunlight * vec3(1.0, 0.81, 0.58) * (1.0 - night_t);

    float h = mountains(ring_p);
    float dh = (mountains(next_p) - h) / 0.006;
    vec3 far_color = mix(sky_horizon_color, mix(sky_top_color * 0.55, meadow * 0.32, 0.30), 0.44);
    far_color += warm * 0.095 * smoothstep(0.0, 1.2, -dh * sun_side);
    far_color = mix(mix(far_color, sky_horizon_color, 0.46), far_color, smoothstep(h - 0.07, h, dir.y));
    sky_rgb = mix(sky_rgb, far_color, silhouette(h, dir.y));

    h = highlands(ring_p);
    dh = (highlands(next_p) - h) / 0.006;
    vec3 hills = mix(meadow * 0.68, sky_horizon_color, 0.48);
    hills += warm * 0.065 * smoothstep(0.0, 0.45, -dh * sun_side);
    sky_rgb = mix(sky_rgb, hills, silhouette(h, dir.y));

    float crowns = max(canopy(ring_p * 73.0), canopy(ROT * ring_p * 119.0) * 0.84);
    h = -0.015 + 0.043 * wash(ring_p * 6.0) + 0.016 * crowns;
    vec3 trees = mix(meadow * 0.84, sky_horizon_color, 0.34);
    trees += warm * 0.055 * crowns * smoothstep(h - 0.011, h, dir.y);
    return mix(sky_rgb, trees, silhouette(h, dir.y));
}

void sky() {
    vec3 dir = EYEDIR;
    vec3 lower_horizon = mix(ground_horizon_color, sky_horizon_color, 0.35 * smoothstep(-0.045, 0.0, dir.y));
    vec3 ground = mix(lower_horizon, ground_bottom_color, pow(clamp(-dir.y, 0.0, 1.0), 0.45));
    if (AT_CUBEMAP_PASS) {
        // Keep the lighting and reflection map free of small high-contrast features.
        vec3 upper = mix(sky_horizon_color, sky_top_color, pow(clamp(dir.y, 0.0, 1.0), 0.55));
        COLOR = mix(ground, upper, smoothstep(-0.035, 0.035, dir.y));
    } else {
        vec3 col = mix(sky_horizon_color, sky_top_color, pow(clamp(dir.y, 0.0, 1.0), 0.52));
        vec3 sun_dir = vec3(0.0, 1.0, 0.0);
        vec3 sunlight = vec3(0.0);
        if (LIGHT0_ENABLED && LIGHT0_DIRECTION.y > -0.1) {
            sun_dir = LIGHT0_DIRECTION;
            sunlight = LIGHT0_COLOR;
            float mu = max(dot(dir, sun_dir), 0.0);
            float glow = pow(mu, 5.0) * 0.24 * (1.0 - night_t * 0.85);
            float corona = pow(mu, 64.0) * 0.45 * (1.0 - night_t * 0.8);
            float disc = smoothstep(0.9982, 0.9994, mu) * 1.15 * (1.0 - night_t);
            col += sunlight * (glow + corona + disc);
        }
        if (dir.y > 0.015) {
            vec2 cuv = dir.xz / (dir.y + 0.26);
            cuv = cuv * mix(vec2(1.95), vec2(0.78, 4.6), cloud_style) + vec2(5.7, 8.1);
            float d = fbm(cuv);
            float d_sun = fbm(cuv + sun_dir.xz * 0.28);
            float lit = clamp((d - d_sun) * 2.4 + 0.58, 0.0, 1.0);
            float cloud_alpha = mix(smoothstep(0.47, 0.76, d), 0.63 * smoothstep(0.41, 0.84, d), cloud_style);
            cloud_alpha *= smoothstep(0.02, 0.22, dir.y) * (1.0 - smoothstep(0.74, 1.0, dir.y));
            vec3 top = mix(sky_horizon_color, vec3(1.0, 0.985, 0.95), 0.68);
            top = mix(top, vec3(0.105, 0.145, 0.26), night_t);
            vec3 belly = mix(sky_top_color, sky_horizon_color, 0.55) * mix(0.86, 0.55, night_t);
            col = mix(col, mix(belly, top, smoothstep(0.32, 0.78, lit)), cloud_alpha);
            if (night_t > 0.25 && dir.y > 0.12) {
                vec2 stars = dir.xz / (dir.y + 1.0) * 275.0;
                float spark = smoothstep(0.9965, 0.9995, hash21(floor(stars)));
                spark *= 1.0 - smoothstep(0.03, 0.38, length(fract(stars) - 0.5));
                col += vec3(0.67, 0.78, 1.0) * spark * (1.0 - cloud_alpha) * night_t * smoothstep(0.12, 0.35, dir.y);
            }
        }
        if (dir.y > -0.05 && dir.y < 0.17) {
            col = landscape(col, dir, sun_dir, sunlight);
        }
        COLOR = mix(ground, col, smoothstep(-0.045, 0.008, dir.y));
    }
}
"""

class OutdoorSkyMaterial extends ShaderMaterial:
	var sky_top_color: Color = Color(0.30, 0.60, 0.93):
		set(v):
			sky_top_color = v
			set_shader_parameter("sky_top_color", v)
			var lin = v.srgb_to_linear()
			var luma = lin.r * 0.2126 + lin.g * 0.7152 + lin.b * 0.0722
			set_shader_parameter("night_t", 1.0 - smoothstep(0.03, 0.14, luma))
	var sky_horizon_color: Color = Color(1.0, 0.87, 0.69):
		set(v):
			sky_horizon_color = v
			set_shader_parameter("sky_horizon_color", v)
	var ground_horizon_color: Color = Color(0.88, 0.91, 0.95):
		set(v):
			ground_horizon_color = v
			set_shader_parameter("ground_horizon_color", v)
	var ground_bottom_color: Color = Color(0.41, 0.49, 0.21):
		set(v):
			ground_bottom_color = v
			set_shader_parameter("ground_bottom_color", v)

	func _init() -> void:
		shader = Shader.new()
		shader.code = _SKY_SHADER
		# GDScript's initial property values bypass their setters.
		for param in ["sky_top_color", "sky_horizon_color", "ground_horizon_color", "ground_bottom_color"]:
			set(param, get(param))

# All three variants share the apron, meadow and atmospheric fade.
const _TERRAIN_COMMON = """
shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

uniform vec2 center_xz;
uniform vec2 tile_m;
uniform vec4 floor_bounds;
uniform float fade_inner;
uniform float fade_outer;
uniform float mist_start;
uniform float outer_r;
uniform vec3 base_meadow : source_color;
uniform vec3 horizon_mist : source_color;
uniform bool use_albedo_tex;
uniform sampler2D albedo_texture : source_color, hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec4 facet : source_color = vec4(1.0);
uniform vec3 vcol_inner = vec3(1.0);
uniform int family;
uniform float roughness = 0.94;
uniform float metallic = 0.0;
uniform vec4 shadow_tint : source_color = vec4(0.53333, 0.54118, 0.78431, 1.0);
uniform bool has_normal;
uniform float normal_scale = 1.0;
uniform sampler2D normal_texture : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D ao_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D roughness_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D metallic_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform int ao_channel;
uniform int roughness_channel;
uniform int metallic_channel;
uniform float ao_strength = 1.0;
uniform float floor_macro_w = 0.0;
varying vec2 world_xz;
""" + _NOISE + """
float channel(vec4 texel, int index) {
    return index == 4 ? dot(texel.rgb, vec3(.333333)) : texel[clamp(index, 0, 3)];
}

float meadow_fbm(vec2 p) {
    return 0.48 * wash(p / 72.0) + 0.32 * wash(ROT * p / 31.0 + 5.3)
         + 0.20 * wash(ROT * ROT * p / 14.0 - 7.9);
}

// Match Floor's world-space macro FBM identically so the Floor-to-apron boundary has zero seam.
float floor_macro_fbm(vec2 p) {
    return 0.56 * wash(p * 0.18) + 0.30 * wash(ROT * p * 0.43 + 5.3)
         + 0.14 * wash(ROT * ROT * p * 0.91 - 3.7);
}

void vertex() {
    world_xz = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xz;
}
"""

const _TERRAIN_FRAGMENT = """
void fragment() {
    float radius = distance(world_xz, center_xz);
    // Drive texture crossfade directly from distance outside Floor's bounds.
    float edge = length(world_xz - clamp(world_xz, floor_bounds.xy, floor_bounds.zw));
    float tex_w = use_albedo_tex ? (1.0 - smoothstep(fade_inner, fade_outer, edge)) : 0.0;
    float macro_w = smoothstep(fade_inner + 0.25, fade_outer + 2.0, edge);
    float patch_t = smoothstep(0.23, 0.77, meadow_fbm(world_xz));
    vec3 painted = base_meadow * mix(vec3(0.84, 0.91, 0.88), vec3(1.14, 1.09, 0.90), patch_t);
    float floor_t = floor_macro_w > 0.0 ? smoothstep(0.22, 0.78, floor_macro_fbm(world_xz)) : 0.0;
    vec3 floor_tint = family == 5
        ? mix(vec3(1.0), mix(vec3(0.82, 0.91, 0.85), vec3(1.15, 1.09, 0.88), floor_t), floor_macro_w)
        : mix(vec3(1.0), mix(vec3(0.93, 0.94, 0.96), vec3(1.06, 1.04, 1.00), floor_t), floor_macro_w);
    vec3 pigment = mix(base_meadow * floor_tint, painted, macro_w);
    float rim_t = smoothstep(mist_start, outer_r - 3.0, radius);
    pigment = mix(pigment, mix(base_meadow, horizon_mist, 0.72), rim_t);

    vec2 uv = world_xz / tile_m;
    float microfacet = roughness;
    float conductor = 0.0;
    float occlusion = 1.0;
    if (use_albedo_tex) {
        vec3 apron = texture(albedo_texture, uv).rgb * facet.rgb * vcol_inner;
        if (floor_macro_w > 0.0 && family == 5) {
            vec2 uv_rot = ROT * uv * 0.57 + vec2(0.31, 0.17);
            vec3 apron_macro = texture(albedo_texture, uv_rot).rgb * facet.rgb * vcol_inner;
            apron = mix(apron, apron_macro, mix(0.38, 0.68, floor_t) * floor_macro_w);
        }
        apron *= floor_tint;
        pigment = mix(pigment, apron, tex_w);
        microfacet *= mix(1.0, channel(texture(roughness_texture, uv), roughness_channel), tex_w);
        float sampled_metallic = channel(texture(metallic_texture, uv), metallic_channel);
        conductor = mix(0.0, metallic * sampled_metallic, tex_w);
        occlusion = mix(1.0, channel(texture(ao_texture, uv), ao_channel), ao_strength * tex_w);
        if (has_normal) {
            NORMAL_MAP = texture(normal_texture, uv).rgb;
            NORMAL_MAP_DEPTH = normal_scale * tex_w;
        }
    }
    AO = occlusion;
    ROUGHNESS = microfacet;
    vec3 glow = vec3(0.0);
"""

const _TERRAIN_RIM = """
    // Replace part of the shaded diffuse response with haze independent of lighting.
    float rim_glow = smoothstep(mist_start + (outer_r - mist_start) * 0.35, outer_r - 2.0, radius);
    ALBEDO *= 1.0 - rim_glow * 0.55;
    EMISSION = mix(glow, horizon_mist * 0.42, rim_glow * 0.55);
}
"""

const _TERRAIN_MATTE_SHADER = _TERRAIN_COMMON + _TERRAIN_FRAGMENT + """
    ALBEDO = pigment;
    METALLIC = conductor;
    if (use_albedo_tex) {
        ROUGHNESS = clamp(microfacet, 0.16, 0.96);
        AO_LIGHT_AFFECT = 0.12;
        ANISOTROPY = family == 3 && ROUGHNESS < 0.4 ? 0.28 : 0.0;
        ANISOTROPY_FLOW = vec2(1.0, 0.0);
        if (family != 5 && family != 6) {
            float rim = 0.025 * pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 4.0);
            glow = rim * mix(shadow_tint.rgb, vec3(1.0), 0.55) * occlusion * tex_w;
        }
    }
""" + _TERRAIN_RIM

const _TERRAIN_ATELIER_SHADER = _TERRAIN_COMMON + """
uniform bool comic = false;
""" + _TERRAIN_FRAGMENT + """
    vec3 col = sqrt(max(pigment, vec3(0.0)));
    if (family == 5) {
        col += 0.13;
    }
    ALBEDO = max(col * col, vec3(0.004));
    ROUGHNESS = 0.76;
    METALLIC = 0.0;
    glow = ALBEDO * vec3(0.115, 0.125, 0.175);
""" + _TERRAIN_RIM + """

void light() {
    if (family != 9 && family != 7) {
        float x = dot(NORMAL, LIGHT);
        float gate = smoothstep(-0.05, 0.09, x);
        float steps = gate * (0.23 + 0.36 * smoothstep(0.24, 0.32, x) + 0.41 * smoothstep(0.64, 0.75, x));
        float shade = mix(max(x, 0.0), steps, comic ? 1.0 : 0.76);
        DIFFUSE_LIGHT += shade * LIGHT_COLOR * ATTENUATION * mix(vec3(0.78, 0.88, 1.19), vec3(1.12, 0.99, 0.87), 0.46 + 0.47 * shade) / 3.14159;
    }
}
"""

const _TERRAIN_CEL_SHADER = _TERRAIN_COMMON + """
varying vec3 brushing;
varying float metalness;
""" + _TERRAIN_FRAGMENT + """
    brushing = TANGENT;
    metalness = conductor;
    METALLIC = metalness * 0.72;
    float y = dot(pigment, vec3(0.2126, 0.7152, 0.0722));
    float chroma = family == 5 ? 1.12 : 1.075;
    ALBEDO = max(mix(vec3(y), pigment, chroma), vec3(0.0));
    glow = pigment * shadow_tint.rgb * 0.055 * occlusion;
""" + _TERRAIN_RIM + """

// Keep this lighting equation in sync with genshin_stylized.gdshader.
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
"""

func apply(player) -> void:
	var h = player.config.get("outdoor_horizon")
	if not h is Dictionary:
		return
	var center = h.get("center_xz", [0.0, 0.0])
	var cx = float(center[0])
	var cz = float(center[1])
	var safe_r = clampf(float(h.get("safe_radius", 6.0)), 2.0, 200.0)
	# The polygon's sides, not just its vertices, must cover the safe disk.
	var guard_inner = safe_r / cos(PI / SEGMENTS)
	var r_start = guard_inner + 2.0
	var outer_r = maxf(safe_r + 125.0, r_start + 125.0)
	var floor_y = clampf(float(h.get("floor_y", 0.0)), -1.0, 1.0)
	var base_y = floor_y - 0.004
	var hill_max = clampf(safe_r * 0.05, 0.35, 0.85)
	var ground_color = Color(str(h.get("ground_color", "7f9a54")))
	var tile = h.get("tile_m", [1.0, 1.0])
	var tile_x = maxf(float(tile[0]), 0.05)
	var tile_z = maxf(float(tile[1]), 0.05)
	var sky_ambient = clampf(float(h.get("sky_ambient", 0.45)), 0.0, 1.0)
	var req_far = outer_r + 45.0
	var positions = []
	for view in player.config.get("views", []):
		positions.append(view.eye)
	var feet = player.config.get("player", {}).get("feet")
	if feet != null:
		positions.append(feet)
	for xyz in positions:
		var p = Vector3(xyz[0], xyz[1], xyz[2])
		var horiz = Vector2(p.x - cx, p.z - cz).length() + outer_r
		var vert = maxf(absf(p.y - base_y), absf(p.y - (base_y + hill_max)))
		req_far = maxf(req_far, sqrt(horiz * horiz + vert * vert) + 45.0)
	player.cam.far = maxf(player.cam.far, req_far)

	var env: Environment = player.cam.environment
	_install_sky(player, env, ground_color, sky_ambient)
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_depth_begin = maxf(safe_r * 1.15, 14.0)
	env.fog_depth_end = safe_r + 100.0
	env.fog_depth_curve = 1.15
	env.fog_density = 0.90
	env.fog_light_color = env.sky.sky_material.sky_horizon_color
	# Every outdoor style now has a sky. Fog the terrain, leave the painted sky clear.
	env.fog_aerial_perspective = 0.90
	env.fog_sky_affect = 0.0

	# Scenery stays outside the editable hierarchy and has no collider.
	var previous = player.get_node_or_null("OutdoorHorizonBasin")
	if previous:
		previous.free()
	var tile_m = Vector2(tile_x, tile_z)
	var origin = Vector3(cx, base_y, cz)
	var source = _floor_shader(player.stage, str(h.get("source_part", "")))
	var mat = _terrain_material(source, player.profile, ground_color)
	mat.set_shader_parameter("center_xz", Vector2(cx, cz))
	if source.is_empty():
		mat.set_shader_parameter("floor_bounds", Vector4(cx, cz, cx, cz))
	mat.set_shader_parameter("tile_m", tile_m)
	mat.set_shader_parameter("fade_inner", 0.0)
	mat.set_shader_parameter("fade_outer", 4.5)
	mat.set_shader_parameter("mist_start", safe_r + 35.0)
	mat.set_shader_parameter("outer_r", outer_r)
	mat.set_shader_parameter("horizon_mist", env.fog_light_color)
	var basin = MeshInstance3D.new()
	basin.name = "OutdoorHorizonBasin"
	basin.mesh = _basin_mesh(origin, guard_inner, r_start, outer_r, hill_max, tile_m)
	basin.material_override = mat
	if not source.is_empty():
		basin.set_meta("floor_mat", source.mat)
	basin.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	player.add_child(basin)

static func _zenith_from_bg(bg: Color) -> Color:
	return Color(bg.r * 0.64, bg.g * 0.80, minf(bg.b * 1.08, 1.0))

func _install_sky(player, env: Environment, ground: Color, sky_ambient: float) -> void:
	if not player.has_meta("_horizon_base_env"):
		var original = env.sky.sky_material if env.sky else null
		player.set_meta("_horizon_base_env", {
			"ambient_color": env.ambient_light_color,
			"sky_top": original.sky_top_color if original else null,
			"sky_horizon": original.sky_horizon_color if original else null,
			"sky_ground_bottom": original.ground_bottom_color if original else null,
			"sky_ground_horizon": original.ground_horizon_color if original else null,
		})
	var baseline = player.get_meta("_horizon_base_env")
	if not env.sky:
		env.sky = Sky.new()
	env.background_mode = Environment.BG_SKY
	if baseline.sky_top != null:
		env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
		env.ambient_light_sky_contribution = sky_ambient
	else:
		env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	# Rebuilding the mesh while a mood is active must preserve its palette.
	var current = env.sky.sky_material
	if current is OutdoorSkyMaterial and current.get_shader_parameter("ground_color") == ground:
		return
	var sky = OutdoorSkyMaterial.new()
	sky.set_shader_parameter("ground_color", ground)
	sky.set_shader_parameter("cloud_style", 1.0 if player.profile.get("key") == "endfield" else 0.0)
	if baseline.sky_top != null:
		sky.sky_top_color = baseline.sky_top
		sky.sky_horizon_color = baseline.sky_horizon
		sky.ground_bottom_color = baseline.sky_ground_bottom.lerp(ground, 0.55)
		sky.ground_horizon_color = baseline.sky_ground_horizon.lerp(sky.sky_horizon_color, 0.60)
	else:
		sky.sky_top_color = _zenith_from_bg(env.background_color)
		sky.sky_horizon_color = env.background_color
		sky.ground_horizon_color = env.background_color.lerp(ground, 0.25)
		sky.ground_bottom_color = ground
		env.ambient_light_color = baseline.ambient_color.lerp(ground, 0.18)
	env.sky.sky_material = sky

func _floor_shader(stage, source_part: String = "") -> Dictionary:
	var floors = []
	for uid in ["Floor", "FloorSlab"]:
		var floor_node = stage.get_node_or_null(uid)
		if floor_node:
			floors.append(floor_node)
	for obj in stage.get_children():
		if str(obj.name).to_lower() in ["floor", "floorslab", "ground"] and obj not in floors:
			floors.append(obj)
	var items: Array[MeshInstance3D] = []
	for slab in floors:
		for child in slab.get_children():
			if child is MeshInstance3D:
				items.append(child)
	if source_part != "":
		for item in items:
			if str(item.get_meta("part", item.name)) == source_part or str(item.name) == source_part:
				var found = _first_floor_surface(item)
				if not found.is_empty():
					return found
	for item in items:
		var found = _first_floor_surface(item)
		if not found.is_empty():
			return found
	return {}

func _first_floor_surface(item: MeshInstance3D) -> Dictionary:
	if not item.mesh:
		return {}
	for i in item.mesh.get_surface_count():
		var src = item.get_surface_override_material(i)
		if not src is ShaderMaterial or src.get_shader_parameter("family") in [7, 9] \
				or src.get_shader_parameter("unlit"):
			continue
		var em_col = src.get_shader_parameter("emission_color")
		var em_fac = src.get_shader_parameter("emission_factor")
		if em_col is Color and maxf(em_col.r, maxf(em_col.g, em_col.b)) > 0.0:
			continue
		if em_fac is Vector3 and maxf(em_fac.x, maxf(em_fac.y, em_fac.z)) > 0.0:
			continue
		return {"mat": src, "item": item, "surface": i}
	return {}

func _terrain_material(source: Dictionary, profile: Dictionary, ground: Color) -> ShaderMaterial:
	var mat = ShaderMaterial.new()
	mat.shader = Shader.new()
	var use_cel = profile.get("surface_shader", "").contains("genshin")
	var use_atelier = not profile.get("textured", false) and not profile.get("world", false)
	mat.shader.code = _TERRAIN_CEL_SHADER if use_cel else (_TERRAIN_ATELIER_SHADER if use_atelier else _TERRAIN_MATTE_SHADER)
	if use_atelier:
		mat.set_shader_parameter("comic", bool(profile.get("comic", false)))
	# source_color converts the compiler's mean sRGB swatch to linear light once.
	mat.set_shader_parameter("base_meadow", ground)
	mat.set_shader_parameter("use_albedo_tex", false)
	mat.set_shader_parameter("vcol_inner", Vector3.ONE)
	if source.is_empty():
		return mat

	var src: ShaderMaterial = source.mat
	var item: MeshInstance3D = source.item
	var box = item.global_transform * item.get_aabb()
	mat.set_shader_parameter("floor_bounds", Vector4(box.position.x, box.position.z, box.end.x, box.end.z))
	for slot in ["facet", "family", "shadow_tint", "roughness", "metallic"]:
		var value = src.get_shader_parameter(slot)
		if value != null:
			mat.set_shader_parameter(slot, value)
	var fm = src.get_shader_parameter("macro_variation")
	mat.set_shader_parameter("floor_macro_w", float(fm) if fm != null else 0.0)
	var has_albedo = profile.get("textured", false) and src.get_shader_parameter("albedo_texture") != null
	if has_albedo:
		mat.set_shader_parameter("use_albedo_tex", true)
		for slot in ["albedo_texture", "normal_texture", "has_normal", "normal_scale",
				"ao_texture", "ao_strength", "ao_channel", "roughness_texture", "roughness_channel",
				"metallic_texture", "metallic_channel"]:
			var value = src.get_shader_parameter(slot)
			if value != null:
				mat.set_shader_parameter(slot, value)
		if src.get_shader_parameter("has_color"):
			var colors = item.mesh.surface_get_arrays(source.surface)[Mesh.ARRAY_COLOR]
			if colors is PackedColorArray and not colors.is_empty():
				var total = Vector3.ZERO
				for c in colors:
					total += Vector3(c.r, c.g, c.b)
				mat.set_shader_parameter("vcol_inner", total / colors.size())
	return mat

func _vertex(st: SurfaceTool, pos: Vector3, tile: Vector2) -> void:
	var uv = Vector2(pos.x, pos.z) / tile
	st.set_uv(uv)
	st.set_uv2(uv)
	st.add_vertex(pos)

func _basin_mesh(origin: Vector3, guard_inner: float, r_start: float, outer_r: float,
		hill_max: float, tile: Vector2) -> ArrayMesh:
	var st = SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	_vertex(st, origin, tile)
	for ring in HILL_RINGS + 2:
		var r = guard_inner if ring == 0 else lerpf(r_start, outer_r, float(ring - 1) / HILL_RINGS)
		var swell = smoothstep(r_start, r_start + 65.0, r) * (1.0 - smoothstep(outer_r - 42.0, outer_r, r))
		var start = 1 + ring * SEGMENTS
		for i in SEGMENTS:
			var theta = TAU * i / SEGMENTS
			var wave = (0.56 + 0.21 * sin(theta * 3.0 + r * 0.035) + 0.14 * cos(theta * 5.0 - 1.2)
					+ 0.09 * sin(theta * 7.0 + r * 0.06))
			var offset = Vector3(r * cos(theta), hill_max * swell * wave, r * sin(theta))
			_vertex(st, origin + offset, tile)
			# Increasing angle from +X toward +Z winds clockwise as seen from above.
			var a = start + i
			var b = start + (i + 1) % SEGMENTS
			var inner = 0 if ring == 0 else a - SEGMENTS
			st.add_index(inner)
			st.add_index(a)
			st.add_index(b)
			if ring > 0:
				st.add_index(inner)
				st.add_index(b)
				st.add_index(b - SEGMENTS)
	st.generate_normals()
	st.generate_tangents()
	return st.commit()

static func sync_mood(player, key: String, daylight: Dictionary) -> void:
	if not player.config.has("outdoor_horizon"):
		return
	var env: Environment = player.cam.environment
	var sky = env.sky.sky_material
	var ground = Color(str(player.config.outdoor_horizon.get("ground_color", "7f9a54")))
	if key == "day":
		sky.sky_top_color = daylight.sky_top
		sky.sky_horizon_color = daylight.sky_horizon
		sky.ground_horizon_color = daylight.ground_horizon
		sky.ground_bottom_color = daylight.sky_ground
		env.ambient_light_color = daylight.ambient_color
		env.fog_light_color = daylight.fog_light_color
	else:
		if not player.profile.get("textured", false):
			sky.sky_horizon_color = env.background_color
			sky.sky_top_color = _zenith_from_bg(env.background_color)
			sky.ground_horizon_color = env.background_color.lerp(ground, 0.25)
			env.ambient_light_color = env.ambient_light_color.lerp(ground, 0.18)
		var bounce = ground * sky.sky_horizon_color.lerp(Color.WHITE, 0.35)
		sky.ground_bottom_color = sky.ground_bottom_color.lerp(bounce, 0.45)
		sky.ground_horizon_color = sky.ground_horizon_color.lerp(sky.sky_horizon_color, 0.60)
		env.fog_light_color = sky.sky_horizon_color
	var basin = player.get_node_or_null("OutdoorHorizonBasin")
	if basin:
		basin.material_override.set_shader_parameter("horizon_mist", env.fog_light_color)
		if basin.has_meta("floor_mat"):
			var fm = basin.get_meta("floor_mat").get_shader_parameter("macro_variation")
			basin.material_override.set_shader_parameter("floor_macro_w", float(fm) if fm != null else 0.0)
