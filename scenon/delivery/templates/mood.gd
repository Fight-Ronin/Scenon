extends "res://walk.gd"

const MOOD_ORDER = ["day", "golden", "night"]
const CONTOUR_LAYER = 1 << 19
const MAX_AUTO_LIGHTS = 6
var mood = "day"
var daylight = {}
var local_rig = []
var luminous_sources = []
var emitters = []
var window_panes = []
var reflection: ReflectionProbe
var headless = DisplayServer.get_name() == "headless"

func _ready():
	super()
	var env = cam.environment
	daylight = {
		"basis":sun.basis, "angles":sun.rotation_degrees,
		"sun_color":sun.light_color, "sun_energy":sun.light_energy,
		"ambient":env.ambient_light_energy, "ambient_color":env.ambient_light_color,
		"background":env.background_color, "background_energy":env.background_energy_multiplier,
		"exposure":env.tonemap_exposure, "bloom_intensity":env.glow_intensity,
	}
	if env.sky:
		var sky = env.sky.sky_material
		daylight.merge({"sky_top":sky.sky_top_color, "sky_horizon":sky.sky_horizon_color,
			"ground_horizon":sky.ground_horizon_color, "sky_ground":sky.ground_bottom_color})
	if env.fog_enabled:
		daylight.fog_light_color = env.fog_light_color
	daylight.make_read_only()
	_build_local_rig(env)
	if can_reflect():
		var shared = WorldEnvironment.new()
		shared.environment = env
		add_child(shared)
		ink.quad.layers = CONTOUR_LAYER
		cam.cull_mask |= CONTOUR_LAYER
	apply_mood(config.get("mood", "day"))

func _emission_model():
	if profile.has("emission_model"):
		return profile.emission_model
	var project = ProjectSettings.get_setting("scenon/style_profile", {})
	if project.get("key") == profile.get("key") and project.has("emission_model"):
		return project.emission_model
	# In legacy profiles only the factor-based textured rig reflected the sky.
	if profile.get("textured", false):
		return "factor" if profile.get("env_defaults", {}).get("reflect_sky", false) else "additive"
	return "facet"

func _emission_rgb(mat, mesh, surface):
	# glTF factors are linear. Shader source colors and light_color use sRGB.
	var factor = mat.get_shader_parameter("emission_factor")
	var glow = factor.max(Vector3.ZERO) if factor is Vector3 else Vector3.ZERO
	var model = _emission_model()
	var use_factor = model in ["factor", "insert"]
	if use_factor and glow != Vector3.ZERO:
		return glow
	var color = mat.get_shader_parameter("emission_color")
	if color is Color:
		var linear = color.srgb_to_linear()
		return Vector3(linear.r, linear.g, linear.b)
	var facet = mat.get_shader_parameter("facet")
	var base = facet.srgb_to_linear() if facet is Color else Color.BLACK
	var rgb = Vector3(base.r, base.g, base.b)
	# Toon and Ink bake their swatches into linear vertex colors.
	if mat.get_shader_parameter("has_color"):
		var colors = mesh.surface_get_arrays(surface)[Mesh.ARRAY_COLOR]
		if colors is PackedColorArray and not colors.is_empty():
			var total = Vector3.ZERO
			for c in colors:
				total += Vector3(c.r, c.g, c.b)
			rgb *= total / colors.size()
	rgb = rgb.max(Vector3.ZERO)
	if model == "additive":
		return glow + 1.85 * rgb
	if use_factor:
		# Match the surface shader's insert_gain.
		if base.r < .3 and base.b > .5: return rgb * 2.4
		if base.r > .8 and base.b < .3: return rgb * 2.1
		return rgb * .85
	return rgb * 1.55

func _is_vertical_glass_pane(item: MeshInstance3D, surface: int) -> bool:
	var arrays = item.mesh.surface_get_arrays(surface)
	if arrays.is_empty(): return false
	var verts = arrays[Mesh.ARRAY_VERTEX]
	if not (verts is PackedVector3Array) or verts.size() < 3: return false
	var idx = arrays[Mesh.ARRAY_INDEX]
	var xf = item.global_transform
	var world_verts = PackedVector3Array()
	world_verts.resize(verts.size())
	for k in verts.size():
		world_verts[k] = xf * verts[k]
	var area_total = 0.0
	var area_vert = 0.0
	var dom_area = 0.0
	var dom_n = Vector3.ZERO
	var count = idx.size() if (idx is PackedInt32Array and not idx.is_empty()) else world_verts.size()
	var t = 0
	while t + 2 < count:
		var a = world_verts[idx[t]] if (idx is PackedInt32Array and not idx.is_empty()) else world_verts[t]
		var b = world_verts[idx[t + 1]] if (idx is PackedInt32Array and not idx.is_empty()) else world_verts[t + 1]
		var c = world_verts[idx[t + 2]] if (idx is PackedInt32Array and not idx.is_empty()) else world_verts[t + 2]
		var cross = (b - a).cross(c - a)
		var area = cross.length()
		if area > 1e-8:
			area_total += area
			var n = cross / area
			if absf(n.y) < 0.25:
				area_vert += area
				if area > dom_area:
					dom_area = area
					dom_n = n
		t += 3
	if area_total <= 1e-8 or area_vert / area_total < 0.68 or dom_area <= 1e-8:
		return false
	var horiz_n = Vector3(dom_n.x, 0.0, dom_n.z).normalized()
	if horiz_n.length_squared() < 0.5:
		return false
	var tangent = horiz_n.cross(Vector3.UP).normalized()
	var min_n = INF; var max_n = -INF
	var min_w = INF; var max_w = -INF
	var min_y = INF; var max_y = -INF
	for v in world_verts:
		var pn = v.dot(horiz_n)
		var pw = v.dot(tangent)
		min_n = minf(min_n, pn); max_n = maxf(max_n, pn)
		min_w = minf(min_w, pw); max_w = maxf(max_w, pw)
		min_y = minf(min_y, v.y); max_y = maxf(max_y, v.y)
	var thick = max_n - min_n
	var width = max_w - min_w
	var height = max_y - min_y
	var mid_y = 0.5 * (min_y + max_y)
	return (height >= 0.40 and (mid_y >= 0.55 or height >= 0.60)
		and thick <= 0.25 and minf(width, height) > 0.0 and thick <= 0.22 * minf(width, height))

func _scan_emission(obj, bounds, env, locked_uids, editable_uids):
	var pieces = 0
	var em_pos = Vector3.ZERO
	var rgb = Vector3.ZERO
	var area = 0.
	var obj_locked = (str(obj.name) in locked_uids) and not (str(obj.name) in editable_uids)
	for item in obj.get_children():
		if not item is MeshInstance3D or not item.mesh: continue
		var box = item.get_aabb()
		var scale_v = item.global_transform.basis.get_scale().abs()
		var size = box.size * scale_v
		var wbox = item.global_transform * box
		var large_surface = maxf(wbox.size.x, wbox.size.z) >= 5.0 or (wbox.size.y >= 3.0 and maxf(wbox.size.x, wbox.size.z) >= 4.0)
		var luminous = false
		for i in item.mesh.get_surface_count():
			var mat = item.get_active_material(i)
			if not mat is ShaderMaterial: continue
			var fam = mat.get_shader_parameter("family")
			if profile.textured and large_surface:
				if fam == 5:
					mat.set_shader_parameter("macro_variation", 1.0)
				elif fam in [0, 1, 2]:
					mat.set_shader_parameter("macro_variation", 0.55)
			if fam == 6 and obj_locked and _is_vertical_glass_pane(item, i):
				window_panes.append(mat)
			if fam != 7: continue
			var radiance = _emission_rgb(mat, item.mesh, i)
			var gain = mat.get_shader_parameter("emission_gain")
			if gain is float: radiance *= maxf(0.0, gain)
			if radiance == Vector3.ZERO: continue
			luminous = true
			rgb += radiance
			# Only textured surfaces have emission_factor, even when every outdoor style has a sky.
			if not headless and profile.textured and env.sky:
				emitters.append(mat)
		if luminous:
			em_pos += item.global_transform * box.get_center()
			pieces += 1
			# Box surface area also gives flat emissive panels a useful priority.
			area += 2. * (size.x * size.y + size.y * size.z + size.z * size.x)
	if pieces == 0: return false
	var peak = rgb[rgb.max_axis_index()]
	if peak <= 0.: return false
	rgb /= peak
	var em_col = Color(rgb.x, rgb.y, rgb.z).linear_to_srgb()
	luminous_sources.append({"obj":obj, "bounds": bounds, "pos": em_pos / pieces, "color": em_col, "volume": area})
	return true

func _build_local_rig(env):
	var windows = []
	var fixtures = []
	var locked_uids = config.get("locked", [])
	var editable_uids = config.get("editable", [])
	for obj in stage.get_children():
		var uid = str(obj.name).to_lower()
		var span = obj.get_meta("span")
		var bounds = obj.global_transform * AABB(-span * .5, span)
		if "window" in uid:
			windows.append(bounds)
		var luminous = _scan_emission(obj, bounds, env, locked_uids, editable_uids)
		if luminous or "lamp" in uid or "chandelier" in uid or "pendant" in uid or "fixture" in uid or "sconce" in uid:
			fixtures.append(bounds)
	luminous_sources.sort_custom(func(a, b): return a.volume > b.volume)
	var positions = []
	for light in get_children():
		if light is OmniLight3D:
			var role = "other"
			if light.light_size >= 1. and nearest(light.global_position, windows) <= 1.5:
				role = "window"
			elif nearest(light.global_position, fixtures) <= 1.:
				role = "practical"
				var closest = 1.
				var tint = light.light_color
				for source in luminous_sources:
					var distance = nearest(light.global_position, [source.bounds])
					if source.color.s > .25 and distance <= closest:
						closest = distance
						tint = source.color
				light.light_color = light.light_color.lerp(tint, .5)
			_register_light(light, role, positions)
	# Preserve world.json order and count only lights we actually add toward the cap.
	var authored = positions.size()
	for source in luminous_sources:
		if positions.size() - authored >= MAX_AUTO_LIGHTS: break
		if positions.any(func(pos): return nearest(pos, [source.bounds]) <= 1.2 + 1e-4): continue
		var light = OmniLight3D.new()
		add_child(light)
		var uid = str(source.obj.name)
		light.set_meta("source_uid", uid)
		light.set_meta("source_offset", source.obj.to_local(source.pos))
		auto_lights[uid] = light
		sync_auto_light(source.obj)
		light.light_color = source.color
		light.light_energy = .65
		light.omni_range = 4.5
		light.light_size = .35
		light.omni_attenuation = 1.15
		light.shadow_enabled = false
		_register_light(light, "practical", positions)
	local_rig.make_read_only()
	emitters.make_read_only()
	window_panes.make_read_only()

func _register_light(light, role, positions):
	positions.append(light.global_position)
	local_rig.append([light, light.light_energy, role, light.omni_range, light.omni_attenuation, light.light_color])

func refresh(note=""):
	super(note)
	info.text = "[M] Mood     ·     " + info.text

func nearest(point3, boxes):
	var distance = INF
	for box in boxes:
		distance = minf(distance, point3.distance_to(point3.clamp(box.position, box.end)))
	return distance

func can_reflect():
	return (not headless and profile.textured and not config.has("outdoor_horizon")
		and config.has("interior_bounds") and config.get("reflection_probe", true)
		and RenderingServer.get_current_rendering_method() == "forward_plus"
		and RenderingServer.get_rendering_device() != null)

func capture_offset(center, size):
	# Only move the capture origin when a piece actually encloses the box center.
	for obj in stage.get_children():
		for item in obj.get_children():
			if not (item.global_transform * item.get_aabb()).has_point(center): continue
			var p = config.player
			var feet = vec(p.feet)
			var direction = vec(p.at) - feet
			direction.y = 0.
			var clear = feet + direction.normalized() * p.walk_m * .5 + Vector3.UP * p.height * .75
			return (clear - center).clamp(-size * .48, size * .48)
	return Vector3.ZERO

func recapture():
	if is_instance_valid(reflection): reflection.free()
	reflection = ReflectionProbe.new()
	var b = config.interior_bounds
	var lo = Vector3(b[0], b[2], b[4])
	var hi = Vector3(b[1], b[3], b[5])
	reflection.position = (hi + lo) * .5
	reflection.size = hi - lo - Vector3.ONE * .08
	reflection.origin_offset = capture_offset(reflection.position, reflection.size)
	reflection.max_distance = (hi - lo).length()
	reflection.interior = true
	reflection.box_projection = true
	reflection.update_mode = ReflectionProbe.UPDATE_ONCE
	reflection.ambient_mode = ReflectionProbe.AMBIENT_DISABLED
	reflection.enable_shadows = false
	reflection.blend_distance = .2
	reflection.mesh_lod_threshold = 1.
	reflection.intensity = profile.env_defaults.reflection_intensity
	reflection.cull_mask = (1 << 20) - 1 - CONTOUR_LAYER
	add_child(reflection)

func apply_mood(key):
	var preset = config.presets[key]
	var env = cam.environment
	mood = key
	sun.basis = daylight.basis
	if preset.has("elevation"):
		var angles = daylight.angles
		angles.x = preset.elevation
		sun.rotation_degrees = angles
	sun.light_color = Color(preset.sun_color) if preset.has("sun_color") else daylight.sun_color
	sun.light_energy = preset.get("sun_energy", daylight.sun_energy)
	env.ambient_light_color = Color(preset.ambient_color) if preset.has("ambient_color") else daylight.ambient_color
	env.ambient_light_energy = preset.get("ambient", daylight.ambient)
	env.background_color = Color(preset.background) if preset.has("background") else daylight.background
	env.background_energy_multiplier = preset.get("background_energy", daylight.background_energy)
	env.glow_intensity = preset.get("bloom_intensity", daylight.bloom_intensity)
	env.tonemap_exposure = preset.get("exposure", daylight.exposure)
	if env.sky:
		var sky = env.sky.sky_material
		sky.sky_top_color = Color(preset.sky_top) if preset.has("sky_top") else daylight.sky_top
		sky.sky_horizon_color = Color(preset.sky_horizon) if preset.has("sky_horizon") else daylight.sky_horizon
		sky.ground_horizon_color = Color(preset.ground_horizon) if preset.has("ground_horizon") else daylight.ground_horizon
		sky.ground_bottom_color = Color(preset.sky_ground) if preset.has("sky_ground") else daylight.sky_ground
	if config.has("outdoor_horizon"):
		load("res://horizon.gd").sync_mood(self, key, daylight)
	var total = 0.
	var peak = 0.
	for row in local_rig:
		var energy = row[1] * preset.get(row[2], 1.)
		total += energy
		peak = maxf(peak, energy)
	var budget = maxf(1., maxf(peak / 1.4, total / 3.2))
	for row in local_rig:
		row[0].light_energy = row[1] * preset.get(row[2], 1.) / budget
		if row[2] == "practical":
			row[0].omni_range = minf(row[3] * 1.25, maxf(row[3], 5.8)) if key == "night" else row[3]
			row[0].omni_attenuation = minf(row[4], 1.12) if key == "night" else row[4]
			row[0].light_color = row[5]
	for mat in emitters:
		update_emission(mat, preset.emissive)
	var w_glow = 0.85 if key == "night" else (0.28 if key == "golden" else 0.0)
	for mat in window_panes:
		mat.set_shader_parameter("night_window_glow", w_glow)
	if can_reflect(): recapture()

func _unhandled_input(e):
	if e is InputEventKey and e.keycode == KEY_M:
		if not headless and not film and e.pressed and not e.echo and e.get_modifiers_mask() == 0:
			apply_mood(MOOD_ORDER[(MOOD_ORDER.find(mood) + 1) % MOOD_ORDER.size()])
			refresh("Mood  ·  " + mood.capitalize())
		return
	super(e)

func record(folder):
	for i in 24: await RenderingServer.frame_post_draw
	await super(folder)
