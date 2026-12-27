extends "res://walk.gd"

const MOOD_ORDER = ["day", "golden", "night"]
const CONTOUR_LAYER = 1 << 19
var mood = "day"
var daylight = {}
var local_rig = []
var emitters = []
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
	daylight.make_read_only()
	var windows = []
	var fixtures = []
	for obj in stage.get_children():
		var uid = str(obj.name).to_lower()
		var bounds = AABB(obj.position - obj.get_meta("span") * .5, obj.get_meta("span"))
		if "window" in uid:
			windows.append(bounds)
		var luminous = false
		for item in obj.get_children():
			for i in item.mesh.get_surface_count():
				var mat = item.get_surface_override_material(i)
				if mat.get_shader_parameter("family") != 7: continue
				luminous = true
				if not headless and env.sky:
					emitters.append([mat, mat.get_shader_parameter("facet"), mat.get_shader_parameter("emission_factor")])
		if luminous or "lamp" in uid or "chandelier" in uid or "pendant" in uid or "fixture" in uid or "sconce" in uid:
			fixtures.append(bounds)
	for light in get_children():
		if light is OmniLight3D:
			var role = "other"
			if light.light_size >= 1. and nearest(light.position, windows) <= 1.5:
				role = "window"
			elif nearest(light.position, fixtures) <= 1.:
				role = "practical"
			local_rig.append([light, light.light_energy, role])
	local_rig.make_read_only()
	emitters.make_read_only()
	if can_reflect():
		var shared = WorldEnvironment.new()
		shared.environment = env
		add_child(shared)
		ink.quad.layers = CONTOUR_LAYER
		cam.cull_mask |= CONTOUR_LAYER
	apply_mood(config.get("mood", "day"))

func refresh(note=""):
	super(note)
	info.text = "[M] Mood     ·     " + info.text

func nearest(point3, boxes):
	var distance = INF
	for box in boxes:
		distance = minf(distance, point3.distance_to(point3.clamp(box.position, box.end)))
	return distance

func can_reflect():
	return (not headless and profile.textured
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
	var total = 0.
	var peak = 0.
	for row in local_rig:
		var energy = row[1] * preset.get(row[2], 1.)
		total += energy
		peak = maxf(peak, energy)
	var budget = 1. if key == "day" else maxf(1., maxf(peak / 1.4, total / 3.2))
	for row in local_rig:
		row[0].light_energy = row[1] * preset.get(row[2], 1.) / budget
	for row in emitters:
		# Scalar inserts use facet in linear light, with a zero emission_factor selecting the shader gain.
		var color = row[1]
		if preset.emissive != 1.:
			color = (color.srgb_to_linear() * preset.emissive).linear_to_srgb()
			color.a = row[1].a
		row[0].set_shader_parameter("facet", color)
		row[0].set_shader_parameter("emission_factor", row[2] * preset.emissive)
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
