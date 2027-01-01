extends MultiMeshInstance3D

var host
var cfg
var low: Vector3
var span: Vector3
var origins = []
var colors = []
var samples = PackedVector3Array()
var facing = Basis.IDENTITY
var elapsed = 0.0
var foliage = []
var blowing = null
var energies = {}
var bed: AudioStreamPlayer
var noise = RandomNumberGenerator.new()
var filtered = 0.0

func apply(player):
	host = player
	cfg = player.config.atmosphere
	name = "Atmosphere"
	player.add_child(self)
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var b = cfg.bounds
	var corner = Vector3(b[0], b[2], b[4])
	var size = Vector3(b[1], b[3], b[5]) - corner
	var margin = (size * 0.45).min(Vector3.ONE * 0.22)
	low = corner + margin
	span = size - margin * 2.0
	var material = StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	material.vertex_color_use_as_albedo = true
	material.albedo_texture = _sprite()
	var quad = QuadMesh.new()
	quad.size = Vector2.ONE
	quad.material = material
	multimesh = MultiMesh.new()
	multimesh.transform_format = MultiMesh.TRANSFORM_3D
	multimesh.use_colors = true
	multimesh.mesh = quad
	multimesh.instance_count = clampi(roundi(88 * cfg.density), 64, 120)
	multimesh.custom_aabb = AABB(low, span).grow(0.2)
	var rng = RandomNumberGenerator.new()
	rng.seed = 9001
	for i in particle_count():
		origins.append(Vector3(rng.randf(), rng.randf(), rng.randf()) * span)
		var blend = rng.randf()
		var tint = Color(cfg.color).lerp(Color(cfg.secondary_color), blend)
		if cfg.preset == "petals":
			tint = tint.lerp(Color("fff0ce").lerp(Color("f27764"), blend), 0.32)
		colors.append(tint)
	samples.resize(particle_count())
	_draw_cloud()
	if cfg.wind > 0.0 and player.profile.textured:
		for mesh in player.stage.find_children("*", "MeshInstance3D", true, false):
			for surface in mesh.mesh.get_surface_count():
				var mat = mesh.get_active_material(surface)
				if mat is ShaderMaterial and mat.get_shader_parameter("family") == 5:
					foliage.append(mat)
	if cfg.get("audio", false) and AudioServer.get_driver_name() != "Dummy" and DisplayServer.get_name() != "headless":
		bed = AudioStreamPlayer.new()
		bed.stream = AudioStreamGenerator.new()
		bed.stream.mix_rate = 22050
		bed.stream.buffer_length = 0.25
		bed.volume_db = -26
		noise.seed = 904
		add_child(bed)
	set_enabled(true)

func _sprite():
	var image = Image.create(32, 32, false, Image.FORMAT_RGBA8)
	var crisp = cfg.preset in ["cyber_rain", "sparks"]
	for y in 32:
		for x in 32:
			var p = (Vector2(x, y) - Vector2(15.5, 15.5)) / 16.0
			var radius = p.length()
			if cfg.preset == "cyber_rain":
				radius = maxf(absf(p.x), absf(p.y))
			var alpha = 1.0 - smoothstep(0.58 if crisp else 0.0, 1.0, radius)
			image.set_pixel(x, y, Color(1, 1, 1, alpha))
	return ImageTexture.create_from_image(image)

func _draw_cloud():
	var t = elapsed
	var delicate = not cfg.get("outdoor", false) and cfg.preset in ["hearth_embers", "dust_motes", "sparks"]
	facing = host.cam.global_basis
	for i in particle_count():
		var phase = i * 2.39996
		var pulse = sin(phase + 1.6 * t)
		var drift = cfg.wind * t
		var offset = Vector3(0.09 * drift + 0.14 * sin(phase + t * 0.45),
			0.12 * cos(phase + t * 0.36), 0.09 * sin(t * 0.55 - phase))
		var scale_xy = Vector2(0.024, 0.024)
		var angle = 0.0
		var alpha = 0.48
		match cfg.preset:
			"petals":
				offset = Vector3(0.52 * drift + 0.12 * pulse, -0.16 * t, 0.21 * drift)
				scale_xy = Vector2(0.078, 0.031 + 0.014 * pulse)
				angle = phase + 0.85 * sin(phase + t * 2.2)
				alpha = 0.88
			"fireflies":
				offset = Vector3(0.32 * cos(phase + t * 0.6), 0.12 * pulse, 0.32 * sin(phase + t * 0.6))
				scale_xy = Vector2.ONE * (0.047 + 0.014 * pulse)
				alpha = 0.65 + 0.34 * pulse
			"cyber_rain":
				offset = Vector3(2.0 * drift, -t * (3.4 + 0.7 * sin(phase)), 0.25 * drift)
				scale_xy = Vector2(0.009, 0.21)
				angle = 0.12 + 0.2 * cfg.wind
				alpha = 0.65
			"hearth_embers":
				offset = Vector3(0.15 * pulse, t * (0.22 + 0.08 * cos(phase)), 0.19 * drift)
				scale_xy = Vector2(0.027, 0.042)
				angle = pulse * 0.45
				alpha = 0.75 + 0.22 * pulse
			"sparks":
				offset = Vector3(0.4 * drift, 0.16 * t, 0.09 * pulse)
				scale_xy = Vector2(0.014, 0.036)
				angle = phase + t * 0.65
				alpha = 0.64 + 0.34 * pulse
		if delicate: scale_xy *= 0.7
		var local = (origins[i] + offset).posmodv(span)
		var edge = local.min(span - local)
		var tint: Color = colors[i]
		tint.a = alpha * smoothstep(0.0, 0.16, edge[edge.min_axis_index()]) * minf(cfg.density, 1.0)
		samples[i] = low + local
		var axes = facing * Basis(Vector3.BACK, angle) * Basis.from_scale(Vector3(scale_xy.x, scale_xy.y, 1))
		multimesh.set_instance_transform(i, Transform3D(axes, samples[i]))
		multimesh.set_instance_color(i, tint)

func _wind(on):
	on = on and bool(cfg.get("outdoor", false)) and not bool(host.film)
	if blowing == on: return
	blowing = on
	for mat in foliage:
		mat.set_shader_parameter("wind_strength", cfg.wind if on else 0.0)

func _breathe():
	for light in host.get_children():
		if not light is OmniLight3D: continue
		# A mood switch may have assigned a fresh base since our last frame.
		if not energies.has(light) or light.light_energy != energies[light].last:
			energies[light] = {"base":light.light_energy, "last":light.light_energy}
		var row = energies[light]
		var phase = elapsed * 1.7 + light.get_index()
		light.light_energy = row.base * (1.0 + 0.06 * cfg.flicker * sin(phase))
		row.last = light.light_energy

func _freeze():
	_wind(false)
	for light in energies:
		if is_instance_valid(light) and light.light_energy == energies[light].last:
			light.light_energy = energies[light].base
	energies.clear()
	if bed and bed.playing: bed.stop()

func _audio():
	if not bed.playing: bed.play()
	var playback = bed.get_stream_playback()
	for i in playback.get_frames_available():
		filtered = lerpf(filtered, noise.randf_range(-1.0, 1.0), 0.045)
		playback.push_frame(Vector2.ONE * filtered)

func set_enabled(flag):
	visible = flag
	if visible and not host.film:
		_wind(cfg.wind > 0.0)
		if bed: _audio()
	else:
		_freeze()

func is_enabled():
	return visible

func particle_count():
	return multimesh.instance_count

func sample_positions():
	return samples.duplicate()

func step(delta):
	if not visible or host.film:
		_freeze()
		return
	elapsed += delta
	_draw_cloud()
	_wind(cfg.wind > 0.0)
	if cfg.flicker > 0.0: _breathe()
	if bed: _audio()

func _process(delta):
	if host.film:
		_freeze()
		# Keep the same instant while orienting the quads for each review camera.
		if visible and facing != host.cam.global_basis: _draw_cloud()
	elif visible:
		step(delta)
