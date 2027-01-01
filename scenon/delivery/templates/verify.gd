extends SceneTree

# Run twice against the same unpacked project. Only the saved layout crosses
# the process boundary. Derive the expected edit again from the original world.
var player
var failed = false
var original = {}
var moved = []
var shift = Vector3.ZERO
var report = {"pieces":0, "bodies":0, "colliders":0, "routes":[]}

func _initialize():
	verify.call_deferred()

func expect(ok, message):
	if not ok:
		failed = true
		push_error(message)

func press(code, ctrl=false):
	var key = InputEventKey.new()
	key.keycode = code
	key.pressed = true
	key.ctrl_pressed = ctrl
	player._unhandled_input(key)

func prepare(config):
	var probe = config.probe
	shift = player.vec(probe.shift)
	expect(shift.is_finite() and not shift.is_zero_approx(), "Invalid displacement")
	expect(probe.uid in config.editable, "Probe must be editable")
	moved.append(probe.uid)
	# Attachments are rigid. Loads move only when carried by their support.
	var i = 0
	while i < moved.size():
		for edge in config.get("relations", []):
			if edge.parent == moved[i] and edge.kind in ["support","attach"] and edge.child not in moved:
				moved.append(edge.child)
			if edge.child == moved[i] and edge.kind == "attach" and edge.parent not in moved:
				moved.append(edge.parent)
		i += 1
	for uid in moved + config.locked + config.editable:
		expect(player.last.has(uid), "Missing object " + uid)
	for uid in config.locked:
		expect(uid not in moved, "Probe would move protected object " + uid)
		player.choose(player.stage.get_node_or_null(NodePath(uid)))
		expect(player.selected == null, "Selectable protected object " + uid)
	player.choose(null)
	for obj in player.stage.get_children():
		var uid = str(obj.name)
		var options = config.objects[uid]
		var solid = options.get("collider", options.get("collision", true))
		if options.has("center"):
			expect(obj.global_position.distance_to(player.vec(options.center)) <= .0005,
				"World center mismatch " + uid)
		original[obj] = obj.global_transform
		expect(obj.get_child_count() > 0, "Empty object " + uid)
		for mesh in obj.get_children():
			report.pieces += 1
			original[mesh] = mesh.global_transform
			expect(mesh.mesh != null and mesh.is_visible_in_tree(), "Missing mesh " + uid)
			for index in mesh.mesh.get_surface_count():
				var material = mesh.get_surface_override_material(index)
				expect(material is ShaderMaterial and material.shader != null, "Missing shader " + uid)
			expect(mesh.get_child_count() == int(solid), "Collider count " + uid)
			if not solid or not mesh.get_child_count(): continue
			var body = mesh.get_child(0)
			expect(body is StaticBody3D and body.collision_layer & 1, "Inactive body " + uid)
			expect(body.get_child_count() == 1, "Missing shape " + uid)
			if not body.get_child_count(): continue
			var shape = body.get_child(0)
			expect(not shape.disabled and shape.shape is ConcavePolygonShape3D, "Invalid collider " + uid)
			expect(shape.global_transform.is_equal_approx(mesh.global_transform), "Misaligned collider " + uid)
			original[body] = body.global_transform
			original[shape] = shape.global_transform
			report.bodies += 1
			if uid == probe.uid: report.colliders += 1
	expect(report.colliders > 0, "No collider on probe")
	return not failed

func check_pose(edited, label):
	# Check all visible parts, static bodies and shapes, including bystanders.
	for obj in player.stage.get_children():
		var uid = str(obj.name)
		var delta = shift if edited and uid in moved else Vector3.ZERO
		for node in [obj] + obj.find_children("*", "Node3D", true, false):
			var expected = original[node].translated(delta)
			var actual = node.global_transform
			if node is StaticBody3D:
				actual = PhysicsServer3D.body_get_state(node.get_rid(), PhysicsServer3D.BODY_STATE_TRANSFORM)
			expect(actual.origin.distance_to(expected.origin) < .00001 and actual.basis.is_equal_approx(expected.basis),
				label + " unexpected transform " + str(node.get_path()))
			if not delta.is_zero_approx():
				expect(actual.origin != original[node].origin, label + " no movement " + uid)
		var tinted = edited and player.profile.textured and uid==player.config.probe.uid
		expect(player.state(obj)[4] == (1 if tinted else player.last[uid][4]), label + " unexpected tint " + uid)
	if not edited: expect(player.snapshot() == player.last, label + " layout mismatch")
	return true

func digest(bytes):
	var ctx = HashingContext.new()
	ctx.start(HashingContext.HASH_SHA256)
	ctx.update(bytes)
	return ctx.finish().hex_encode()

func inspect_bindings():
	var shader_path = player.profile.surface_shader
	var rows = {}
	var cache = {}
	for obj in player.stage.get_children():
		for mesh in obj.get_children():
			for i in mesh.mesh.get_surface_count():
				var mat = mesh.get_surface_override_material(i)
				expect(mat.resource_local_to_scene and mat.shader.resource_path==shader_path,"Unexpected material")
				var maps = {}
				for key in ["albedo","normal","ao","roughness","metallic","emission"]:
					var tex = mat.get_shader_parameter(key+"_texture")
					if tex == null: continue
					expect(tex is ImageTexture,"Expected embedded image " + key)
					if not cache.has(tex):
						var image = tex.get_image()
						expect(image != null and not image.is_empty(),"Lost image " + key)
						if image == null: continue
						if min(image.get_width(),image.get_height()) > 1:
							expect(image.has_mipmaps(),"Lost mipmaps " + key)
						image = image.duplicate()
						image.clear_mipmaps()
						image.convert(Image.FORMAT_RGBA8)
						cache[tex] = {"size":[image.get_width(),image.get_height()],"sha256":digest(image.get_data())}
					var entry = cache[tex].duplicate()
					entry.uv = mat.get_shader_parameter(key+"_uv")
					entry.channel = mat.get_shader_parameter(key+"_channel") if key in ["ao","roughness","metallic"] else -1
					entry.srgb = ("sampler2D "+key+"_texture : source_color") in mat.shader.code
					maps[key] = entry
				expect(mat.get_shader_parameter("has_normal") == maps.has("normal"),"Normal map disabled")
				var color = mat.get_shader_parameter("facet").srgb_to_linear()
				var glow = mat.get_shader_parameter("emission_factor")
				var factors = {"facet":[color.r,color.g,color.b,color.a],"emission":[glow.x,glow.y,glow.z]}
				for key in ["roughness","metallic","normal_scale","cull","cutoff","ao_strength"]:
					factors[key] = mat.get_shader_parameter(key)
				var arrays = mesh.mesh.surface_get_arrays(i)
				var indices = arrays[Mesh.ARRAY_INDEX]
				var mode = mat.get_shader_parameter("alpha_mode")
				expect(mode in [0,1],"Invalid alpha mode")
				var tangents = arrays[Mesh.ARRAY_TANGENT]
				var expanded = PackedFloat32Array()
				for j in range(0,indices.size(),3):
					for corner in [j,j+2,j+1]:
						var start = 4*indices[corner]
						expanded.append_array(tangents.slice(start,start+4))
				var charts = {}
				for k in 2:
					var uv = arrays[Mesh.ARRAY_TEX_UV+k]
					if uv == null: continue
					var corners = PackedVector2Array()
					# Restore glTF winding from Godot's clockwise index buffer.
					for j in range(0,indices.size(),3):
						corners.append(uv[indices[j]])
						corners.append(uv[indices[j+2]])
						corners.append(uv[indices[j+1]])
					charts["TEXCOORD_"+str(k)] = digest(corners.to_byte_array())
				var name_key = str(mesh.name)
				expect(not rows.has(name_key),"Duplicate surface " + name_key)
				rows[name_key] = {"uid":str(obj.name),"surface":i,"maps":maps,"charts":charts,
					"family":mat.get_shader_parameter("family"),"alpha_mode":"MASK" if mode == 1 else "OPAQUE",
					"tangents":Marshalls.raw_to_base64(expanded.to_byte_array().compress(FileAccess.COMPRESSION_DEFLATE)),
					"factors":factors,"has_color":mat.get_shader_parameter("has_color")}
	return rows

func check_paint(active, swatch):
	for obj in player.stage.get_children():
		var probe = str(obj.name) == player.config.probe.uid
		for item in obj.get_children():
			for i in item.mesh.get_surface_count():
				var mat = item.get_surface_override_material(i)
				expect(mat.get_shader_parameter("selected") == float(active and probe),"Selection leakage")
				expect(mat.get_shader_parameter("tint") == player.palette[swatch if probe else 0],"Tint leakage")
	expect(inspect_bindings() == report.textures, "Bindings changed during edit")

func verify():
	var args = OS.get_cmdline_user_args()
	if args.size() != 2 or args[0] not in ["save", "reopen"] or not args[1].is_absolute_path():
		push_error("Expected save|reopen ABSOLUTE_LAYOUT_PATH")
		quit(1)
		return
	var save = args[0] == "save"
	player = load(ProjectSettings.get_setting("application/run/main_scene")).instantiate()
	root.add_child(player)
	await physics_frame
	await physics_frame
	var config = player.config
	if not prepare(config) or not check_pose(false, "original") or failed:
		quit(1)
		return
	var textured = player.profile.textured
	if textured:
		report.textures = inspect_bindings()
		check_paint(false,0)
	if save:
		for i in player.stage.get_child_count():
			press(KEY_BRACKETRIGHT)
			if player.selected and str(player.selected.name) == config.probe.uid: break
		expect(player.selected and str(player.selected.name) == config.probe.uid, "Probe selection failed")
		if textured: check_paint(true,0)
		player.change(shift,0.,int(textured))
		if textured: check_paint(true,1)
		player.choose(null)
	elif not player.open_layout(args[1]):
		push_error("Cannot reopen layout")
		quit(1)
		return
	await physics_frame
	expect(check_pose(true, args[0]), "Failed to apply edit")
	if textured: check_paint(false,1)
	press(KEY_Z, true)
	await physics_frame
	expect(check_pose(false, "undo"), "Undo failed")
	if textured: check_paint(false,0)
	press(KEY_Y, true)
	await physics_frame
	expect(check_pose(true, "redo"), "Redo failed")
	if textured: check_paint(false,1)
	if save and not failed:
		expect(player.store_layout(args[1]), "Cannot write layout")
	press(KEY_Z, true)
	await physics_frame
	expect(check_pose(false, "restore"), "Restore failed")
	if textured: check_paint(false,0)
	if textured:
		player.choose(player.stage.get_node(NodePath(config.probe.uid)))
		press(KEY_T)
		check_paint(true,1)
		player.choose(null)
		press(KEY_Z,true)
		check_paint(false,0)
		report.isolated = not failed
	if save and not failed:
		expect(await walk_routes(config), "Walk test failed")
	report.merge({"phase":args[0], "pid":OS.get_process_id(), "style":config.style,
		"passed":not failed, "groups":player.stage.get_child_count(), "editable":player.editable_ids.size(),
		"locked":config.locked.size(), "uid":config.probe.uid, "shift":config.probe.shift,
		"moved":moved, "undo":true, "redo":true, "save_roundtrip":not save,
		"radius":config.player.radius, "height":config.player.height})
	if not failed: print("VERIFY PASS ", JSON.stringify(report))
	quit(int(failed))

func xz(v):
	return [v.x,v.z]

func floor_point(pair,y):
	return Vector3(pair[0],y,pair[1])

func terminal_status(travel, target, end_y, expected_y, blockers):
	if blockers:
		return "blocked"
	if travel > target + .08:
		return "overshoot"
	if absf(end_y - expected_y) > .12:
		return "wrong_elevation"
	return "reached"

func segment(id,a,b):
	var delta_xz = Vector3(b.x - a.x, 0.0, b.z - a.z)
	var direction = delta_xz.normalized()
	var target = delta_xz.length()
	var end_y = a.y
	var climbing = absf(b.y - a.y) > 0.05
	if target <= .0001:
		return {"id":id,"passed":false,"status":"empty route"}
	var blockers=[]
	var step_blockers=[]
	var max_advance=0.
	var assists=0
	var travel=0.
	var lateral=0.
	var status="short"
	var ticks=0
	player.walk_start()
	var capsule=player.walker.get_child(0).shape
	var spec=player.config.player
	expect(capsule is CapsuleShape3D and is_equal_approx(capsule.radius,spec.radius) and is_equal_approx(capsule.height,spec.height), "Incorrect player dimensions")
	expect(player.walker.collision_mask & 1, "Incorrect player mask")
	player.walker.position=a
	player.cam.position=a+player.eye_offset
	player.cam.look_at(player.cam.position+direction)
	await physics_frame
	# Settle at rest. Detect initial penetrations resolved by Godot.
	var scale = 1.5 if climbing or spec.has("min_walk_y") else 1.0
	var limit = int(ceil(target*60./1.55*scale))+12
	for i in range(-20,limit):
		var move=Vector3.ZERO if i<0 else Vector3.FORWARD
		var prior = player.walker.position
		player.walk_step(1./60.,move)
		ticks+=1
		await physics_frame
		if not player.walker:
			status="no_floor"
			break
		var body=player.walker
		var advance = body.position - prior
		max_advance = maxf(max_advance, Vector2(advance.x, advance.z).length())
		if player.assisted_contact != null:
			assists += 1
		for c in body.get_slide_collision_count():
			var contact=body.get_slide_collision(c)
			for j in contact.get_collision_count():
				if contact.get_normal(j).y >= player.FLOOR_Y or player.accepted_riser(c, j, contact):
					continue
				var uid=str(contact.get_collider(j).get_parent().get_parent().name)
				if not blockers.has(uid):blockers.append(uid)
				if player.assisted_contact != null and not step_blockers.has(uid):
					step_blockers.append(uid)
		end_y = body.position.y
		var offset_xz = Vector3(body.position.x - a.x, 0.0, body.position.z - a.z)
		travel = offset_xz.dot(direction)
		lateral = maxf(lateral, absf(offset_xz.dot(direction.cross(Vector3.UP))))
		if lateral>.04 or (i<0 and absf(travel)>.04):
			status="deflected"
			break
		if i>=-1 and not player.grounded():
			status="no_floor"
			break
		if i>=0 and travel>=target-.0001:
			status = terminal_status(travel, target, end_y, b.y, blockers)
			break
	if player.walker:player.walk_stop()
	if status=="short" and blockers:status="blocked"
	return {"id":id,"from":xz(a),"to":xz(b),"requested":target,"metres":travel,
		"assists":assists,"step_blockers":step_blockers,"max_advance_m":max_advance,
		"max_lateral_m":lateral,"ticks":ticks,"passed":status=="reached",
		"status":status,"blockers":blockers,"end_y":end_y}

func walk_routes(config):
	player.set_physics_process(false)
	var p=config.player
	var a=player.vec(p.feet)
	var heading=player.vec(p.at)-a
	heading.y=0
	var b=a+heading.normalized()*p.get("walk_m",2.5)
	var routes=config.get("routes",[])
	var floor_y = a.y - .035
	b.y = p.get("spawn_end_y", floor_y)
	var rows=report.routes
	rows.append(await segment("spawn",a,b))
	if routes.is_empty():
		rows.append(await segment("return",b,floor_point(xz(a), floor_y)))
	for spec in routes:
		var start = floor_point(spec.get("from", xz(a)), spec.get("from_y", a.y))
		var end = floor_point(spec.to, spec.get("to_y", floor_y))
		rows.append(await segment(spec.id, start, end))
	for row in rows:
		expect(row.passed, "Route failed " + JSON.stringify(row))
	return true
