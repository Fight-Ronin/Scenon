extends Node

var host
var targets = {}
var claimed_lights = {}
var active = {}
var doors = {}
var closed_poses = {}
var lamps = {}
var dark = {}
var modal = ""
var pose = {}
var overlay = CanvasLayer.new()
var prompt = Label.new()
var card = Label.new()

func apply(player):
	host = player
	name = "InteractRuntime"
	player.add_child(self)
	overlay.name = "InteractOverlay"
	overlay.visible = not player.film
	player.add_child(overlay)
	for label in [prompt, card]:
		overlay.add_child(label)
		label.mouse_filter = Control.MOUSE_FILTER_IGNORE
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.add_theme_color_override("font_color", Color("fff6df"))
		label.add_theme_font_size_override("font_size", 18 if label == prompt else 21)
		var bg = StyleBoxFlat.new()
		bg.bg_color = Color(0.045, 0.065, 0.11, 0.84)
		bg.set_corner_radius_all(9)
		bg.set_content_margin_all(12 if label == prompt else 22)
		label.add_theme_stylebox_override("normal", bg)
		label.hide()
	card.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	for row in host.config.get("interactions", []):
		if row.kind == "lamp":
			for index in row.light_indices: claimed_lights[int(index)] = true
		var obj = host.stage.get_node_or_null(NodePath(row.uid))
		if obj and obj.get_parent() == host.stage:
			if row.kind == "door":
				var members = host.linked(row.uid)
				# A shared member cannot follow two independent hinges.
				if members.any(func(id): return id in host.config.get("locked", []) or not host.last.has(id) or closed_poses.has(id)):
					continue
				doors[row.uid] = {"angle":0.0, "goal":0.0, "members":members}
				for id in members:
					closed_poses[id] = {}
					sync_base_from_node(id)
			targets[row.uid] = {"row":row, "obj":obj}

func nearest_target():
	if modal != "": return modal
	var nearest = ""
	var distance = 4.0
	for uid in targets:
		var point = targets[uid].obj.global_position
		var d = host.cam.global_position.distance_to(point)
		if d < distance and host.cam.is_position_in_frustum(point):
			distance = d
			nearest = uid
	return nearest

func trigger_nearest():
	return trigger(nearest_target())

func is_active(uid):
	return active.has(uid)

func active_count():
	return active.size()

func get_prompt():
	return prompt.text if prompt.visible and not host.film else ""

func current_caption():
	return card.text

func has_modal_or_seat():
	return modal != ""

func dismiss_modal_or_seat():
	if modal == "": return false
	if not pose.is_empty():
		host.cam.transform = pose.camera
		if host.walker and pose.has("walker"):
			host.walker.transform = pose.walker
			host.walker.velocity = pose.velocity
		pose.clear()
	card.text = ""
	card.hide()
	active.erase(modal)
	modal = ""
	_refresh()
	return true

func _sit(row, obj):
	pose.camera = host.cam.transform
	var eye = host.vec(row.seat_pos) + Vector3.UP * 0.58
	var direction = host.vec(row.face_dir).normalized()
	# Carry the authored seat point along with edits to its group.
	var origin = host.vec(host.config.objects[row.uid].center)
	eye = obj.global_transform * (eye - origin)
	direction = obj.global_basis * direction
	var up = Vector3.UP if absf(direction.y) < 0.999 else Vector3.FORWARD
	host.cam.global_position = eye
	host.cam.look_at(eye + direction, up)
	if host.walker:
		pose.walker = host.walker.transform
		pose.velocity = host.walker.velocity
		host.walker.velocity = Vector3.ZERO
		host.walker.global_position = eye - host.eye_offset
		host.walker.rotation.y = host.cam.rotation.y

func _toggle_lamp(row, obj, off):
	if not off:
		var stored = lamps[row.uid]
		for light in stored.lights:
			dark[light].count -= 1
			if dark[light].count == 0:
				light.visible = dark[light].initial
				dark.erase(light)
		for mat in stored.materials:
			host.update_emission(mat, null, 1.0)
		lamps.erase(row.uid)
		return
	var stored = {"lights":[], "materials":{}}
	lamps[row.uid] = stored
	# JSON indices are floats and Array membership is type sensitive.
	var linked = PackedInt32Array(row.light_indices)
	var index = 0
	for light in host.get_children():
		if not light is OmniLight3D: continue
		var source = light.get_meta("source_uid", "")
		var nearby = (source == "" and linked.is_empty() and not claimed_lights.has(index)
			and light.global_position.distance_to(obj.global_position) <= 1.5)
		if source == row.uid or (source == "" and index in linked) or nearby:
			stored.lights.append(light)
			if not dark.has(light):
				dark[light] = {"count":0, "initial":light.visible}
			dark[light].count += 1
			light.visible = false
		index += 1
	for mesh in obj.find_children("*", "MeshInstance3D", true, false):
		for i in mesh.mesh.get_surface_count():
			var mat = mesh.get_active_material(i)
			if not mat is ShaderMaterial or not mat.shader or stored.materials.has(mat): continue
			stored.materials[mat] = true
			host.update_emission(mat, null, 0.05)

func trigger(uid):
	if not targets.has(uid): return false
	if modal == uid: return dismiss_modal_or_seat()
	if modal != "": dismiss_modal_or_seat()
	var obj = targets[uid].obj
	var row = targets[uid].row
	var on = not active.has(uid)
	match row.kind:
		"lamp":
			_toggle_lamp(row, obj, on)
		"door":
			doors[uid].goal = deg_to_rad(row.open_deg) if on else 0.0
		"seat":
			modal = uid
			_sit(row, obj)
		"inspect":
			modal = uid
			card.text = row.caption
	if on: active[uid] = true
	else: active.erase(uid)
	_refresh()
	return true

func sync_base_from_node(uid):
	if not closed_poses.has(uid): return
	var obj = host.stage.get_node(NodePath(uid))
	closed_poses[uid] = {"obj":obj, "pos":obj.position, "yaw":obj.rotation.y}

func base_state(uid):
	var base = closed_poses[uid]
	return [base.pos.x, base.pos.y, base.pos.z, base.yaw, base.obj.get_meta("tint", 0)]

func apply_swing(uid):
	var door = doors[uid]
	var root = closed_poses[uid]
	var pivot = root.pos + host.vec(targets[uid].row.hinge_offset).rotated(Vector3.UP, root.yaw)
	for id in door.members:
		var base = closed_poses[id]
		base.obj.rotation.y = base.yaw + door.angle
		base.obj.position = base.pos if door.angle == 0.0 else pivot + (base.pos - pivot).rotated(Vector3.UP, door.angle)
		host.sync_auto_light(base.obj)

func close_door_instant(uid):
	if not doors.has(uid): return
	doors[uid].goal = 0.0
	doors[uid].angle = 0.0
	active.erase(uid)
	apply_swing(uid)

func close_all_doors_instant():
	for uid in doors:
		if doors[uid].angle != 0.0 or doors[uid].goal != 0.0:
			close_door_instant(uid)

func _swing(delta, instant):
	for uid in doors:
		var door = doors[uid]
		if door.angle == door.goal: continue
		door.angle = door.goal if instant else move_toward(door.angle, door.goal, 2.2 * delta)
		apply_swing(uid)

func settle():
	_swing(0.0, true)
	_refresh()

func reset_all():
	dismiss_modal_or_seat()
	for uid in active.keys(): trigger(uid)
	settle()

func _refresh():
	overlay.visible = not host.film
	prompt.hide()
	card.hide()
	if host.film: return
	var uid = nearest_target()
	if uid == "": return
	var row = targets[uid].row
	var size = host.get_viewport().get_visible_rect().size
	if row.kind == "inspect" and is_active(uid):
		card.size = Vector2(minf(520.0, size.x * 0.8), 0)
		card.position = (size - card.size) * 0.5
		card.show()
	var verbs = {"lamp":["Switch off", "Switch on"], "door":["Open", "Close"],
		"seat":["Sit", "Stand up"], "inspect":["Inspect", "Dismiss"]}
	var verb = verbs[row.kind][int(is_active(uid))]
	prompt.text = "[E]  " + verb + ("" if modal != "" else "  ·  " + row.label)
	prompt.reset_size()
	var point = targets[uid].obj.global_position
	var screen = host.cam.unproject_position(point) if modal == "" else size * Vector2(0.5, 0.78)
	prompt.position = (screen - prompt.size * Vector2(0.5, 1.0)).clamp(Vector2.ZERO, (size - prompt.size).max(Vector2.ZERO))
	prompt.show()

func step(delta):
	_swing(delta, false)
	_refresh()

func _process(delta):
	if host.film:
		overlay.hide()
	else:
		step(delta)
