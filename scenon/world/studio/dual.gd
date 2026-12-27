extends Control
## Two independent native worlds, one camera pose. All previews are in-memory.

signal picked(id: String)
signal navigated()
signal split_changed(value: float)

const HANDLE := 17.0
const INK := Color("20201f")
const IVORY := Color("fff7e5")
var _views: Array[SubViewport] = []
var _scenes: Array[Node3D] = []
var _eyes: Array[Camera3D] = []
var _route: Array = []
var _source := ""
var _style := ""
var _selected := {}
var _highlight := ShaderMaterial.new()
var _split := 0.5
var _pressed := Vector2.ZERO
var _sliding := false
var _looking := false
var _click := false
var _locks: Array = []
var _mix := Vector3.ONE
var _pairs := {}
var _lights := {}
var _fill: Color


func _ready() -> void:
	clip_contents = true
	mouse_filter = MOUSE_FILTER_STOP
	for i in 2:
		var view := SubViewport.new()
		view.own_world_3d = true
		view.transparent_bg = false
		view.msaa_3d = Viewport.MSAA_2X
		view.render_target_update_mode = SubViewport.UPDATE_DISABLED
		add_child(view)
		_views.append(view)
	resized.connect(_resize)
	_resize()


func _resize() -> void:
	for view in _views:
		view.size = Vector2i(size.round()).max(Vector2i(2, 2))
	_refresh()
	queue_redraw()


func _refresh() -> void:
	for view in _views:
		view.render_target_update_mode = SubViewport.UPDATE_ONCE


func _read_scene(folder: String, style: String) -> Node:
	var path := folder.path_join(style + ".scn")
	if not FileAccess.file_exists(path):
		return null
	var packed := ResourceLoader.load(path, "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
	return packed.instantiate() if packed else null


func open_pair(base_dir: String, edited_dir: String, style: String) -> bool:
	# Read both before replacing either. A rebuild can overwrite the same path.
	if style not in ["LowPoly", "Voxel"] or _views.is_empty():
		return false
	var route_file := base_dir.path_join("cameras.json")
	if not FileAccess.file_exists(route_file):
		return false
	var poses = JSON.parse_string(FileAccess.get_file_as_string(route_file))
	if not poses is Dictionary or not poses.get("route") is Array or poses.route.is_empty():
		return false
	var incoming: Array[Node3D] = []
	for folder in [base_dir, edited_dir]:
		var scene := _read_scene(folder, style)
		if not scene is Node3D or not scene.get_node_or_null("Entry") is Camera3D:
			if scene:
				scene.free()
			for other in incoming:
				other.free()
			return false
		incoming.append(scene)

	var keep := base_dir == _source and not _eyes.is_empty()
	var pose := _eyes[0].transform if keep else Transform3D.IDENTITY
	var fov := _eyes[0].fov if keep else 0.0
	_source = base_dir
	_style = style
	_route = poses.route
	_eyes.clear()
	_pairs.clear()
	_lights.clear()
	_locks = []
	_mix = Vector3.ONE
	for previous in _scenes:
		previous.free()
	_scenes = incoming
	for i in 2:
		_views[i].add_child(_scenes[i])
		var camera: Camera3D = _scenes[i].get_node("Entry")
		camera.current = true
		camera.near = 0.02
		camera.far = 36.0
		_eyes.append(camera)
		if keep:
			camera.transform = pose
			camera.fov = fov
	if not keep:
		_selected.clear()
	_index_pair()
	if keep:
		_refresh()
	else:
		set_frame(0.0)
	queue_redraw()
	return true


func set_split(value: float) -> void:
	_split = clampf(value, 0.0, 1.0)
	queue_redraw()


func set_frame(value: float) -> void:
	if _route.is_empty():
		return
	var t := clampf(value, 0.0, _route.size() - 1)
	var a: Array = _route[int(t)]
	var b: Array = _route[mini(int(t) + 1, _route.size() - 1)]
	var frac := t - floorf(t)
	var eye := Vector3(a[0], a[1], a[2]).lerp(Vector3(b[0], b[1], b[2]), frac)
	var aim := Vector3(a[3], a[4], a[5]).lerp(Vector3(b[3], b[4], b[5]), frac)
	for camera in _eyes:
		camera.position = eye
		camera.look_at(aim)
		camera.fov = lerpf(a[6], b[6], frac)
	_refresh()


func _draw() -> void:
	if _eyes.is_empty() or size.x < 2 or size.y < 2:
		return
	# Both textures stay full resolution. Only their displayed regions change.
	var x := roundf(_split * size.x)
	for i in 2:
		var region := Rect2(0, 0, x, size.y) if i == 0 else Rect2(x, 0, size.x - x, size.y)
		if region.has_area():
			draw_texture_rect_region(_views[i].get_texture(), region, region)
	var center := Vector2(x, roundf(size.y * 0.5))
	draw_line(Vector2(x, 0), Vector2(x, size.y), Color(0, 0, 0, 0.3), 4)
	draw_line(Vector2(x, 0), Vector2(x, size.y), IVORY, 2)
	draw_circle(center + Vector2.DOWN, HANDLE + 2, Color(0, 0, 0, 0.27), true, -1, true)
	draw_circle(center, HANDLE, IVORY, true, -1, true)
	draw_circle(center, HANDLE - 1.5, INK, true, -1, true)
	for side in [-1, 1]:
		var p := center + Vector2(side * 4, 0)
		draw_polyline([p + Vector2(0, -4), p + Vector2(side * 4, 0), p + Vector2(0, 4)], IVORY, 1.8, true)


func _on_handle(point: Vector2) -> bool:
	var dx := absf(point.x - _split * size.x)
	return dx < 8 or Vector2(dx, point.y - size.y * 0.5).length() <= HANDLE + 2


func _gui_input(event: InputEvent) -> void:
	if _eyes.is_empty():
		return
	if event is InputEventMouseMotion:
		if _sliding:
			set_split(event.position.x / maxf(size.x, 1.0))
			split_changed.emit(_split)
		elif _looking and (not _click or event.position.distance_to(_pressed) > 4):
			_click = false
			var rot := _eyes[0].rotation
			rot.y -= event.relative.x * 0.004
			rot.x = clampf(rot.x - event.relative.y * 0.004, -1.48, 1.48)
			for camera in _eyes:
				camera.rotation = rot
			_refresh()
			navigated.emit()
		mouse_default_cursor_shape = CURSOR_HSIZE if _sliding or _on_handle(event.position) else CURSOR_DRAG
	elif event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_LEFT:
			if event.pressed:
				_pressed = event.position
				_sliding = _on_handle(_pressed)
				_looking = not _sliding
				_click = _looking
			else:
				var click := _click and _pressed.distance_to(event.position) <= 4
				_sliding = false
				_looking = false
				_click = false
				if click:
					var id := _pick(event.position)
					if not id.is_empty():
						picked.emit(id)
		elif event.pressed and event.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
			var step := -0.18 if event.button_index == MOUSE_BUTTON_WHEEL_UP else 0.18
			for camera in _eyes:
				camera.translate_object_local(Vector3.BACK * step * event.factor)
			_refresh()
			navigated.emit()
			accept_event()


func _pick(point: Vector2) -> String:
	# Narrow phase uses the mesh's cached BVH, including collision-free surfaces.
	var side := int(point.x >= size.x * _split)
	var camera := _eyes[side]
	var origin := camera.project_ray_origin(point)
	var direction := camera.project_ray_normal(point)
	var depth := -direction.dot(camera.global_basis.z)
	var start := origin + direction * camera.near / depth
	var end := origin + direction * camera.far / depth
	return _ray_id(side, start, end)


func _ray_id(side: int, start: Vector3, end: Vector3) -> String:
	var id := ""
	for node in _scenes[side].get_children():
		if not node is MeshInstance3D or not node.is_visible_in_tree() or not node.mesh:
			continue
		var inv: Transform3D = node.global_transform.affine_inverse()
		var a := inv * start
		var b := inv * end
		if node.get_aabb().intersects_segment(a, b) == null:
			continue
		var triangles: TriangleMesh = node.mesh.generate_triangle_mesh()
		var hit := triangles.intersect_segment(a, b) if triangles else {}
		if not hit.is_empty():
			end = node.global_transform * hit.position
			id = str(node.name)
	return id


func _fit_fov(view: Transform3D, bounds: AABB) -> float:
	# Fit all eight corners with a margin, rejecting near/far clipping.
	var inv := view.inverse()
	var scale := 0.0
	for k in 8:
		var p := inv * bounds.get_endpoint(k)
		if -p.z < _eyes[0].near or -p.z > _eyes[0].far:
			return INF
		scale = maxf(scale, maxf(absf(p.x) * size.y / maxf(size.x, 1), absf(p.y)) / -p.z)
	return maxf(12.0, rad_to_deg(2.0 * atan(scale * 1.3)))


func focus_selection() -> bool:
	# Only stand on the authored route. Frame both versions, testing occlusion
	# against the larger visible pane's meshes, including non-collidable props.
	if _selected.is_empty() or _route.is_empty():
		return false
	var boxes := {}
	for id in _selected:
		if _pairs.has(id):
			var a: MeshInstance3D = _pairs[id].base
			var b: MeshInstance3D = _pairs[id].node
			boxes[id] = (a.global_transform * a.get_aabb()).merge(b.global_transform * b.get_aabb())
	if boxes.is_empty():
		return false
	var ids := boxes.keys()
	var bounds: AABB = boxes[ids[0]]
	for box in boxes.values():
		bounds = bounds.merge(box)
	var aim := bounds.get_center()
	var best := 0.0
	var pose: Transform3D
	var fov: float
	var side := int(_split <= 0.5)
	# Bound the work per click to 24 poses and 12 visibility probes per pose.
	for i in range(0, _route.size(), ceili(_route.size() / 24.0)):
		var row: Array = _route[i]
		var eye := Vector3(row[0], row[1], row[2])
		if Vector2(eye.x - aim.x, eye.z - aim.z).length() < 0.1:
			continue
		var view := Transform3D(Basis.looking_at(aim - eye), eye)
		var angle := _fit_fov(view, bounds)
		if angle > 85.0:
			continue
		var hits := 0
		for j in range(0, boxes.size(), ceili(boxes.size() / 4.0)):
			var box: AABB = boxes[ids[j]]
			var offset := box.size * (view.basis.x + Vector3.UP) * 0.3
			for step: Vector3 in [-offset, Vector3.ZERO, offset]:
				var ray := (box.get_center() + step - eye).normalized() * _eyes[0].far
				if _ray_id(side, eye, eye + ray) == ids[j]:
					hits += 1
		var score := hits / (1.0 + absf(angle - 45.0) * 0.005)
		if score > best:
			best = score
			pose = view
			fov = angle
	if best == 0:
		return false
	for camera in _eyes:
		camera.global_transform = pose
		camera.fov = fov
	_refresh()
	navigated.emit()
	return true


func _index_pair() -> void:
	# Baked worlds have one top-level node per ID. Save exact resources, never
	# mutate them while previewing. The colliders are local to the mesh.
	for node in _scenes[1].get_children():
		var base := _scenes[0].get_node_or_null(NodePath(node.name))
		if node is MeshInstance3D and base is MeshInstance3D:
			if _selected.has(str(node.name)):
				base.material_overlay = _highlight
				node.material_overlay = _highlight
			var col := node.get_node_or_null("Static/Shape") as CollisionShape3D
			var src := base.get_node_or_null("Static/Shape") as CollisionShape3D
			_pairs[str(node.name)] = {
				"node": node, "base": base, "edited": node.mesh, "material": node.material_override,
				"collider": col, "shape": col.shape if col else null, "source_shape": src.shape if src else null,
			}
		elif node is Light3D and base is Light3D:
			_lights[node] = {"base": base, "color": node.light_color, "energy": node.light_energy}
		elif node is WorldEnvironment:
			_fill = node.environment.ambient_light_color


func set_selection(ids: Array) -> void:
	var selected := {}
	for id in ids:
		if _pairs.has(id):
			selected[id] = true
	if _selected == selected:
		return
	# The overlay draws only on visible fragments of the selected meshes.
	# Compare adjacent depths against the projected plane, so a sloping floor
	# gets the same thin edge as a vertical wall. Never change a baked material.
	if not ids.is_empty() and not _highlight.shader:
		_highlight.shader = Shader.new()
		_highlight.shader.code = """
shader_type spatial;
render_mode unshaded, depth_draw_never, fog_disabled;
uniform sampler2D depth_map : hint_depth_texture, repeat_disable, filter_nearest;
void fragment() {
	vec2 px = 2.0 / VIEWPORT_SIZE;
	float z = FRAGCOORD.z;
	vec2 slope = clamp(2.0 * vec2(dFdx(z), dFdy(z)), -0.015 * z, 0.015 * z);
	vec2 dx = vec2(px.x, 0.0), dy = vec2(0.0, px.y);
	vec2 a = vec2(texture(depth_map, SCREEN_UV + dx).r, texture(depth_map, SCREEN_UV + dy).r);
	vec2 b = vec2(texture(depth_map, SCREEN_UV - dx).r, texture(depth_map, SCREEN_UV - dy).r);
	vec2 delta = max(abs(a - z - slope), abs(b - z + slope));
	float edge = smoothstep(0.025, 0.065, max(delta.x, delta.y) / max(z, 0.00001));
	ALBEDO = vec3(0.25, 1.0, 0.62);
	ALPHA = mix(0.036, 0.98, edge);
}
"""
	for id in _pairs:
		if _selected.has(id) != selected.has(id):
			var overlay := _highlight if selected.has(id) else null
			_pairs[id].base.material_overlay = overlay
			_pairs[id].node.material_overlay = overlay
	_selected = selected
	_refresh()


func preview_local(folder: String, style: String, ids: Array) -> bool:
	# Validate the whole selection before changing any live previews.
	if _scenes.is_empty() or style != _style or ids.is_empty():
		return false
	if folder == _source:
		return _preview_from(_scenes[0], ids)
	var donor := _read_scene(folder, style)
	if not donor:
		return false
	var ok := _preview_from(donor, ids)
	donor.free()
	return ok


func _preview_from(donor: Node, ids: Array) -> bool:
	var replacements := {}
	for id in ids:
		if not _pairs.has(id):
			return false
		var mesh := donor.get_node_or_null(NodePath(id)) as MeshInstance3D
		if not mesh or not mesh.mesh:
			return false
		replacements[_pairs[id].node] = mesh
	for target in replacements:
		target.mesh = replacements[target].mesh
		target.material_override = replacements[target].material_override
	_views[1].render_target_update_mode = SubViewport.UPDATE_ONCE
	return true


func set_locks(ids: Array) -> void:
	_locks = ids.duplicate()
	_preview_meshes()


func set_mix(g: float, m: float, l: float) -> void:
	_mix = Vector3(g, m, l).clamp(Vector3.ZERO, Vector3.ONE)
	for light in _lights:
		var row: Dictionary = _lights[light]
		light.light_color = row.base.light_color.lerp(row.color, _mix.z)
		light.light_energy = lerpf(row.base.light_energy, row.energy, _mix.z)
	if _scenes.is_empty():
		return
	var env := _scenes[1].get_node_or_null("LightAndAir") as WorldEnvironment
	var src := _scenes[0].get_node_or_null("LightAndAir") as WorldEnvironment
	if env and src:
		env.environment.ambient_light_color = src.environment.ambient_light_color.lerp(_fill, _mix.z)
	_preview_meshes()


func _preview_meshes() -> void:
	for id in _pairs:
		var row: Dictionary = _pairs[id]
		var node: MeshInstance3D = row.node
		var locked: bool = id in _locks
		var original := locked or _mix.x == 0
		var strength := 0.0 if locked else _mix.y
		node.mesh = row.base.mesh if original else row.edited
		if row.collider:
			row.collider.shape = row.source_shape if original else row.shape
		if original and strength == 0:
			node.material_override = row.base.material_override
		elif not original and strength == 1:
			node.material_override = row.material
		else:
			node.material_override = _tinted(row, original, strength)
	_views[1].render_target_update_mode = SubViewport.UPDATE_ONCE


func _tinted(row: Dictionary, original: bool, strength: float) -> Material:
	# Geometry and vertex colors travel together. Approximate a separate
	# material mix by the ratio of the two palettes until the exact bake arrives.
	var src := row.base.material_override as StandardMaterial3D
	var dst := row.material as StandardMaterial3D
	if not src or not dst:
		return src if strength == 0 else dst
	if not row.has("from"):
		row.from = _mean_color(row.base.mesh)
		row.to = _mean_color(row.edited)
	var key := "plain" if strength == 0 else "painted"
	if not row.has(key):
		row[key] = (src if strength == 0 else dst).duplicate()
	var mat: StandardMaterial3D = row[key]
	var target: Color = row.from.lerp(row.to, strength)
	var ratio: Color = target / (row.from if original else row.to)
	mat.albedo_color = src.albedo_color.lerp(dst.albedo_color, strength) * ratio
	mat.roughness = lerpf(src.roughness, dst.roughness, strength)
	mat.emission = src.emission.lerp(dst.emission, strength)
	mat.emission_energy_multiplier = lerpf(src.emission_energy_multiplier if src.emission_enabled else 0.0, dst.emission_energy_multiplier, strength)
	return mat


func _mean_color(mesh: Mesh) -> Color:
	var colors = mesh.surface_get_arrays(0)[Mesh.ARRAY_COLOR]
	if colors == null or colors.is_empty():
		return Color.WHITE
	var sum := Color(0, 0, 0, 0)
	var count := 0
	for i in range(0, colors.size(), maxi(1, colors.size() >> 7)):
		sum += colors[i]
		count += 1
	return (sum / float(count)).linear_to_srgb().clamp(Color(0.04, 0.04, 0.04), Color.WHITE)
