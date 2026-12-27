# Independent FBX import probe. Pass one or more absolute paths to checks.json.
extends SceneTree

var failed = 0
var count = 0

func require(condition, details):
	if not condition:
		if failed < 5:
			push_error(details)
		failed += 1

func verify(path, rows):
	var doc = FBXDocument.new()
	var state = FBXState.new()
	var err = doc.append_from_file(path,state)
	if err != OK:
		require(false,path)
		return
	var scene = doc.generate_scene(state)
	var nodes = scene.find_children("*","ImporterMeshInstance3D",true,false)
	require(nodes.size() == rows.size(), path+" instance count")
	for n in nodes:
		var uid = str(n.name)
		if not uid in rows:
			require(false,"Unexpected "+uid)
			continue
		var row = rows[uid]
		var vertices = PackedVector3Array()
		var indices = 0
		var palette = {}
		for j in n.mesh.get_surface_count():
			var mat = n.mesh.get_surface_material(j)
			var label = mat.resource_name
			palette[label] = true
			var rgb = Color.from_string("#"+label.trim_prefix("Paint_"),Color.TRANSPARENT)
			var data = n.mesh.get_surface_arrays(j)
			indices += data[Mesh.ARRAY_INDEX].size()
			vertices.append_array(data[Mesh.ARRAY_VERTEX])
			var delta = 0.
			for c in data[Mesh.ARRAY_COLOR]:
				delta = maxf(delta,maxf(absf(rgb.r-c.r),maxf(absf(rgb.g-c.g),absf(rgb.b-c.b))))
			require(delta <= .005 and data[Mesh.ARRAY_COLOR].size() == data[Mesh.ARRAY_VERTEX].size(),uid+" vertex colors "+str(delta))
		require(palette.size()==row.palette.size() and palette.has_all(row.palette),uid+" slots")
		require(indices == 3*row.triangles,uid+" triangles "+str(indices/3)+" vs "+str(row.triangles))
		var world = n.transform * vertices
		var box = AABB(world[0],Vector3.ZERO)
		for v in world:
			box = box.expand(v)
		var low = Vector3(row.low[0],row.low[2],-row.high[1])
		var high = Vector3(row.high[0],row.high[2],-row.low[1])
		require(box.position.distance_to(low)<.001 and box.end.distance_to(high)<.001,uid+" world bounds")
		count += 1
	scene.free()

func _initialize():
	for path in OS.get_cmdline_user_args():
		var rows = JSON.parse_string(FileAccess.get_file_as_string(path)).objects
		var objects = {}
		var proxies = {}
		for row in rows:
			if row.proxy:
				proxies[row.uid] = row
			else:
				objects[row.uid] = row
		verify(path.get_base_dir()+"/Room.fbx",objects)
		if proxies:
			verify(path.get_base_dir()+"/Colliders.fbx",proxies)
	print("GODOT FBX checked ",count," meshes, failures ",failed)
	quit(1 if failed or not count else 0)
