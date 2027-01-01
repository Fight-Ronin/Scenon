extends SceneTree

# Both single-mesh World instances and multipart Creation groups retain their IDs.
const FAMILIES = ["matte","wood","fabric","metal","ceramic","foliage","glass","emissive","leather","unlit"]
var config
var profile
var surface_shader: Shader
var counts = {"groups":0,"pieces":0,"triangles":0,"surfaces":0}
var failed = false
var known = {}
var originals = {}

func _initialize():
	bake.call_deferred()

func error(msg):
	failed = true
	push_error(msg)

func arrange(node, pose, pieces):
	var placement = pose * node.transform
	if node is MeshInstance3D and node.mesh:
		pieces.append([node, placement])
	for sub in node.get_children():
		if sub is Node3D:
			arrange(sub, placement, pieces)

var mipmaps = {}
var authored = {}

func textured(mat, source, item, index, options):
	if not (source is StandardMaterial3D or source is ORMMaterial3D):
		error("Missing glTF material on " + str(item.name))
		return
	var family = FAMILIES.find(options.get("family","matte"))
	if family < 0:
		error("Unknown family on " + str(item.name))
	var slots = config.map_uv[str(item.name)]
	var fmt = item.mesh.surface_get_format(index)
	var packed = source is ORMMaterial3D
	var channels = {"ao":0, "roughness":1, "metallic":2}
	for key in ["albedo","normal","roughness","metallic","ao","emission"]:
		var orm = packed and key in channels
		var tex = source.orm_texture if orm else source.get(key+"_texture")
		if (tex != null) != slots.has(key):
			error("Lost or unexpected map " + str(item.name) + "/" + key)
			continue
		if not tex: continue
		var uv = int(slots[key])
		if uv not in [0,1] or not (fmt & (Mesh.ARRAY_FORMAT_TEX_UV if uv == 0 else Mesh.ARRAY_FORMAT_TEX_UV2)):
			error("Missing UV set for " + key)
			continue
		if not mipmaps.has(tex):
			var image = tex.get_image()
			if not image or image.is_empty() or image.generate_mipmaps() != OK:
				error("Invalid imported image " + key)
				continue
			# Reuse the embedded resource so mesh and override share one mip chain.
			if tex is ImageTexture:
				tex.set_image(image)
				mipmaps[tex] = tex
			else:
				mipmaps[tex] = ImageTexture.create_from_image(image)
		mat.set_shader_parameter(key+"_texture",mipmaps[tex])
		mat.set_shader_parameter(key+"_uv",uv)
		if key in channels:
			var channel = channels[key] if orm else source.get(key+"_texture_channel")
			mat.set_shader_parameter(key+"_channel",channel)
	var material = authored[str(item.name)]
	var glow = material.get("emissiveFactor",[0.,0.,0.])
	var strength = float(material.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
	mat.set_shader_parameter("emission_factor", Vector3(glow[0],glow[1],glow[2]) * strength)
	mat.set_shader_parameter("family",family)
	mat.set_shader_parameter("roughness",source.roughness)
	mat.set_shader_parameter("metallic",source.metallic)
	mat.set_shader_parameter("normal_scale",source.normal_scale)
	mat.set_shader_parameter("has_normal",slots.has("normal"))
	mat.set_shader_parameter("ao_strength",float(material.get("occlusionTexture",{}).get("strength",1.0)))
	mat.set_shader_parameter("cull",source.cull_mode)
	var mode = material.get("alphaMode","OPAQUE")
	if mode not in ["OPAQUE","MASK"]:
		error("Unsupported alphaMode on " + str(item.name))
		return
	mat.set_shader_parameter("alpha_mode",int(mode == "MASK"))
	mat.set_shader_parameter("cutoff",float(material.get("alphaCutoff",.5)) if mode == "MASK" else -1.0)
	mat.set_shader_parameter("shadow_tint",Color(config.get("shadow_tint",profile.shadow_tint)))
	mat.set_shader_parameter("tint",Color.WHITE)
	mat.set_shader_parameter("selected",0.0)

func paint(item, options):
	for i in item.mesh.get_surface_count():
		var mat = ShaderMaterial.new()
		mat.shader = surface_shader
		var source = item.mesh.surface_get_material(i)
		var base = source.albedo_color if source is BaseMaterial3D else Color.WHITE
		if not profile.textured and source is BaseMaterial3D:
			for slot in BaseMaterial3D.TEXTURE_MAX:
				if source.get_texture(slot):
					error("Unsupported textured input " + str(item.name))
					break
		var has_color = bool(item.mesh.surface_get_format(i) & Mesh.ARRAY_FORMAT_COLOR)
		if profile.textured:
			textured(mat,source,item,i,options)
		elif profile.world:
			mat.set_shader_parameter("roughness", float(options.get("roughness",.85)))
			mat.set_shader_parameter("unlit", options.get("unlit",false))
			mat.set_shader_parameter("emission_color", Color(options.get("emission","000000")))
		else:
			mat.set_shader_parameter("comic", profile.comic)
			var family = options.get("family","matte")
			if family not in FAMILIES:
				error("Unknown family " + str(family))
			mat.set_shader_parameter("family", FAMILIES.find(family))
			mat.set_shader_parameter("window_glow", float(config.get("window_glow",1.0)))
			mat.set_shader_parameter("pattern", int(options.get("pattern",0)))
			mat.set_shader_parameter("trust", float(options.get("trust",1.0)))
			mat.set_shader_parameter("extent", item.get_aabb().size)
			mat.set_shader_parameter("center", item.get_aabb().get_center())
		mat.set_shader_parameter("facet", base)
		mat.set_shader_parameter("has_color", has_color)
		# Layered edits must remain independent between mesh instances.
		mat.resource_local_to_scene = true
		item.set_surface_override_material(i,mat)
		counts.surfaces+=1
		var n = item.mesh.surface_get_array_index_len(i)
		counts.triangles+=int((n if n>0 else item.mesh.surface_get_array_len(i))/3)

func assemble(stage, root, parent_pose):
	var pieces = []
	arrange(root,parent_pose,pieces)
	if pieces.is_empty():
		error("Empty group " + str(root.name))
		return
	if stage.has_node(NodePath(str(root.name))):
		error("Repeated group " + str(root.name))
		return
	var group=Node3D.new()
	group.name=root.name
	stage.add_child(group)
	group.owner=stage
	var uid = str(root.name)
	if not config.objects.has(uid):
		error("Unexpected group " + uid)
		return
	var opts = config.objects[uid]
	if opts.get("original_collision",false) and (not originals.has(uid) or pieces.size()!=1):
		error("Missing or ambiguous original collision for " + uid)
		return
	group.set_meta("label", str(opts.get("label",root.name)))
	group.set_meta("origin",str(opts.get("origin","unspecified")))
	group.set_meta("source_ids",opts.get("source_ids",[]))
	group.set_meta("evidence",opts.get("evidence",[]))
	var bounds = null
	for pair in pieces:
		var box=pair[1]*pair[0].get_aabb()
		bounds=box if bounds==null else bounds.merge(box)
	group.position=bounds.get_center()
	group.set_meta("span",bounds.size)
	for pair in pieces:
		var part=pair[0]
		var item=MeshInstance3D.new()
		item.mesh=part.mesh
		item.name=part.name
		group.add_child(item,true)
		item.owner=stage
		item.transform=group.transform.affine_inverse()*pair[1]
		item.set_meta("part",str(part.name))
		known[str(part.name)]=true
		var material=opts.duplicate()
		material.merge(config.get("parts",{}).get(str(part.name),{}),true)
		paint(item,material)
		if not material.get("shadow",true) or material.get("family")=="unlit" or material.get("unlit",false):
			item.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		counts.pieces+=1
		if not opts.get("collider",opts.get("collision",true)):
			continue
		var body=StaticBody3D.new()
		item.add_child(body)
		body.owner=stage
		var shape=CollisionShape3D.new()
		body.add_child(shape)
		shape.owner=stage
		# Original meshes are in asset-local coordinates. Inherit the same
		# placement as the visible mesh, including its recentered pivot.
		var mesh=originals.get(uid,item.mesh)
		if not mesh.get_aabb().is_equal_approx(item.mesh.get_aabb()):
			error("Collision bounds mismatch for " + uid)
			continue
		shape.shape=mesh.create_trimesh_shape()
		if shape.shape:
			shape.shape.backface_collision=true
		else:
			error("Empty collision shape")
	counts.groups+=1

func model_from(path):
	var loader=GLTFDocument.new()
	var state=GLTFState.new()
	var flags = 0
	if profile.textured:
		# Resolve newer importer capabilities only on the textured path.
		var remap = "TEXTURE_MAP_MODE_DO_NOT_REMAP"
		var embed = "HANDLE_BINARY_IMAGE_MODE_EMBED_AS_UNCOMPRESSED"
		var raw_mesh = "IMPORT_FLAG_FORCE_DISABLE_MESH_COMPRESSION"
		if not ("texture_map_mode" in loader and "handle_binary_image_mode" in state
				and ClassDB.class_has_integer_constant("GLTFDocument",remap)
				and ClassDB.class_has_integer_constant("GLTFState",embed)
				and ClassDB.class_has_integer_constant("GLTFDocument",raw_mesh)):
			error(profile.label+" requires Godot 4.7 glTF texture and mesh import capabilities")
			return null
		loader.set("texture_map_mode",ClassDB.class_get_integer_constant("GLTFDocument",remap))
		state.set("handle_binary_image_mode",ClassDB.class_get_integer_constant("GLTFState",embed))
		flags = ClassDB.class_get_integer_constant("GLTFDocument",raw_mesh)
	if loader.append_from_file(path,state,flags)!=OK:
		return null
	if profile.textured:
		for node in state.json.nodes:
			if not node.has("mesh"): continue
			var prim = state.json.meshes[int(node.mesh)].primitives[0]
			authored[node.name] = state.json.materials[int(prim.material)]
	return loader.generate_scene(state)

func bake():
	config=JSON.parse_string(FileAccess.get_file_as_string("res://world.json"))
	profile=config.get("style_profile",ProjectSettings.get_setting("scenon/style_profile",{}))
	var args=OS.get_cmdline_user_args()
	if args.size()<1 or args.size()>2 or profile.get("key") != config.get("style",""):
		error("Expected a supported style, model GLB and optional collision GLB")
		quit(1)
		return
	surface_shader=load(profile.surface_shader)
	if not surface_shader:
		error("Missing surface shader for "+profile.label)
		quit(1)
		return
	if args.size()==2:
		var source=model_from(args[1])
		if not source:
			error("Invalid collision GLB")
			quit(1)
			return
		for node in source.find_children("*","MeshInstance3D",true,false):
			var uid=str(node.name)
			if not config.objects.get(uid,{}).get("original_collision",false) or originals.has(uid):
				error("Unexpected original collision for " + uid)
			originals[uid]=node.mesh
		source.free()
	var imported=model_from(args[0])
	if not imported:
		error("Invalid GLB")
		quit(1)
		return
	var model=imported
	var offset=Transform3D.IDENTITY
	var objects=config.get("objects",{})
	while model.get_child_count()==1 and not (model.get_child(0) is MeshInstance3D) and not objects.has(str(model.get_child(0).name)):
		offset*=model.transform
		model=model.get_child(0)
	var stage=Node3D.new()
	stage.name="Atelier"
	if model is MeshInstance3D:
		assemble(stage,model,offset)
	else:
		for obj in model.get_children():
			assemble(stage,obj,offset*model.transform)
	for uid in objects:
		if not stage.has_node(NodePath(uid)):
			error("Missing expected UID " + uid)
	for key in config.get("parts",{}):
		if not known.has(key):error("Missing input part "+key)
	if config.has("triangles") and int(config.triangles)!=counts.triangles:
		error("Triangle count mismatch: "+str(config.triangles)+" vs "+str(counts.triangles))
	var packed=PackedScene.new()
	if not failed and counts.groups>0 and packed.pack(stage)==OK and ResourceSaver.save(packed,"res://Atelier.scn",ResourceSaver.FLAG_COMPRESS)==OK:
		print("BAKE PASS ",JSON.stringify(counts))
	else:
		error("Bake failed")
	stage.free()
	imported.free()
	quit(1 if failed else 0)
