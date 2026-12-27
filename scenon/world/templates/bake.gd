extends SceneTree

func _initialize():
	bake.call_deferred()

func add(root_node:Node, node:Node, title:String):
	root_node.add_child(node)
	node.name=title
	node.owner=root_node

func lamp(scene, title, pos, tint, power, radius, shadow, soft):
	var l=OmniLight3D.new()
	l.position=pos
	l.light_color=Color(tint)
	l.light_energy=power
	l.omni_range=radius
	l.shadow_enabled=shadow
	l.light_size=soft
	l.shadow_bias=.044
	l.shadow_normal_bias=1.0
	l.omni_attenuation=1.35
	add(scene,l,title)

func stamp(file):
	var image=Image.load_from_file("res://"+file+".png")
	assert(image and not image.is_empty())
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)

func load_model(path):
	var doc=GLTFDocument.new()
	var st=GLTFState.new()
	var error=doc.append_from_file(path,st)
	assert(error==OK)
	return doc.generate_scene(st)

func bake():
	var base=OS.get_cmdline_user_args()[0]
	var rig=JSON.parse_string(FileAccess.get_file_as_string("res://rig.json"))
	var art=rig.get("ornament",{})
	var ambient=rig.get("ambient",art)
	var excluded=art.get("exclude",[])
	var local=rig.get("local_ornaments",{})
	var masks={}
	if rig.has("local_ornaments"):
		masks=JSON.parse_string(FileAccess.get_file_as_string("res://local_masks.json"))
	var ids=JSON.parse_string(FileAccess.get_file_as_string("res://items.json"))
	var textures={}
	for style in ["LowPoly","Voxel"]:
		var folder=base+"/"+style+"/"
		var model=load_model(folder+"Room.glb")
		var scene=Node3D.new()
		scene.name=style
		root.add_child(scene)
		var count=0
		var rows=JSON.parse_string(FileAccess.get_file_as_string(folder+"manifest.json"))
		var originals={}
		for uid in rows:
			if rows[uid].get("original_collision",false):
				assert(uid in ids)
				originals[uid]=null
		if not originals.is_empty():
			var source=load_model(folder+"Room.collision.glb")
			for node in source.find_children("*","MeshInstance3D",true,false):
				var key=str(node.name)
				assert(originals.has(key) and originals[key]==null)
				originals[key]=node.mesh
			source.free()
		for m in model.find_children("*","MeshInstance3D",true,false):
			var mat=StandardMaterial3D.new()
			mat.vertex_color_use_as_albedo=true
			var opts=rows[m.name]
			mat.roughness=opts.get("roughness",.85)
			var uid=str(m.name)
			var pattern=local.get(uid, null if uid in excluded else art)
			if pattern and uid not in ids and not opts.has("emission") and not opts.get("unlit",false):
				var size=m.mesh.get_aabb().size
				var span=[size.x,size.y,size.z]
				span.sort()
				if span[1]>=2 and (local.has(uid) or mat.roughness>=.8) and opts.get("collision",true):
					var suffix=masks[uid] if local.has(uid) else ""
					if not textures.has(suffix):
						textures[suffix]=[stamp("paint"+suffix),stamp("inlay"+suffix)]
					mat.uv1_triplanar=true
					mat.uv1_scale=Vector3.ONE*.36
					mat.albedo_texture=textures[suffix][0]
					mat.emission_enabled=true
					mat.emission=Color(pattern.tint)
					mat.emission_texture=textures[suffix][1]
					mat.emission_energy_multiplier=.045*pattern.strength
			if opts.has("emission"):
				mat.emission_enabled=true
				mat.emission=Color(opts.emission)
				mat.emission_energy_multiplier=3.6
			if opts.get("unlit",false):
				mat.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
			var item=MeshInstance3D.new()
			item.mesh=m.mesh
			item.material_override=mat
			item.transform=m.transform
			if not opts.get("shadow",true):
				item.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add(scene,item,m.name)
			if opts.get("collision",true):
				var body=StaticBody3D.new()
				item.add_child(body)
				body.name="Static"
				body.owner=scene
				var col=CollisionShape3D.new()
				var collision_mesh=originals.get(uid,item.mesh)
				assert(collision_mesh.get_aabb()==item.mesh.get_aabb())
				col.shape=collision_mesh.create_trimesh_shape()
				body.add_child(col)
				col.name="Shape"
				col.owner=scene
			count+=1
		assert(count==rows.size())
		model.free()
		var world=WorldEnvironment.new()
		var env=Environment.new()
		env.background_mode=Environment.BG_COLOR
		env.background_color=Color("abcee9")
		env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
		env.ambient_light_color=Color("e1e3fa")
		if ambient:
			env.ambient_light_color=env.ambient_light_color.lerp(Color(ambient.fill),.55*ambient.strength)
		env.ambient_light_energy=.28
		env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
		env.tonemap_exposure=1.0
		env.tonemap_white=4.7
		env.ssao_enabled=true
		env.ssao_radius=.30
		env.ssao_intensity=3.5
		env.ssao_power=1.55
		env.ssao_light_affect=.50
		env.glow_enabled=true
		env.glow_intensity=.24
		env.glow_bloom=.01
		env.glow_hdr_threshold=1.35
		world.environment=env
		add(scene,world,"LightAndAir")
		for spec in rig.lights:
			var p=spec[1]
			lamp(scene,spec[0],Vector3(p[0],p[1],p[2]),spec[2],spec[3],spec[4],spec[5],spec[6])
		var cam=Camera3D.new()
		add(scene,cam,"Entry")
		var initial=JSON.parse_string(FileAccess.get_file_as_string("res://cameras.json")).route[0]
		cam.position=Vector3(initial[0],initial[1],initial[2])
		cam.look_at(Vector3(initial[3],initial[4],initial[5]))
		cam.fov=initial[6]
		var packed=PackedScene.new()
		assert(packed.pack(scene)==OK)
		assert(ResourceSaver.save(packed,"res://"+style+".scn",ResourceSaver.FLAG_COMPRESS)==OK)
		print("Baked ",style," ",count," editable meshes")
		scene.free()
	quit()
