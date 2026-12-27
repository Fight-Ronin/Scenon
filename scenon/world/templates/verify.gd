# General static room QA only. No generation or edits to saved resources.
extends SceneTree

func _initialize():
	verify.call_deferred()

func verify():
	var game = load("res://Walk.tscn").instantiate()
	root.add_child(game)
	game.running=false
	var ids=JSON.parse_string(FileAccess.get_file_as_string("res://items.json"))
	var report=[]
	var errors=0
	for style in 2:
		game.select(style)
		await physics_frame
		await physics_frame
		var stage=game.stage
		var snapshot={}
		for node in stage.find_children("*","MeshInstance3D",true,false):
			snapshot[node.name]=node.transform
		var edits=0
		var colliders=0
		for id in ids:
			var node=stage.get_node(id)
			var body=node.get_node_or_null("Static/Shape")
			var move=Vector3(.17,.09,-.13)
			var start=node.global_position
			node.position+=move
			assert(node.global_position.is_equal_approx(start+move))
			if body:
				assert(body.shape!=null and body.global_position.is_equal_approx(start+move))
				colliders+=1
			for other in snapshot:
				if other!=node.name:
					assert(stage.get_node(NodePath(other)).transform==snapshot[other])
			node.transform=snapshot[node.name]
			assert(node.global_position.is_equal_approx(start))
			if body: assert(body.global_position.is_equal_approx(start))
			edits+=1
		await physics_frame
		var space=game.get_world_3d().direct_space_state
		var query=PhysicsShapeQueryParameters3D.new()
		query.shape=game.walker.get_child(0).shape
		query.exclude=[game.walker.get_rid()]
		var hits=[]
		var missing=[]
		var head=[]
		var sphere=SphereShape3D.new()
		sphere.radius=.055
		for i in 600:
			game.frame(i)
			var pos=game.eye.position
			query.transform=Transform3D(Basis.IDENTITY,Vector3(pos.x,.79,pos.z))
			query.shape=game.walker.get_child(0).shape
			var crossing=space.intersect_shape(query,1)
			if not crossing.is_empty(): hits.append([i,str(crossing[0].collider.get_parent().name)])
			query.transform=Transform3D(Basis.IDENTITY,pos)
			query.shape=sphere
			crossing=space.intersect_shape(query,1)
			if not crossing.is_empty(): head.append([i,str(crossing[0].collider.get_parent().name)])
			var ray=PhysicsRayQueryParameters3D.create(Vector3(pos.x,.05,pos.z),Vector3(pos.x,-.10,pos.z))
			ray.exclude=query.exclude
			if space.intersect_ray(ray).is_empty(): missing.append(i)
		errors+=hits.size()+missing.size()+head.size()
		report.append({"style":stage.name,"nodes":snapshot.size(),"edits":edits,"attached":colliders,"samples":600,"obstructions":hits,"eye":head,"missing":missing})
		print(stage.name," edits ",edits," attached ",colliders," path ",hits.size()," head ",head.size()," unsupported ",missing.size())
	for key in [KEY_1,KEY_TAB,KEY_2,KEY_F,KEY_F]:
		var pose=game.eye.transform
		var ev=InputEventKey.new()
		ev.keycode=key
		ev.pressed=true
		game._unhandled_input(ev)
		if key!=KEY_F: assert(game.eye.transform.is_equal_approx(pose))
		await physics_frame
	assert(not game.free_walk and game.style==1)
	var path=OS.get_cmdline_user_args()[0]
	var out=FileAccess.open(path,FileAccess.WRITE)
	out.store_string(JSON.stringify(report,"  "))
	out.close()
	print("Verification complete, errors ",errors)
	quit(int(errors>0))
