extends Node3D
var poses: Dictionary=JSON.parse_string(FileAccess.get_file_as_string("res://cameras.json"))
var stage:Node3D
var eye:Camera3D
var style=-1
var running=true
var t=0.
var filming=false
var free_walk=false
var walker:CharacterBody3D
func scene_file(idx):
	return "res://"+["LowPoly","Voxel"][idx]+".scn"

func select(idx):
	if stage and idx==style: return
	var old=eye.global_transform if eye else Transform3D.IDENTITY
	if stage:
		remove_child(stage)
		stage.queue_free()
	style=idx
	stage=load(scene_file(idx)).instantiate()
	add_child(stage)
	eye=stage.get_node("Entry")
	eye.global_transform=old
	eye.current=true
	eye.near=.02
	eye.far=36

func vec(a):
	return Vector3(a[0],a[1],a[2])

func frame(n:float):
	var a=poses.route[int(n)%600]
	var b=poses.route[(int(n)+1)%600]
	var u=n-floor(n)
	eye.position=vec(a).lerp(vec(b),u)
	eye.look_at(vec(a.slice(3,6)).lerp(vec(b.slice(3,6)),u))
	eye.fov=lerp(a[6],b[6],u)

func reference(folder):
	var sub=SubViewport.new()
	sub.world_3d=get_world_3d()
	sub.size=Vector2i(576,1024)
	sub.msaa_3d=Viewport.MSAA_4X
	sub.render_target_update_mode=SubViewport.UPDATE_ALWAYS
	add_child(sub)
	var cam=Camera3D.new()
	sub.add_child(cam)
	cam.current=true
	for j in 2:
		select(j)
		for key in poses.check:
			var m=poses.check[key]
			cam.transform=Transform3D(Basis(vec(m.basis[0]),vec(m.basis[1]),vec(m.basis[2])),vec(m.eye))
			cam.fov=m.fov
			for k in 3: await RenderingServer.frame_post_draw
			var err=sub.get_texture().get_image().save_png(folder+"/"+key+"_"+str(j)+".png")
			assert(err==OK)
	get_tree().quit()

func _ready():
	select(0)
	frame(0)
	walker=CharacterBody3D.new()
	walker.motion_mode=CharacterBody3D.MOTION_MODE_FLOATING
	add_child(walker)
	var c=CollisionShape3D.new()
	c.shape=CapsuleShape3D.new()
	c.shape.radius=.16
	c.shape.height=1.43
	walker.add_child(c)
	walker.position=Vector3(eye.position.x,.79,eye.position.z)
	var args=OS.get_cmdline_user_args()
	if args.size()==2 and args[1] in ["film","reference","test"]:
		filming=true
		capture.call_deferred(args[0],args[1])

func capture(folder,mode):
	DirAccess.make_dir_recursive_absolute(folder)
	if mode=="reference":
		await reference(folder)
		return
	var ids=range(1200) if mode=="film" else range(0,1200,50)
	for k in ids:
		select(int(k/600.))
		frame(k%600)
		if k%600 in [0]:
			for j in 4: await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var im=get_viewport().get_texture().get_image()
		assert(im.get_size()==Vector2i(1440,900))
		var err=im.save_jpg(folder+"/%04d.jpg"%k,.97)
		if err!=OK: get_tree().quit(1);return
		if k%100==0: print("Recorded ",k)
	get_tree().quit()

func _process(delta):
	if filming or free_walk or not running:return
	t=fmod(t+delta*30,600.)
	frame(t)

func _physics_process(delta):
	if filming or not free_walk:return
	var v=Vector3(float(Input.is_key_pressed(KEY_D))-float(Input.is_key_pressed(KEY_A)),0,float(Input.is_key_pressed(KEY_S))-float(Input.is_key_pressed(KEY_W)))
	walker.velocity=v.normalized().rotated(Vector3.UP,eye.rotation.y)*1.35
	walker.move_and_slide()
	walker.position.y=.79
	eye.position=walker.position+Vector3.UP*.73

func _unhandled_input(ev):
	if filming:return
	if ev is InputEventMouseMotion and free_walk and Input.mouse_mode==Input.MOUSE_MODE_CAPTURED:
		eye.rotation.y-=ev.relative.x*.002
		eye.rotation.x=clamp(eye.rotation.x-ev.relative.y*.002,-1.38,1.38)
	if ev is InputEventKey and ev.pressed and not ev.echo:
		match ev.keycode:
			KEY_1,KEY_2,KEY_TAB:
				var f=eye.fov
				select(1-style if ev.keycode==KEY_TAB else int(ev.keycode==KEY_2))
				eye.fov=f
			KEY_SPACE: running=not running
			KEY_ESCAPE: Input.mouse_mode=Input.MOUSE_MODE_VISIBLE
			KEY_F:
				free_walk=not free_walk
				Input.mouse_mode=Input.MOUSE_MODE_CAPTURED if free_walk else Input.MOUSE_MODE_VISIBLE
				if free_walk:
					frame(0)
					walker.position=Vector3(eye.position.x,.79,eye.position.z)
					eye.position=walker.position+Vector3.UP*.73
					eye.look_at(vec(poses.route[0].slice(3,6)))
					eye.fov=62.
				else:frame(t)
	if ev is InputEventMouseButton and free_walk and ev.pressed:Input.mouse_mode=Input.MOUSE_MODE_CAPTURED
