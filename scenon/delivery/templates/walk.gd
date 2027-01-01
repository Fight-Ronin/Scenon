extends Node3D

var config = JSON.parse_string(FileAccess.get_file_as_string("res://world.json"))
var profile = config.get("style_profile",ProjectSettings.get_setting("scenon/style_profile",{}))
var cam = Camera3D.new()
var dof_attrs
var ink = preload("res://ink.gd").new()
var sun = DirectionalLight3D.new()
var stage
var selected
var view_index=0
var overlay=CanvasLayer.new()
var heading=Label.new()
var info=Label.new()
var last={}
var redo=[]
var undo=[]
var fly=false
const STEP_H = 0.24
const MAX_WALK_SLOPE_DEG = 38.0
# Match the planner's float32 normal tolerance (under 0.001 degrees).
const FLOOR_Y = cos(deg_to_rad(MAX_WALK_SLOPE_DEG)) - 0.00001
var assisted_contact = null
var lip_support = null
var walker: CharacterBody3D
var eye_offset=Vector3.ZERO
var film=false
var atmosphere_fx
var interact_fx
var auto_lights = {}
var emission_bases = {}
var mood_scales = {}
var lamp_scales = {}
var palette=[Color.WHITE, Color("ffd18d"), Color("97e3d7"), Color("ff9397"), Color("a7bce9"), Color("dec5ff")]
var savefile
var editable_ids=[]
var movable={}


func vec(a):
	return Vector3(a[0],a[1],a[2])

func _ready():
	if profile.get("key") != config.get("style",""):
		push_error("Missing or incompatible style profile")
		get_tree().quit(1)
		return
	var defaults=profile.env_defaults
	var key=str(config.get("save_id",ProjectSettings.globalize_path("res://").hash()))
	savefile="user://arrangement-"+key.validate_filename()+"-"+config.style+".json"
	var env=Environment.new()
	env.background_mode=Environment.BG_COLOR
	env.background_color=Color(config.get("background","f6e5c7"))
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color(config.get("ambient_color",defaults.ambient_color))
	env.ambient_light_energy=config.get("ambient",defaults.ambient)
	env.ssao_enabled=true
	env.ssao_radius=defaults.ssao_radius
	env.ssao_intensity=defaults.ssao_intensity
	if profile.textured or config.get("filmic",false):
		env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
		env.tonemap_white=defaults.tonemap_white
		env.glow_enabled=true
		env.glow_bloom=defaults.glow_bloom
		env.glow_hdr_threshold=defaults.glow_hdr_threshold
		env.glow_intensity=defaults.bloom_intensity
	if profile.textured:
		var sky=ProceduralSkyMaterial.new()
		sky.sky_top_color=Color(config.get("sky_top",defaults.sky_top))
		sky.sky_horizon_color=Color(config.get("sky_horizon",defaults.sky_horizon))
		sky.ground_horizon_color=Color(config.get("ground_horizon",defaults.ground_horizon))
		sky.ground_bottom_color=Color(config.get("sky_ground",defaults.sky_ground))
		sky.sky_curve=defaults.sky_curve
		sky.ground_curve=defaults.ground_curve
		env.ambient_light_sky_contribution=0.0
		env.sky=Sky.new()
		env.sky.sky_material=sky
		env.background_mode=Environment.BG_SKY
		env.background_energy_multiplier=defaults.background_energy_multiplier
		env.tonemap_exposure=defaults.tonemap_exposure
		env.adjustment_enabled=true
		env.adjustment_brightness=1.0
		env.adjustment_contrast=defaults.adjustment_contrast
		env.adjustment_saturation=defaults.adjustment_saturation
		env.glow_intensity=config.get("bloom_intensity",defaults.bloom_intensity)
		if defaults.reflect_sky:
			env.reflected_light_source=Environment.REFLECTION_SOURCE_SKY
		if defaults.has("glow_hdr_scale"):
			env.glow_hdr_scale=defaults.glow_hdr_scale
			env.glow_hdr_luminance_cap=defaults.glow_hdr_luminance_cap
		ink.outline_color=Color(config.get("outline_color",defaults.outline_color))
	cam.environment=env
	if profile.env_defaults.get("tilt_shift_dof",false):
		dof_attrs=CameraAttributesPractical.new()
		dof_attrs.dof_blur_amount=.11
		dof_attrs.dof_blur_far_transition=2.8
		dof_attrs.dof_blur_near_transition=1.6
		cam.attributes=dof_attrs
	cam.near=.026
	cam.far=config.get("far",250.0)
	add_child(cam)
	cam.make_current()
	add_child(sun)
	sun.rotation_degrees=vec(config.get("sun",defaults.sun))
	sun.light_color=Color(config.get("sun_color",defaults.sun_color))
	sun.light_energy=config.get("sun_energy",defaults.sun_energy)
	sun.shadow_enabled=config.get("sun_shadow",true)
	sun.shadow_bias=defaults.shadow_bias
	sun.shadow_normal_bias=defaults.shadow_normal_bias
	sun.light_angular_distance=defaults.light_angular_distance
	var distance=config.get("shadow_distance",defaults.shadow_distance)
	if profile.textured:
		sun.shadow_blur=defaults.shadow_blur
		distance=clampf(distance,6.,60.)
	sun.directional_shadow_max_distance=distance
	for item in config.get("lights",[]):
		var light=OmniLight3D.new()
		add_child(light)
		light.position=vec(item.at)
		light.light_color=Color(item.get("color","ffeec2"))
		light.light_energy=item.get("energy",.45)
		light.omni_range=item.get("range",4.)
		light.shadow_enabled=item.get("shadow",false)
		light.light_size=item.get("size",item.get("soft",0.))
		light.omni_attenuation=item.get("attenuation",1.)
	stage=$Atelier
	for obj in stage.get_children():
		last[str(obj.name)] = state(obj)
	for uid in config.editable:
		if can_edit(uid):
			editable_ids.append(uid)
			for key_id in linked(uid):
				movable[key_id]=true
	ink.line=config.get("ink",defaults.ink)
	ink.shapes=config.get("simplify",.84)
	ink.config=config
	ink.attach(cam,profile)
	var args=OS.get_cmdline_user_args()
	if args.size()>=2 and args[1]=="proof":film=true
	if config.has("outdoor_horizon"):
		var horizon=load("res://horizon.gd")
		if horizon:horizon.new().apply(self)
	if config.has("atmosphere"):
		var atmo=load("res://atmosphere.gd")
		if atmo:
			atmosphere_fx=atmo.new()
			atmosphere_fx.apply(self)
	if config.has("interactions") and not config.interactions.is_empty():
		var inter=load("res://interact.gd")
		if inter:
			interact_fx=inter.new()
			interact_fx.apply(self)
	add_child(overlay)
	for label in [heading,info]:
		overlay.add_child(label)
		label.add_theme_font_size_override("font_size",16)
		label.add_theme_color_override("font_color",Color("fff8e8"))
		label.add_theme_color_override("font_outline_color",Color("182133"))
		label.add_theme_constant_override("outline_size",6)
		label.mouse_filter=Control.MOUSE_FILTER_IGNORE
	heading.position=Vector2(26,22)
	info.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	info.position=Vector2(26,get_viewport().get_visible_rect().size.y-76)
	show_view(0)
	if args.size()>=2 and args[1]=="proof":
		if profile.requires_forward_plus and (RenderingServer.get_current_rendering_method()!="forward_plus" or RenderingServer.get_rendering_device()==null):
			push_error(profile.label+" capture requires Forward+")
			get_tree().quit(1)
			return
		overlay.visible=false
		record.call_deferred(args[0])

func point(eye,at,up,fov):
	cam.position=eye
	cam.look_at(at,up)
	cam.fov=fov

func set_dof(enabled):
	if dof_attrs:
		dof_attrs.dof_blur_far_enabled=enabled
		dof_attrs.dof_blur_near_enabled=enabled

func show_view(i):
	view_index=posmod(i,config.views.size())
	var v=config.views[view_index]
	point(vec(v.eye),vec(v.at),vec(v.get("up",[0,1,0])),v.get("fov",55.))
	if dof_attrs:
		var focus=clampf(vec(v.eye).distance_to(vec(v.at)),1.5,16.)
		dof_attrs.dof_blur_far_distance=focus*1.38
		dof_attrs.dof_blur_near_distance=maxf(.35,focus*.62)
		set_dof(true)
	refresh()

func refresh(note=""):
	heading.text="SCENON     /     "+profile.hud_label+"       •       "+str(config.views[view_index].get("label","Scene "+str(view_index+1)))+"       %02d / %02d"%[view_index+1,config.views.size()]
	if selected:
		heading.text+="\n"+str(selected.name)+"    "+str(selected.get_meta("label"))+"    ·    "+str(selected.position.snapped(Vector3.ONE*.001))
	if note: heading.text+="\n"+note
	info.text="RMB + WASD / QE   Fly     ·     Tab   Camera     ·     H   Hide     ·     Click or [ ]   Select     ·     Esc   Deselect\n"
	info.text+="Arrows / PgUp / PgDn   Move     ·     R   Rotate     ·     T   Tint     ·     X   Reset     ·     Ctrl Z / Y   Undo / Redo     ·     Ctrl S / O   Save / Open"

	if config.has("player"):
		info.text="G   Walk     ·     "+info.text
	if walker:
		heading.text="SCENON     /     "+profile.hud_label+"       •       WALK"
		info.text="WASD   Move     ·     Mouse   Look     ·     H   Hide     ·     G or Esc   Edit"
	if atmosphere_fx:info.text+="     ·     V   Atmosphere"
	if interact_fx:info.text+="     ·     E   Interact"

func paint(group,key,value):
	for item in group.get_children():
		for i in item.mesh.get_surface_count():
			item.get_surface_override_material(i).set_shader_parameter(key,value)

# Attachments are rigid. Supports carry their loads only downstream.
func linked(uid):
	var members={uid:true}
	var pending=[uid]
	while not pending.is_empty():
		var key=pending.pop_back()
		for link in config.get("relations",[]):
			var member=""
			if key==link.parent and link.kind in ["attach","support"]:
				member=link.child
			elif key==link.child and link.kind=="attach":
				member=link.parent
			if member=="" or members.has(member):continue
			members[member]=true
			pending.append(member)
	return members.keys()

func can_edit(uid):
	if uid not in config.editable:return false
	for member in linked(uid):
		if member in config.get("locked",[]) or not last.has(member):return false
	return true

func choose(item):
	if selected:paint(selected,"selected",0.)
	if item and not can_edit(str(item.name)):
		selected=null
		refresh(str(item.name)+"  ·  Locked or outside the edit set")
		return
	selected=item
	if selected:paint(selected,"selected",1.)
	refresh()

func hit(screen):
	var start=cam.project_ray_origin(screen)
	var query=PhysicsRayQueryParameters3D.create(start,start+cam.project_ray_normal(screen)*cam.far)
	var found=get_world_3d().direct_space_state.intersect_ray(query)
	if found.is_empty():return null
	return found.collider.get_parent().get_parent()

# World-space translations, a yaw about the centered pivot, and a tint index.
func state(obj):
	var uid = str(obj.name)
	if interact_fx and interact_fx.closed_poses.has(uid):
		return interact_fx.base_state(uid)
	return [obj.position.x,obj.position.y,obj.position.z,obj.rotation.y,obj.get_meta("tint",0) if obj.has_meta("tint") else 0]

func snapshot():
	var states={}
	for obj in stage.get_children():
		states[str(obj.name)]=state(obj)
	return states

func sync_auto_light(obj):
	var uid = str(obj.name)
	if auto_lights.has(uid):
		var light = auto_lights[uid]
		light.global_position = obj.to_global(light.get_meta("source_offset"))

# Mood and switch state are independent. Always rebuild both from the original
# uniforms, including old shaders which have no separate emission_gain.
func update_emission(mat, mood_scale=null, lamp_scale=null):
	if not emission_bases.has(mat):
		var has_gain = mat.shader.get_shader_uniform_list().any(func(u): return u.name == "emission_gain")
		var base = {"facet":mat.get_shader_parameter("facet"), "factor":mat.get_shader_parameter("emission_factor"),
			"gain":mat.get_shader_parameter("emission_gain") if has_gain else null, "has_gain":has_gain}
		base.make_read_only()
		emission_bases[mat] = base
	if mood_scale != null: mood_scales[mat] = mood_scale
	if lamp_scale != null: lamp_scales[mat] = lamp_scale
	var original = emission_bases[mat]
	var illumination = mood_scales.get(mat, 1.0)
	var switch = lamp_scales.get(mat, 1.0)
	if original.has_gain:
		var gain = original.gain if original.gain is float else 1.0
		mat.set_shader_parameter("emission_gain", gain * switch)
	if original.factor is Vector3:
		mat.set_shader_parameter("emission_factor", original.factor * illumination * (1.0 if original.has_gain else switch))
	if mood_scales.has(mat) and original.facet is Color:
		var color = original.facet
		if illumination != 1.0:
			color = (color.srgb_to_linear() * illumination).linear_to_srgb()
			color.a = original.facet.a
		mat.set_shader_parameter("facet", color)

func apply(states):
	if interact_fx:interact_fx.close_all_doors_instant()
	for uid in states:
		var obj=stage.get_node(NodePath(uid))
		var row=states[uid]
		obj.position=vec(row)
		obj.rotation.y=row[3]
		obj.set_meta("tint",int(row[4]))
		sync_auto_light(obj)
		if interact_fx:interact_fx.sync_base_from_node(uid)
		paint(obj,"tint",palette[int(row[4])])
	refresh()

func recollect(states):
	var before={}
	for uid in states:
		before[uid]=state(stage.get_node(NodePath(uid)))
	return before

func edit(states):
	undo.append(recollect(states))
	if undo.size()>120:undo.pop_front()
	redo.clear()
	apply(states)

func reverse(stack,other):
	if stack.is_empty():return
	var states=stack.pop_back()
	other.append(recollect(states))
	apply(states)

func change(delta,angle=0.,tint=0):
	if not selected or not can_edit(str(selected.name)):return
	if interact_fx:interact_fx.close_all_doors_instant()
	var p=selected.position+delta
	var states={}
	for member in linked(str(selected.name)):
		var item=stage.get_node(NodePath(member))
		var target=item.position+delta
		if angle!=0.:target=p+(item.position-selected.position).rotated(Vector3.UP,angle)
		var old=state(item)
		var swatch=posmod(old[4]+tint,palette.size()) if item==selected else old[4]
		states[member]=[target.x,target.y,target.z,old[3]+angle,swatch]
	edit(states)

func store_layout(path):
	var temporary=path+".tmp"
	var file=FileAccess.open(temporary,FileAccess.WRITE)
	if not file:return false
	file.store_string(JSON.stringify(snapshot(),"  ",true,true))
	file.flush()
	var ok=file.get_error()==OK
	file.close()
	return ok and DirAccess.rename_absolute(ProjectSettings.globalize_path(temporary),ProjectSettings.globalize_path(path))==OK

func open_layout(path):
	if not FileAccess.file_exists(path):return false
	var states=JSON.parse_string(FileAccess.get_file_as_string(path))
	if not states is Dictionary or states.size()!=last.size():return false
	for uid in last:
		if not states.has(uid) or not states[uid] is Array or states[uid].size()!=5:return false
		for x in states[uid]:
			if not (x is float or x is int) or not is_finite(x):return false
		var yaw=Vector3(0,states[uid][3],0).y
		if not vec(states[uid]).is_finite() or not is_finite(yaw):return false
		# Static scenery and protected assemblies cannot be edited via a save.
		if not movable.has(uid):
			# JSON stores doubles. Compare in the engine's actual 3D precision.
			if vec(states[uid])!=vec(last[uid]) or yaw!=last[uid][3]:return false
		var swatch=states[uid][4]
		if swatch!=last[uid][4] and uid not in editable_ids:return false
		if swatch!=floor(swatch) or swatch<0 or swatch>=palette.size():return false
	edit(states)
	return true

func walk_start():
	if not config.has("player"):return
	set_dof(false)
	fly=false
	choose(null)
	var p=config.player
	lip_support = null
	walker=CharacterBody3D.new()
	walker.collision_layer=0
	walker.floor_max_angle = deg_to_rad(MAX_WALK_SLOPE_DEG)
	walker.floor_snap_length = 0.16
	add_child(walker)
	var shape=CollisionShape3D.new()
	walker.add_child(shape)
	shape.shape=CapsuleShape3D.new()
	shape.shape.radius=p.radius
	shape.shape.height=p.height
	shape.position.y=p.height*.5
	walker.position=vec(p.feet)
	eye_offset=Vector3.UP*(p.height-.11)
	point(walker.position+eye_offset,vec(p.at),Vector3.UP,65.)
	Input.mouse_mode=Input.MOUSE_MODE_CAPTURED
	refresh()

func walk_stop():
	walker.free()
	walker=null
	Input.mouse_mode=Input.MOUSE_MODE_VISIBLE
	refresh()

func walk_surface(body):
	return body and str(body.get_parent().get_parent().name) in config.get("walk_surfaces", [])

func tread_at(point):
	var ray = PhysicsRayQueryParameters3D.create(point + Vector3.UP * (STEP_H + .04),
		point - Vector3.UP * (STEP_H + .04), walker.collision_mask, [walker.get_rid()])
	var hit = get_world_3d().direct_space_state.intersect_ray(ray)
	if hit and walk_surface(hit.collider) and hit.normal.y >= FLOOR_Y:
		return hit
	return {}

func grounded():
	return walker.is_on_floor() or lip_support != null

func land(xf, motion, y):
	# Test the complete capsule sweep and recovery at the proposed landing.
	var start = xf.origin
	var lift = maxf(0., y + .002 - xf.origin.y)
	if lift > 0. and walker.test_move(xf, Vector3.UP * lift):
		return false
	xf.origin.y += lift
	if walker.test_move(xf, motion):
		return false
	xf.origin += motion
	if y < xf.origin.y - .0021:
		var down = KinematicCollision3D.new()
		if not walker.test_move(xf, Vector3.DOWN * (xf.origin.y - y + .01), down):
			return false
		if down.get_normal().y < FLOOR_Y or not walk_surface(down.get_collider()):
			return false
		xf.origin += down.get_travel()
	else:
		var query = PhysicsShapeQueryParameters3D.new()
		var capsule = walker.get_child(0)
		query.shape = capsule.shape
		query.transform = xf * capsule.transform
		query.exclude = [walker.get_rid()]
		if get_world_3d().direct_space_state.intersect_shape(query, 1):
			return false
	var horizontal = Vector2(xf.origin.x - start.x, xf.origin.z - start.z)
	if horizontal.length() > motion.length() + .01:
		return false
	walker.position = xf.origin
	walker.velocity.y = 0
	walker.apply_floor_snap()
	return true

func plane_y_at(hit, lip):
	return hit.position.y + (hit.normal.x * (hit.position.x - lip.x)
		+ hit.normal.z * (hit.position.z - lip.z)) / hit.normal.y

func try_step(before, motion):
	for i in walker.get_slide_collision_count():
		var contact = walker.get_slide_collision(i)
		for j in contact.get_collision_count():
			var body = contact.get_collider(j)
			var normal = contact.get_normal(j)
			if not walk_surface(body) or normal.y < -.01 or normal.y >= FLOOR_Y or normal.dot(motion) >= 0:
				continue
			# Probe just inside this lip. Capsule travel alone underestimates the rise.
			var lip = contact.get_position(j)
			var sample = lip - Vector3(normal.x, 0, normal.z).normalized() * .004
			sample.y = before.origin.y
			var hit = tread_at(sample)
			if not hit or hit.collider != body:
				continue
			# Both rays hit away from the riser. Compare the two planes at
			# the contact XZ, even when the approach descends under the capsule.
			var lip_y = plane_y_at(hit, lip)
			var source = tread_at(before.origin)
			if not source:
				continue
			var rise = lip_y - plane_y_at(source, lip)
			if rise <= .005 or rise > STEP_H + .000001:
				continue
			var landing_y = maxf(hit.position.y, lip_y)
			var toe = before.origin + motion - lip
			if Vector2(toe.x, toe.z).length() > config.player.radius + walker.safe_margin:
				continue
			if land(before, motion, landing_y):
				assisted_contact = {"slide": i, "body": body, "point": lip,
					"normal": normal, "low": before.origin.y, "high": landing_y}
				lip_support = hit
				return

func accepted_riser(slide, index, contact):
	# The lip and the vertical face can both generate points on the same
	# riser. Match only that vertical line, within the measured step span.
	if assisted_contact == null or slide != assisted_contact.slide:
		return false
	var point = contact.get_position(index)
	var offset = point - assisted_contact.point
	return contact.get_collider(index) == assisted_contact.body \
		and Vector2(offset.x, offset.z).length() < .0001 \
		and point.y >= assisted_contact.low - .0001 and point.y <= assisted_contact.high + .0001 \
		and contact.get_normal(index).dot(assisted_contact.normal) > .999

func walk_step(delta,move):
	var right=Vector3(cam.basis.x.x,0,cam.basis.x.z).normalized()
	var drive=(right*move.x+right.cross(Vector3.UP)*move.z).normalized()*1.55
	var drop=-.25 if walker.is_on_floor() else walker.velocity.y-9.81*delta
	walker.velocity=drive+Vector3.UP*drop
	var before = walker.transform
	var was_grounded = grounded()
	var previous = lip_support
	lip_support = null
	assisted_contact = null
	walker.move_and_slide()
	var motion = drive * delta
	if was_grounded and move != Vector3.ZERO and walker.is_on_wall():
		try_step(before, motion)
	if was_grounded and not grounded():
		# While the rounded toe crosses the lip, keep the same verified tread
		# under the footprint. Never advance farther than this tick's motion.
		var dest = before.origin + motion
		if previous and Vector2(dest.x - previous.position.x, dest.z - previous.position.z).length() <= config.player.radius:
			var support = tread_at(previous.position)
			if support and support.collider == previous.collider and land(before, motion, support.position.y):
				lip_support = support
		if not grounded():
			var hit = tread_at(dest)
			if hit and before.origin.y - hit.position.y > .005 and before.origin.y - hit.position.y <= STEP_H:
				# The trailing edge can still be resting on the upper tread.
				var rear = tread_at(dest - motion.normalized() * config.player.radius)
				if rear and rear.position.y > hit.position.y and rear.position.y - hit.position.y <= STEP_H:
					if land(before, motion, rear.position.y):
						lip_support = rear
				else:
					land(before, motion, hit.position.y)
	cam.position=walker.position+eye_offset
	var min_y = float(config.player.get("min_walk_y", config.player.feet[1] - 2.0))
	if walker.position.y < min_y:
		walk_stop()
		show_view(0)

func _physics_process(delta):
	if not walker:return
	if interact_fx and interact_fx.has_modal_or_seat():return
	walk_step(delta,movement())

func movement():
	return Vector3(float(Input.is_key_pressed(KEY_D))-float(Input.is_key_pressed(KEY_A)),0,float(Input.is_key_pressed(KEY_S))-float(Input.is_key_pressed(KEY_W)))

func _process(delta):
	if not fly:return
	var move=movement()
	var rise=float(Input.is_key_pressed(KEY_E))-float(Input.is_key_pressed(KEY_Q))
	cam.position+=(cam.basis*move+Vector3.UP*rise)*delta*(4.5 if Input.is_key_pressed(KEY_SHIFT) else 1.6)

func _unhandled_input(e):
	if film:return
	if not fly and e is InputEventKey and e.pressed and not e.echo:
		if e.keycode==KEY_V and atmosphere_fx:
			atmosphere_fx.set_enabled(not atmosphere_fx.is_enabled())
			refresh()
			return
		if e.keycode==KEY_E and interact_fx:
			interact_fx.trigger_nearest()
			refresh()
			return
		if e.keycode==KEY_ESCAPE and interact_fx and interact_fx.dismiss_modal_or_seat():
			refresh()
			return
	if interact_fx and interact_fx.has_modal_or_seat():return
	if e is InputEventMouseButton and not walker:
		if e.button_index==MOUSE_BUTTON_RIGHT:
			fly=e.pressed
			if fly:set_dof(false)
			Input.mouse_mode=Input.MOUSE_MODE_CAPTURED if fly else Input.MOUSE_MODE_VISIBLE
		elif e.button_index==MOUSE_BUTTON_LEFT and e.pressed and not fly:
			choose(hit(e.position))
	if e is InputEventMouseMotion and (fly or walker):
		cam.rotation.y-=e.relative.x*.002
		cam.rotation.x=clamp(cam.rotation.x-e.relative.y*.002,-1.48,1.48)
	if not e is InputEventKey or not e.pressed:return
	if walker:
		if not e.echo and e.keycode in [KEY_G,KEY_ESCAPE]:walk_stop()
		if not e.echo and e.keycode==KEY_H:overlay.visible=not overlay.visible
		return
	if e.keycode==KEY_G and not fly and not e.echo:
		walk_start()
		return
	if e.keycode==KEY_ESCAPE:
		fly=false
		Input.mouse_mode=Input.MOUSE_MODE_VISIBLE
		choose(null)
	if fly:return
	if e.ctrl_pressed or e.meta_pressed:
		if e.echo:return
		match e.keycode:
			KEY_S: refresh("Layout saved" if store_layout(savefile) else "Save failed")
			KEY_O: refresh("Layout restored" if open_layout(savefile) else "Missing or incompatible layout")
			KEY_Z: reverse(undo,redo)
			KEY_Y: reverse(redo,undo)
		return
	if e.echo and e.keycode not in [KEY_UP,KEY_DOWN,KEY_LEFT,KEY_RIGHT,KEY_PAGEUP,KEY_PAGEDOWN]:return
	var step=.1 if e.shift_pressed else .02
	var right=Vector3(cam.basis.x.x,0,cam.basis.x.z).normalized()
	var forward=Vector3.UP.cross(right)
	match e.keycode:
		KEY_TAB:show_view(view_index+(-1 if e.shift_pressed else 1))
		KEY_H:overlay.visible=not overlay.visible
		KEY_BRACKETLEFT,KEY_BRACKETRIGHT:
			if editable_ids.is_empty():return
			var step_index=1 if e.keycode==KEY_BRACKETRIGHT else -1
			var order=editable_ids.find(str(selected.name)) if selected else (-1 if step_index>0 else 0)
			var uid=editable_ids[posmod(order+step_index,editable_ids.size())]
			choose(stage.get_node(NodePath(uid)))
		KEY_LEFT:change(-right*step)
		KEY_RIGHT:change(right*step)
		KEY_UP:change(forward*step)
		KEY_DOWN:change(-forward*step)
		KEY_PAGEUP:change(Vector3.UP*step)
		KEY_PAGEDOWN:change(Vector3.DOWN*step)
		KEY_R:change(Vector3.ZERO,deg_to_rad(-5 if e.shift_pressed else 5))
		KEY_T:change(Vector3.ZERO,0.,1)
		KEY_X:
			if selected and can_edit(str(selected.name)):
				var reset={}
				for uid in linked(str(selected.name)):reset[uid]=last[uid]
				edit(reset)

func capture(file,frames):
	for _i in frames:await RenderingServer.frame_post_draw
	var image=get_viewport().get_texture().get_image()
	if image.save_png(file)!=OK:
		push_error("Capture failed "+file)
		get_tree().quit(1)

func record(folder):
	for i in config.views.size():
		show_view(i)
		await capture(folder+"/%02d.png"%i,14)
	print("CAPTURE PASS proof ",config.views.size())
	get_tree().quit()
