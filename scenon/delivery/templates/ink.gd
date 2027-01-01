extends RefCounted
# Only transient state belongs to this instance. The loaded world owns no ink resources.
var config = {}
var quad: MeshInstance3D
var viewport: Viewport
var original_taa: bool
var material: ShaderMaterial
var use_history=true
var comic=false
var textured=false
var outline_color: Color
var look=0
var line=1.0
var shapes=.80
const PALETTES=[
	[Vector3(.18,.18,.37),Vector3(1.,.84,.58),Vector3(.072,.048,.147)],
	[Vector3(.065,.21,.35),Vector3(.95,1.04,.86),Vector3(.03,.085,.15)],
	[Vector3(.22,.105,.37),Vector3(1.19,.68,.67),Vector3(.086,.028,.14)]]
func attach(camera:Camera3D,profile:Dictionary):
	detach()
	if not profile.contour_shader:return
	comic=profile.comic
	textured=profile.textured
	viewport=camera.get_viewport()
	original_taa=viewport.use_taa
	quad=MeshInstance3D.new()
	quad.name="AnimationPass"
	quad.mesh=QuadMesh.new()
	quad.mesh.size=Vector2(2,2)
	quad.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	quad.extra_cull_margin=16000.
	quad.position.z=-.2
	material=ShaderMaterial.new()
	material.shader=load(profile.contour_shader)
	if not textured:
		material.set_shader_parameter("outdoor_horizon",config.has("outdoor_horizon"))
	material.render_priority=-127
	quad.material_override=material
	camera.add_child(quad)
	refresh()

func refresh():
	if not is_instance_valid(quad):return
	viewport.use_taa=use_history
	if textured:
		material.set_shader_parameter("outline_color",outline_color)
		material.set_shader_parameter("ink",line)
		return
	for i in 3:
		material.set_shader_parameter(["shade","key","pen"][i],PALETTES[look][i])
	material.set_shader_parameter("graphic",1. if comic else 0.)
	material.set_shader_parameter("ink",line)
	material.set_shader_parameter("simplify",shapes)

func detach():
	if is_instance_valid(viewport):viewport.use_taa=original_taa
	if is_instance_valid(quad):quad.free()
	quad=null
	material=null
	viewport=null
