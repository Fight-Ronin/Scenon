shader_type spatial;
// Preserve authored faces and voxel palettes without screen-space processing.
uniform vec3 facet : source_color = vec3(1.);
uniform vec3 tint : source_color = vec3(1.);
uniform vec3 emission_color : source_color = vec3(0.);
uniform float emission_gain = 1.0;
uniform bool has_color;
uniform bool unlit;
uniform float roughness = .85;
uniform float selected = 0.;
void fragment(){
 vec3 color=facet*tint*(has_color?COLOR.rgb:vec3(1.));
 ALBEDO=unlit?vec3(0.):color;
 ROUGHNESS=roughness;
 SPECULAR=unlit?0.:.5;
 EMISSION=3.6*emission_color*emission_gain+selected*vec3(.55,.23,.04)+(unlit?color:vec3(0.));
}
