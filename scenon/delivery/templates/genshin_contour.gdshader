shader_type spatial;
render_mode unshaded, fog_disabled, cull_disabled, depth_draw_never, depth_test_disabled, shadows_disabled;
uniform sampler2D scene_color : hint_screen_texture, filter_linear, repeat_disable;
uniform sampler2D depth : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D surfaces : hint_normal_roughness_texture, filter_nearest, repeat_disable;
uniform vec4 outline_color : source_color = vec4(.18824,.14118,.26275,1.);
uniform float ink = 1.;

void vertex() { POSITION = vec4(VERTEX.xy,1.,1.); }

float distance_at(vec2 p, mat4 ip) {
    vec4 pos = ip*vec4(p*2.-1.,textureLod(depth,p,0.).r,1.);
    return -pos.z/pos.w;
}

void fragment() {
    vec2 uv = SCREEN_UV;
    vec3 color = textureLod(scene_color,uv,0.).rgb;
    float z = distance_at(uv,INV_PROJECTION_MATRIX);
    vec3 n = textureLod(surfaces,uv,0.).rgb*2.-1.;
    float stroke = 0.;
    for (int i=0; i<2; i++) {
        vec2 d = (i==0 ? vec2(1.,0.) : vec2(0.,1.)) / VIEWPORT_SIZE;
        float a = distance_at(uv-d,INV_PROJECTION_MATRIX);
        float b = distance_at(uv+d,INV_PROJECTION_MATRIX);
        // Only mark the nearer pixel. A depth second difference rejects planar slopes.
        float jump = min(max(a,b)-z,abs(a+b-2.*z))/max(z,.1);
        float silhouette = smoothstep(.004,.023,jump);
        vec3 other = textureLod(surfaces,uv+(b>a ? d : -d),0.).rgb*2.-1.;
        float crease = smoothstep(.50,1.19,length(other-n)) * (1.-smoothstep(.012,.045,abs(a-b)/max(z,.1)));
        stroke = max(stroke, max(.91*silhouette,.43*crease));
    }
    float solid = step(.000001,textureLod(depth,uv,0.).r);
    float fade = solid*(1.-.72*smoothstep(3.5,15.,z));
    vec3 dye = color*.16 + outline_color.rgb*.42;
    color = mix(color,dye,min(.88,ink*stroke*fade));
    ALBEDO = mix(color,vec3(.49,.59,.83),solid*.035*smoothstep(7.,22.,z));
    ALPHA = 1.;
}
