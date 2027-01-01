shader_type spatial;
render_mode unshaded, fog_disabled, cull_disabled, depth_draw_never, depth_test_disabled, shadows_disabled;
uniform sampler2D scene_color : hint_screen_texture, filter_linear, repeat_disable;
uniform sampler2D depth : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D surfaces : hint_normal_roughness_texture, filter_nearest, repeat_disable;
uniform float ink : hint_range(0.,1.5) = 1.;
uniform float simplify : hint_range(0.,1.) = .8;
uniform vec3 shade = vec3(.18,.18,.37);
uniform vec3 key = vec3(1.,.84,.58);
uniform vec3 pen = vec3(.072,.048,.147);
void vertex(){POSITION=vec4(VERTEX.xy,1.,1.);}
uniform float graphic;
uniform bool outdoor_horizon = false;
float paper_hash(vec2 p){
 vec3 v=fract(p.xyx*vec3(.1031,.103,.0973));
 v+=dot(v,v.yzx+33.33);
 return fract((v.x+v.y)*v.z);
}
vec3 paper_grain(vec2 frag_px){
 // Horizontally soften the fibers but keep a fine, fixed tooth at pixel scale.
 vec2 p=frag_px*.65;
 vec2 cell=floor(p);
 float fiber=mix(paper_hash(cell),paper_hash(cell+vec2(1.,0.)),smoothstep(0.,1.,fract(p.x)));
 float tooth=mix(fiber,paper_hash(frag_px),.38);
 vec3 cream=mix(vec3(1.),vec3(1.0,0.97,0.91),.12);
 return cream*(1.0+0.028*(2.*tooth-1.));
}
float value(vec3 c){return dot(c,vec3(.25,.64,.11));}
float eye_depth(vec2 p,mat4 ip){
 vec4 pos=ip*vec4(p*2.-1.,textureLod(depth,p,0.).r,1.);
 return -pos.z/pos.w;
}
vec3 norm_at(vec2 p){
 return textureLod(surfaces,p,0.).rgb*2.-1.;
}
vec3 painted(vec3 c, vec3 n){
 // Bounded display-like values in the Forward+ linear HDR pass.
 vec3 v=sqrt(max(c,vec3(0.)));
 float y=value(v);
 float tiers=mix(7.,5.,graphic);
 float u=min(1.25,y*1.055)*tiers;
 float width=clamp(.64*fwidth(u),.14,.49);
 float tier=(floor(u)+smoothstep(.5-width,.5+width,fract(u)))/tiers;
 float tone=mix(y*1.055,tier,(.52+.24*graphic)*simplify);
 if(graphic > 0.0) tone+=graphic*.22*(tone-.48);
 vec3 hue=(v-y)*1.28;
 float shadow=1.-smoothstep(.16,.70,y);
 vec3 dark=shade*shadow*(.28+.15*n.y);
 vec3 tint=(key-.77)*.22*(1.-shadow);
 return max(vec3(tone)+hue+dark+tint-.018,vec3(.015));
}
void fragment(){
 vec2 uv=SCREEN_UV;
 vec2 px=vec2(1.+.60*graphic)/VIEWPORT_SIZE;
 vec3 c=textureLod(scene_color,uv,0.).rgb;
 vec3 n=norm_at(uv);
 float z=eye_depth(uv,INV_PROJECTION_MATRIX);
 float contour=0., crease=0., seam=0.;
 vec3 mean=vec3(0.);
 for(int i=0;i<2;i++){
   vec2 d=i==0?vec2(px.x,0.):vec2(0.,px.y);
   vec2 a=uv-d,b=uv+d;
   float za=eye_depth(a,INV_PROJECTION_MATRIX),zb=eye_depth(b,INV_PROJECTION_MATRIX);
   // Second difference suppresses coplanar slopes. Draw on the nearer surface.
   float jump=min(max(za,zb)-z,abs(za+zb-2.*z))/max(z,.1);
   contour=max(contour,smoothstep(.004,.031,jump));
   vec3 na=norm_at(a),nb=norm_at(b);
   float bend=max(length(na-n),length(nb-n));
   crease=max(crease,smoothstep(.42,1.32,bend));
   vec3 left=textureLod(scene_color,a,0.).rgb;
   vec3 right=textureLod(scene_color,b,0.).rgb;
   mean+=left+right;
   float delta=length(sqrt(max(left,vec3(0.)))-sqrt(max(right,vec3(0.))));
   seam=max(seam,smoothstep(.23,.64,delta));
 }
 vec3 rgb=painted(mix(c,mean*.25,.32*simplify*(1.-contour)),mat3(INV_VIEW_MATRIX)*n);
 float far_fade=1.-.56*smoothstep(3.,11.,z);
 if(outdoor_horizon) far_fade*=1.-smoothstep(45.,95.,z);
 float stroke=max(contour*.93,max(.39*crease,.25*seam))*far_fade;
 stroke+=graphic*.32*max(crease,seam)*far_fade;
 float haze=.12*smoothstep(3.3,13.,z);
 rgb=mix(rgb,vec3(.71,.73,.9),haze);
 vec3 mark=pen*(1.-.58*graphic)+rgb*mix(.17,.04,graphic);
 rgb=mix(rgb,mark,min(1.,ink*stroke));
 if(graphic > 0.5){
   rgb*=paper_grain(floor(FRAGCOORD.xy));
 }
 ALBEDO=rgb*rgb+max(vec3(0.),c-1.2)*.55;
 ALPHA=1.;
}
