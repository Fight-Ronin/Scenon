shader_type spatial;
render_mode specular_disabled;
uniform vec3 extent;
uniform vec3 center;
uniform float detail = 1.;
uniform int family;
uniform int pattern;
uniform float trust;

uniform vec3 facet : source_color;
uniform bool has_color;
uniform vec3 tint : source_color = vec3(1.);
uniform float selected = 0.;
uniform float emission_gain = 1.0;
uniform bool comic = false;
uniform float window_glow = 1.;
uniform float night_window_glow = 0.;
varying vec3 loc;
varying vec3 axes;
varying vec3 world;
varying vec3 w_norm;
void vertex(){
 loc=VERTEX;
 axes=NORMAL;
 world=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
 w_norm = mat3(MODEL_MATRIX) * NORMAL;
}
float hash21(vec2 p){
 vec3 v=fract(p.xyx*vec3(.1031,.103,.0973));
 v+=dot(v,v.yzx+33.33);
 return fract((v.x+v.y)*v.z);
}
float wash(vec2 p){
 vec2 t=fract(p);
 t=t*t*(3.-2.*t);
 vec2 q=floor(p);
 return mix(mix(hash21(q),hash21(q+vec2(1.,0.)),t.x),
            mix(hash21(q+vec2(0.,1.)),hash21(q+vec2(1.,1.)),t.x),t.y);
}
float line(float t,float radius){
 float w=clamp(fwidth(t)*.7,.0001,.07);
 return 1.-smoothstep(radius-w,radius+w,abs(t));
}
float hatch_stroke(float phase, float stroke_w){
 // Filter the unwrapped phase, then resolve subpixel stripes to their mean coverage.
 float footprint=max(fwidth(phase),.0001);
 float d=abs(fract(phase)-.5);
 float half_px=.5*footprint;
 float overlap=min(d+half_px,stroke_w)-max(d-half_px,-stroke_w);
 float coverage=clamp(overlap/footprint,0.,1.);
 return mix(coverage,2.*stroke_w,smoothstep(.32,.70,footprint));
}
float triplanar_hatch(vec3 wp, vec3 wn, float freq, float stroke_w){
 vec3 tw = pow(abs(normalize(wn)), vec3(4.0));
 tw /= max(tw.x + tw.y + tw.z, 1e-4);
 // The frequency sign flips the diagonal on all three planes.
 vec2 axis=vec2(abs(freq),-freq)*.70710678;
 vec3 strokes=vec3(hatch_stroke(dot(wp.yz,axis),stroke_w),
                   hatch_stroke(dot(wp.xz,axis),stroke_w),
                   hatch_stroke(dot(wp.xy,axis),stroke_w));
 return dot(tw,strokes);
}
void fragment(){
 vec3 n=normalize(axes);
 vec3 w=abs(n);
 vec3 unit=(loc-center)/max(extent,vec3(.0001));
 vec2 uv=w.y>max(w.x,w.z)?unit.xz:(w.x>w.z?unit.zy:unit.xy);
 vec2 p=w.y>max(w.x,w.z)?loc.xz:(w.x>w.z?loc.zy:loc.xy);
 vec2 span=w.y>max(w.x,w.z)?extent.xz:(w.x>w.z?extent.zy:extent.xy);
 vec3 base=sqrt(max((has_color?COLOR.rgb:vec3(1.))*facet*tint,vec3(0.)));
 float rim=pow(clamp(1.-dot(NORMAL,VIEW),0.,1.),3.);
 float wide=wash(p*vec2(4.,10.));
 float clear=1.-smoothstep(.004,.021,length(fwidth(p)));
 float fiber=wash(p*vec2(12.,84.)+wide*.72);
 float wear=wash(p*vec2(34.,18.)+wide*.33);
 float thin=1.-smoothstep(.005,.027,length(fwidth(uv)));
 vec2 inner=(.5-abs(uv))*span;
 float inset=min(inner.x,inner.y);
 float edge=line(inset-.008,.003);
 float glint=0.;
 float mark=(wide-.53)*.048;
 float gloss=.76;
 vec3 gold=vec3(1.,.75,.41);
 vec3 dark=vec3(.13,.085,.18);
 vec3 painted=base;
 if(family==1){
   vec2 q=span.y>span.x?p.yx:p;
   float longitudinal=wash(q*vec2(1.8,29.));
   if(span.y>span.x*2.){
      wide=longitudinal;
      fiber=wash(q*vec2(4.,74.)+wide*.14);
      wear=wash(q*vec2(4.,35.));
      mark=(wide-.5)*.025;
   }
   float drift=wash(q*vec2(3.,21.));
   float vein=sin(q.y*177.+drift*5.+wide*4.);
   mark+=clear*(.056*vein*wear+.083*(fiber-.5)-.071*line(vein+.64,.12)*wide);
   float gild=line(inset-.022,.0019)+.3*line(inset-.032,.0014);
   if(min(span.x,span.y)>.19&&pattern==0){
     float kite=line(abs(inner.x-.04)+abs(inner.y-.04)-.013,.003);
     painted=mix(painted,gold,min(1.,gild*.64+kite)*thin);
   }
   mark+=edge*wear*.11*clear;
 }else if(family==2||family==8){
   vec2 r=uv*vec2(7.,5.);
   float motif=abs(fract(r.x+.5)-.5)+abs(fract(r.y+.5)-.5);
   float seam=line(inset-.019,.0016)*smoothstep(-.46,.09,sin((p.x+p.y)*460.));
   mark+=.049*(fiber-.5)+.051*(wear-.5)+.055*line(motif-.32,.034)*thin;
   painted=mix(painted,vec3(1.,.86,.59),clear*seam*.84);
   if(family==2&&min(span.x,span.y)>.22){
     float stripe=.62*line(inset-.036,.003)+.4*line(inset-.043,.001);
     painted=mix(painted,vec3(.98,.78,.48),thin*stripe);
   }
   glint=(family==8?.18:.085)*rim;
   gloss=family==8?.43:.9;
 }else if(family==3||family==6){
   float a=dot(reflect(-VIEW,NORMAL),normalize(vec3(-.4,1.,.3)));
   glint=.12*line(a-.3,.084)+.22*line(a-.49,.03)+.08*line(a-.62,.017)+.14*rim;
   if(family==6){
      painted=mix(painted,vec3(.23,.49,.64),.42);
      glint+=.16*line(uv.x+uv.y*.47+.27,.063)+.1*line(uv.x+uv.y*.47+.39,.015);
   }
   gloss=.23;
 }else if(family==4){
   glint=.12*rim+.18*smoothstep(.966,.977,dot(NORMAL,normalize(vec3(-.47,.55,.68))));
   gloss=.31;
 }else if(family==5){
   mark+=(wide-.5)*.22+n.y*.13;
 }else if(family==7){glint=.35;}
 if(pattern==1){
   float row=floor(p.y/.185);
   vec2 board=vec2((p.x+row*.58)/1.17,p.y/.185);
   vec2 joint=abs(fract(board)-.5);
   float seam=max(line(joint.x-.5,.0018),line(joint.y-.5,.011));
   mark+=(hash21(floor(board))-.5)*.124-.19*seam;
 }else if(pattern==2){
   mark+=.043*sin(p.y*2.)+.028*(fiber-.5);
   vec2 r=vec2(fract(p.x*2.),p.y);
   float ornament=abs(r.x-.5)+abs(r.y-1.06)*1.5;
   painted=mix(painted,vec3(.8,.47,.28),.36*line(ornament-.15,.012)+.28*line(p.y-.93,.006));
 }else if(pattern==3){
   float u=abs(fract(p.x*2.)-.5);
   mark+=.092*line(u-.39,.016)-.14*line(u-.42,.023);
 }
 if(pattern==8){
   vec2 q=unit.xy;
   painted=mix(vec3(1.,.86,.61),vec3(.28,.69,.83),smoothstep(-.33,.48,q.y));
   float cloud=wash(q*vec2(4.,11.)+wide*.61);
   painted=mix(painted,vec3(1.,.95,.78),smoothstep(.54,.62,cloud)*.87);
   if(q.y<-.22+.11*sin(9.*q.x)+cloud*.17)painted=vec3(.22,.55,.62);
   if(q.y<-.4+.13*cos(6.*q.x)+wear*.14)painted=vec3(.12,.35,.41);
   glint=.15;
 }else if(pattern>=4){
   // A small edition of relief landscapes. Vary the horizon, sun and palette
   // with each print. All motifs stay in the local coordinates of the plate.
   vec2 xy=unit.xy;
   float k=float(pattern-4);
   float f=sin(k*4.1);
   float sun=line(length((xy-vec2(-.22+.14*k,.22+f*.055))*vec2(1.63,1.)),.144);
   painted=mix(vec3(.96,.69,.42),vec3(.26,.67,.78),smoothstep(-.16,.48,xy.y));
   painted=mix(painted,vec3(1.,.89,.52),sun);
   float x=xy.x+.18*f;
   float mountain=.25-abs(x-.17)*1.16+wide*.065;
   float farhill=.18-abs(x+.25)*.84+wide*.05;
   if(xy.y<farhill)painted=vec3(.37,.58,.7);
   if(xy.y<mountain)painted=xy.y>.158+sin(x*70.)*.02?vec3(.98,.87,.7):vec3(.18,.4,.55);
   if(xy.y<-.12)painted=mix(vec3(.15,.4,.49),vec3(.45,.74,.77),wide)+.095*line(sin(xy.y*156.+wide),.12);
   if(xy.y<-.37+abs(x)*.25+wear*.04)painted=vec3(.1,.22,.32);
   for(int j=0;j<7;j++){
     float i=float(j);
     float branch=abs(xy.x-(.24+i*.041)*sign(f+.22));
     float ht=.22+.125*cos(i*2.57);
     if(xy.y<-.28+ht-branch*5.&&branch<.058)painted=vec3(.12,.28,.32)+.046*cos(i);
   }
   painted=mix(painted,painted.brg,.23*k);
 }
 mark-=.065*clear*line(fiber-.29,.042)*smoothstep(.41,.8,wear);
 vec3 color=mix(base,painted*(1.+mark),detail);
 // Soft window-shaped pools of light in world space. Moving an object through
 // them changes illumination while pigment stays on the original surface.
 vec2 window=world.xz+vec2(.68,.37)*world.y;
 float glow=smoothstep(.03,.3,sin(window.x*3.+window.y*.83));
 glow*=smoothstep(-.1,.12,cos(window.y*2.8-.48*window.x));
 glow*=smoothstep(-.98,-.15,n.y);
 color*=mix(vec3(.96,.974,1.015),vec3(1.19,1.114,.997),glow*.75*window_glow);
 // Keep only the worn crease in the pigment.
 if(comic && family!=3 && family!=4 && family<6){
   color=mix(color,dark,detail*.18*clear*edge*wear);
 }
 ALBEDO=max(color*color,vec3(.004));
 ROUGHNESS=gloss;
 vec3 ambient_fill = ALBEDO * vec3(.115,.125,.175);
 if(comic && family!=3 && family!=4 && family<6){
   float sh1=triplanar_hatch(world,w_norm,18.0,.10);
   float sh2=triplanar_hatch(world,w_norm,-21.0,.085);
   ambient_fill *= 1. - detail * min(.52, sh1*.30 + sh2*.28);
 }
 EMISSION=selected*vec3(.55,.23,.04)*(.22+rim)+ambient_fill+detail*glint*vec3(1.,.9,.72)*(.44+.56*color)*(.68+.32*trust);
 if(family==6 && night_window_glow>0.){
  vec2 cell=floor(world.xz*.45)+floor(world.y*.35)*vec2(13.7,7.3);
  float seed=hash21(cell);
  float lit=smoothstep(.18,.42,seed);
  vec3 warm=mix(vec3(1.,.74,.40),vec3(1.,.88,.64),fract(seed*7.13));
  ALBEDO*=1.-.35*night_window_glow;
  EMISSION+=warm*(.18+.64*lit)*night_window_glow*emission_gain;
 }
 if(family==9 || family==7){
  ALBEDO=vec3(0.);
  EMISSION=base*base*(family==7?1.55:1.)*emission_gain+selected*vec3(.16,.06,0.);
 }
}
void light(){
 if(family!=9 && family!=7){
 float x=dot(NORMAL,LIGHT);
 float gate=smoothstep(-.05,.09,x);
 float steps=gate*(.23+.36*smoothstep(.24,.32,x)+.41*smoothstep(.64,.75,x));
 float shade=mix(max(x,0.),steps,comic?1.:.76);
 if(comic && family!=3 && family!=4 && family<6){
   float lum_lit = clamp(shade * ATTENUATION, 0.0, 1.0);
   float h1=triplanar_hatch(world,w_norm,18.0,.10)*(1.0-smoothstep(0.28,0.62,lum_lit));
   float h2=triplanar_hatch(world,w_norm,-21.0,.085)*(1.0-smoothstep(0.06,0.30,lum_lit));
   shade*=1.-detail*min(.68,h1*.42+h2*.40);
 }
 DIFFUSE_LIGHT+=shade*LIGHT_COLOR*ATTENUATION*mix(vec3(.78,.88,1.19),vec3(1.12,.99,.87),.46+.47*shade)/3.14159;
 float a=max(dot(NORMAL,normalize(LIGHT+VIEW)),0.);
 float shine=.021*smoothstep(.82,.96,a);
 if(family==3||family==6)shine=.16*smoothstep(.951,.968,a)+.21*smoothstep(.991,.999,a);
 if(family==4)shine=.3*smoothstep(.973,.986,a);
 SPECULAR_LIGHT+=shine*ATTENUATION*LIGHT_COLOR*gate*detail*.47;
}
}
