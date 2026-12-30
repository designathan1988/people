// Light shared by all materials: surroundings, the main light's shadow, the shine of a surface. Metres.
export const BRDF = `
float ggx(vec3 n,vec3 v,vec3 l,float r,float f0){vec3 h=normalize(v+l);float a=max(r*r,.0006),a2=a*a,nh=max(dot(n,h),0.),nl=max(dot(n,l),0.),nv=max(dot(n,v),1e-3),d=nh*nh*(a2-1.)+1.,D=a2/(PI*d*d),V=.5/(nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2)+1e-5);return D*V*(f0+(1.-f0)*pow(1.-max(dot(l,h),0.),5.))*nl;}
vec2 dfg(float nv,float r){vec4 q=r*vec4(-1,-.0275,-.572,.022)+vec4(1,.0425,1.04,-.04);float a=min(q.x*q.x,exp2(-9.28*nv))*q.x+q.y;return vec2(-1.04,1.04)*a+q.zw;}
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}`;
export const LIGHT = BRDF + `
uniform vec3 uEye,uSun,uSunD,uRim,uRimD,uSky,uHorizon,uGround;uniform vec4 uBox[3];uniform vec3 uBoxC[3];uniform vec2 uBoxS[3];uniform sampler2DShadow uShade;uniform sampler2D uShadeZ,tAO;uniform mat4 uS;uniform float uSoft,uSpan;uniform vec2 uScreen;
layout(location=0) out vec4 oD;layout(location=1) out vec4 oS;layout(location=2) out vec4 oC;
vec3 around(vec3 d,float r){float m=smoothstep(-.03-.75*r,.03+.75*r,d.y+.02);vec3 a=mix(uHorizon,uSky,pow(clamp(d.y+.35*r,0.,1.),mix(.55,.9,r))),b=mix(uHorizon*.55+uGround*.45,uGround,clamp(-d.y*3.+.4*r,0.,1.)),q=mix(b,a,m);
for(int i=0;i<3;i++){vec3 n=uBox[i].xyz,t=normalize(cross(vec3(0,1,0),n)),u=cross(n,t);float z=dot(d,n);vec2 p=vec2(dot(d,t),dot(d,u))/max(z,.02);float e=.015+1.25*r*r+.25*r;vec2 g=smoothstep(uBoxS[i]+e,uBoxS[i]-e,abs(p)),l=min(uBoxS[i]/(uBoxS[i]+e*.55),vec2(1));q+=uBoxC[i]*g.x*g.y*l.x*l.y*smoothstep(-.1,.25,z);}return q;}
vec3 ambient(vec3 n){return around(n,1.);}
float ao(){return texture(tAO,gl_FragCoord.xy/uScreen).r;}
vec3 aoTint(float a,vec3 c){vec3 x=2.0404*c-.3324,y=-4.7951*c+.6417,z=2.7552*c+.6903;return max(vec3(a),((a*x+y)*a+z)*a);}
// Softer the farther the thing that casts it.
float shade(vec3 p,vec3 n,vec2 fc){float px=uSpan/2048.;vec4 q=uS*vec4(p+n*px*2.6+uSunD*px*1.2,1);vec3 s=q.xyz*.5+.5;if(any(lessThan(s.xy,vec2(0)))||any(greaterThan(s.xy,vec2(1))))return 1.;float g=ign(fc)*6.2832,z=0.,k=0.,R=uSoft/uSpan*.36;for(int i=0;i<14;i++){float r=sqrt((float(i)+.5)/14.),a=float(i)*2.39996+g;float d=texture(uShadeZ,s.xy+R*r*vec2(cos(a),sin(a))).r;if(d<s.z-.0004){z+=d;k+=1.;}}if(k<.5)return 1.;float pen=clamp((s.z-z/k)*4.*uSoft/uSpan,.0006,R*1.4),t=0.;for(int i=0;i<30;i++){float r=sqrt((float(i)+.5)/30.),a=float(i)*2.39996+g;t+=texture(uShade,vec3(s.xy+pen*r*vec2(cos(a),sin(a)),s.z-.0002-pen*.06));}return t/30.;}
vec3 bumped(vec3 g,vec3 P,vec2 U,vec3 m){vec3 px=dFdx(P),py=dFdy(P);vec2 a=dFdx(U),b=dFdy(U);float d=a.x*b.y-a.y*b.x;if(abs(d)<1e-16)return g;vec3 t=(px*b.y-py*a.y)*sign(d),q=(py*a.x-px*b.x)*sign(d);float l=length(t),k=length(q);m.xy*=smoothstep(.08,.25,min(l,k)/max(max(l,k),1e-20));/* in a face as thin as a needle the picture runs nowhere */t=normalize(t-g*dot(t,g));q=normalize(q-g*dot(q,g));return normalize(t*m.x+q*m.y+g*max(m.z,.05));}
`;
// Bones and points come from textures: points already carry shape and expression.
export const BEND = `uniform sampler2D tBones,tPoint,tNormal;uniform highp usampler2D tSkin;
vec4 at(sampler2D t,int i){return texelFetch(t,ivec2(i&511,i>>9),0);}
mat4 bone(int b){return mat4(texelFetch(tBones,ivec2(0,b),0),texelFetch(tBones,ivec2(1,b),0),texelFetch(tBones,ivec2(2,b),0),texelFetch(tBones,ivec2(3,b),0));}
mat4 bend(uvec4 b,vec4 w){return bone(int(b.x))*w.x+bone(int(b.y))*w.y+bone(int(b.z))*w.z+bone(int(b.w))*w.w;}
mat4 skinOf(int i){uvec4 q=texelFetch(tSkin,ivec2(i&511,i>>9),0);uvec4 b=q&255u;vec4 w=vec4(q>>8u);return bend(b,w/dot(w,vec4(1)));}`;
