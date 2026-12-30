import { HEAD, NOISE } from './noise.glsl.js'; import { LIGHT, BEND, BRDF } from './light.glsl.js';
// The order of the layers: skin, trousers, shirt, jacket. What is worn beneath is drawn as if it lay further from the eye (by minus `by` metres), at the same place of the picture: so cloth wins over what it covers in every pose.
const LAYERED = `vec4 layered(vec3 p,float by){vec4 at=uVP*vec4(p,1);vec3 way=abs(uVP[0][3])+abs(uVP[1][3])+abs(uVP[2][3])<1e-6?(by=min(by,0.),-1.)*normalize(vec3(uVP[0][2],uVP[1][2],uVP[2][2])):normalize(uEyeV-p);vec4 q=uVP*vec4(p+way*by,1);return vec4(at.xy,q.z/q.w*at.w,at.w);}`;
export const BODY_V = HEAD + BEND + `layout(location=0) in uint aPoint;layout(location=1) in vec2 aU;layout(location=2) in vec3 aOwn;layout(location=3) in vec3 aHair;layout(location=4) in float aBack;uniform mat4 uVP;uniform vec3 uEyeV;uniform float uPx,uHairy;out vec3 vP,vN,vO;out vec2 vU;out vec3 vT;out vec2 vH;
${LAYERED}
void main(){int i=int(aPoint);mat4 m=skinOf(i);vec3 p=(m*vec4(at(tPoint,i).xyz,1)).xyz,n=normalize(mat3(m)*at(tNormal,i).xyz);vT=vec3(0,1,0);vH=vec2(1);
if(uHairy>0.){int j=i+int(aHair.y);vec3 q=(m*vec4(at(tPoint,j).xyz,1)).xyz;vT=normalize(aHair.y>0.?q-p:p-q);float w=aHair.x*.01,px=uPx*distance(uEyeV,p);vec3 s=normalize(cross(uEyeV-p,vT));p+=s*(aU.x-.5)*max(w,px*.75);vH=vec2(clamp(w/(px*.75),0.,1.),aHair.z);}
vP=p;vN=n;vO=aOwn;vU=aU;gl_Position=layered(p,-aBack);}`;
// The legs are always inside a skirt: along the way out of the body every point of it is moved past thighs and shins, and the cloth spans from one to the other.
// Same lines in people_cloth.gdshader and build_levels.py.
export const LEGS = `uniform vec3 uLegs[6];uniform float uLegR[9];uniform float uLap;
float past(vec3 p,vec3 e){float s=-1.;for(int g=0;g<2;g++)for(int k=0;k<2;k++){vec3 a=uLegs[g*3+k],d=uLegs[g*3+k+1]-a,w=p-a;float A=dot(d,d),B=dot(d,e),u=clamp((dot(d,w)-B*dot(e,w))/max(A-B*B,1e-5),0.,1.),across=k==0?smoothstep(.90,.45,abs(B)/sqrt(A)):smoothstep(.88,.72,abs(B)/sqrt(A));
for(int i=0;i<3;i++){float t=u*4.,j=min(floor(t),3.);int o=k*4+int(j);float r=mix(uLegR[o],uLegR[o+1],t-j)+uLap;vec3 q=w-u*d;float c=-dot(e,q),m=sqrt(max(dot(q,q)-c*c,0.)),h=m<r*.7071?sqrt(r*r-m*m):r*1.41421-m;float x=c+h;if(m<r*2.4)s=max(s,mix(-.05,x,across));u=clamp(dot(w+x*e,d)/A,0.,1.);}}return s;}`;
export const CLOTH_V = HEAD + BEND + LEGS + `uniform vec3 uEyeV;layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec2 aU;layout(location=3) in uvec4 aB;layout(location=4) in vec4 aW;layout(location=5) in float aBack;uniform mat4 uVP;uniform float uSkinned,uDraped;uniform vec3 uFall;out vec3 vP,vN;out vec2 vU;${LAYERED}
void main(){mat4 m=uSkinned>0.&&uDraped<.5?bend(aB,aW):mat4(1);vec3 p=(m*vec4(aP,1)).xyz;vN=mat3(m)*aN;if(uSkinned>0.&&uDraped<.5&&uLap>0.){float on=smoothstep(uFall.x,uFall.y,aP.y);if(on>0.){vec3 e=normalize(mat3(m)*vec3(aP.x,0,aP.z-uFall.z));float s=past(p,e);p+=e*on*.5*(s+sqrt(s*s+.00012));}}vP=p;vU=aU;gl_Position=layered(p,.0025-aBack);/* between their points cloth and skin cross: cloth goes first */}`;
export const NOTHING_F = HEAD + `void main(){}`;
export const AO_F = HEAD + BRDF + `in vec2 u;out vec4 o;uniform sampler2D tZ;uniform vec4 uProj;uniform vec2 uPix;uniform float uR;
vec3 P(vec2 q){float d=texture(tZ,q).r*2.-1.,z=uProj.w/(d+uProj.z);return vec3((q*2.-1.)*z/uProj.xy,-z);}
void main(){float d=texture(tZ,u).r;if(d>=1.){o=vec4(1);return;}vec3 p=P(u),a=P(u+vec2(uPix.x,0))-p,b=p-P(u-vec2(uPix.x,0)),c=P(u+vec2(0,uPix.y))-p,e=p-P(u-vec2(0,uPix.y));vec3 n=normalize(cross(abs(a.z)<abs(b.z)?a:b,abs(c.z)<abs(e.z)?c:e));float g=ign(gl_FragCoord.xy)*6.2832,s=0.,w=0.;
for(int k=0;k<2;k++){float R=uR*(k==0?1.:.25);vec2 r=.5*R*uProj.xy/-p.z;for(int i=0;i<12;i++){float t=(float(i)+.5)/12.,an=t*18.85+g;vec3 v=P(u+r*sqrt(t)*vec2(cos(an),sin(an)))-p;float l=length(v);s+=max(dot(n,v)/max(l,1e-6)-.12,0.)*smoothstep(R*1.6,R*.2,l);w+=1.;}}o=vec4(clamp(1.-s/w*1.9,0.,1.));}`;
export const AOBLUR_F = HEAD + `in vec2 u;out vec4 o;uniform sampler2D tA,tZ;uniform vec2 uD;uniform vec4 uProj;float z(vec2 q){return uProj.w/(texture(tZ,q).r*2.-1.+uProj.z);}void main(){float c=z(u),s=0.,w=0.;for(int i=-4;i<=4;i++){/* the noise comes round after nine points: all nine, almost alike, or stripes stay */vec2 q=u+uD*float(i);float k=exp(-float(i*i)*.02)*exp(-abs(z(q)-c)*160.);s+=texture(tA,q).r*k;w+=k;}o=vec4(s/w);}`;
// Colour of skin from melanin and blood: the same lines are in people_skin.gdshaderinc.
export const PIGMENT = `
uniform vec2 uTone;uniform float uFreckles,uAged,uPores,uOil,uStubble,uGloss,uLipstick,uBlush,uShadowMake,uScalp;uniform vec3 uLipC,uShadowC,uBeardC,uHairC;
vec3 pigment(float mel,float blood){blood/=1.+.45*max(mel-.4,0.);return vec3(.875,.774,.672)*exp(-mel*vec3(.56,.82,1.06)-blood*vec3(.045,.42,.34));}
uniform sampler2D tPhoto;float gSoft=0.,gEar=0.; // where the drawing is laid smooth (the closed lid), and the ear, whose blood shows less than its thin skin glows
vec3 skinColour(vec3 A,vec4 B,vec2 u,float cav,bool face){float L=smoothstep(1.6,.3,uTone.x),mel=uTone.x*A.r*2.+(A.r-.53)*.45*L,blood=uTone.y*(A.g+(A.g-.285)*1.1*L)*3.,lip=face?B.r:0.; // fair skin hides nothing: its patches show more

float fr=smoothstep(1.-uFreckles,1.-uFreckles+.25,B.g*1.15)*step(.001,uFreckles);mel+=fr*(.38+.25*uTone.x);
blood=mix(blood,uTone.y*(.55+A.g*2.7)+.45,lip*.9);mel=mix(mel,uTone.x*(.62+A.r*.62)+.17,lip);if(!face)mel=mix(mel,.10+uTone.x*.22,B.r);else{vec2 own=mix(texture(tPhoto,u).rg,textureLod(tPhoto,u,4.5).rg,gSoft)-.50196;own.y*=1.-.62*gEar;mel+=uTone.x*own.x*4.;blood+=uTone.y*own.y*4.;} // what this person's own skin has more or less
vec3 c=pigment(max(mel,0.),max(blood,0.));
if(face){vec2 q=(u-vec2(0.,.2))/.8,s=vec2(abs(q.x-.5),q.y);float bl=exp(-dot((s-vec2(.215,.585))/vec2(.085,.055),(s-vec2(.215,.585))/vec2(.085,.055)));c=mix(c,c*vec3(1.02,.66,.66),bl*uBlush);
float es=smoothstep(.0,.35,exp(-dot((s-vec2(.148,.742))/vec2(.062,.024),(s-vec2(.148,.742))/vec2(.062,.024))));c=mix(c,uShadowC,es*uShadowMake*.65);
c=mix(c,uLipC*(.55+.5*cav),lip*uLipstick*.88);float st=B.b*uStubble;c=mix(c,mix(c*vec3(.80,.82,.86),uBeardC,.35+.5*max(smoothstep(.5,.9,B.b),clamp(uStubble-1.,0.,1.))),clamp(st,0.,1.)*(.75+.10*clamp(uStubble-1.,0.,1.)));c=mix(c,mix(c*.45,uHairC*.75+c*.06*(2.-max(uScalp,1.)),.80+.18*max(uScalp-1.,0.)),smoothstep(.06,.60,B.a)*min(uScalp,1.));}
return c;}`;
export const FOLDS = `
// Skin folds where the face moves: the smile's line from the wing of the nose, the corner of the eye, the forehead, between the brows, the bridge of the nose. Centimetres of the neutral head; the same lines are in people_skin.gdshader.
uniform vec4 uFold;uniform float uSneer;
// a fold along a line: deepest in the middle, running out at both ends
float crease(vec2 p,vec2 a,vec2 b,float w){vec2 q=b-a;float t=dot(p-a,q)/dot(q,q),e=clamp(t,0.,1.),d=length(p-a-q*e);return exp(-d*d/(w*w))*smoothstep(0.,.30,e)*smoothstep(1.,.62,e);}
float along(vec2 p,vec2 a,vec2 b){vec2 q=b-a;return length(p-a-q*clamp(dot(p-a,q)/dot(q,q),0.,1.));}
float folds(vec3 P){if(P.z<1.)return 0.;vec2 p=vec2(abs(P.x),P.y);p+=.05*vec2(sin(P.y*3.1+P.x*1.3),sin(P.x*2.7-P.y*1.9));float h=0.;
float d=min(min(along(p,vec2(1.95,-.50),vec2(2.60,-1.7)),along(p,vec2(2.60,-1.7),vec2(3.20,-3.0))),along(p,vec2(3.20,-3.0),vec2(3.60,-4.5))),win=smoothstep(-.3,-1.6,p.y)*smoothstep(-5.2,-3.3,p.y);
h-=uFold.x*win*(.095*exp(-d*d/.085)-.075*exp(-pow((d-.75)/.50,2.))*smoothstep(-.1,.4,p.x-1.95-(-.5-p.y)*.40));
for(int i=0;i<4;i++){float a=.62-float(i)*.42;vec2 e=vec2(cos(a),sin(a)),c=vec2(5.0,3.35);h-=uFold.y*.020*crease(p,c+e*.0,c+e*(1.7-.15*float(i)),.10);}
d=abs(p.y-(1.72+.11*(p.x-3.)*(p.x-3.)));h-=uFold.y*.022*exp(-d*d/.022)*smoothstep(1.5,2.4,p.x)*smoothstep(4.8,3.7,p.x);
for(int i=0;i<3;i++){float k=float(i),y=6.95+k*.92+.12*sin(P.x*1.15+k*1.7)-.035*p.x*p.x*(.5+.2*k);d=abs(P.y-y);h-=uFold.z*(.034-.006*k)*exp(-d*d/.030)*smoothstep(4.4,2.0,p.x)*(.7+.3*sin(P.x*2.3+k*2.));}
h-=uFold.w*(.040*crease(p,vec2(.46,4.45),vec2(.78,6.6),.17)+.030*crease(p,vec2(1.05,5.5),vec2(1.35,6.7),.15)+.018*crease(vec2(P.x,P.y),vec2(-.8,4.25),vec2(.8,4.25),.13));
h-=uSneer*.022*(crease(p,vec2(.62,3.15),vec2(1.40,2.25),.10)+crease(p,vec2(.64,2.55),vec2(1.48,1.60),.10));return h*(1.+.9*uAged);}
// turns the normal by a height in metres
vec3 creased(vec3 n,vec3 P,float h){vec3 a=dFdx(P),b=dFdy(P),r=cross(b,n),s=cross(n,a);float d=dot(a,r);return normalize(abs(d)*n-sign(d)*(dFdx(h)*r+dFdy(h)*s));}
`;
// Places round the eye and in the nose, centimetres of the neutral head and the drawing: the same lines are in people_skin.gdshader.
export const PLACES = `
// the upper lid from its edge to over its fold: a closed lid is drawn smooth, its fold is in its shape
float lidOf(vec2 p){p.x=abs(p.x);float h=p.y-3.99+.36*(p.x-3.25)*(p.x-3.25);return smoothstep(-.12,.02,h)*smoothstep(.95,.55,h)*smoothstep(1.62,1.30,abs(p.x-3.2));}
// the red flesh in the inner corner of the eye
float fleshOf(vec2 p){vec2 q=(vec2(abs(p.x),p.y)-vec2(1.98,3.35))/vec2(.24,.18);return exp(-dot(q,q)*dot(q,q));}
// how deep in a nostril
float nostrilOf(vec2 u){return smoothstep(.0115,.0035,length(vec2(abs(u.x-.4)-.0335,u.y-.645)));}
`;
export const SKIN_F = HEAD + LIGHT + PIGMENT + FOLDS + PLACES + `
in vec3 vP,vN,vO;in vec2 vU;uniform sampler2D tPig,tRel,tPig2,tRel2,tMarks;uniform float uFace;
void main(){bool face=uFace>.5;vec3 g=normalize(vN),v=normalize(uEye-vP);if(!gl_FrontFacing)g=-g;vec4 B=texture(tMarks,vU);
vec3 A=mix(texture(tPig,vU).rgb,texture(tPig2,vU).rgb,uAged),R=mix(texture(tRel,vU).rgb,texture(tRel2,vU).rgb,uAged),R3=mix(textureLod(tRel,vU,3.5).rgb,textureLod(tRel2,vU,3.5).rgb,uAged);float flesh=0.;if(face){gEar=smoothstep(6.7,7.3,abs(vO.x));A.g=mix(A.g,.285+(A.g-.285)*.4,gEar);}
if(face&&vO.z>7.){float lid=lidOf(vO.xy);gSoft=lid*.9;flesh=fleshOf(vO.xy);/* only the pores stay */A=mix(A,mix(textureLod(tPig,vU,6.5).rgb,textureLod(tPig2,vU,6.5).rgb,uAged)+(A-mix(textureLod(tPig,vU,1.6).rgb,textureLod(tPig2,vU,1.6).rgb,uAged))*.3+vec3(0,.04,0),gSoft);R.xy=mix(R.xy,.5+(R.xy-mix(textureLod(tRel,vU,1.6).rg,textureLod(tRel2,vU,1.6).rg,uAged))*.2,lid);R.z=mix(R.z,1.,lid*.9);R3.xy=mix(R3.xy,vec2(.5),lid);R.z=min(R.z,1.-.98*nostrilOf(vU));}
vec3 m=vec3(R.xy*2.-1.,1.);m.xy*=uPores;m.z=sqrt(max(1.-dot(m.xy,m.xy),.05));vec3 m3=vec3((R3.xy*2.-1.)*uPores,1.);vec3 n=bumped(g,vP,vU,m),gm=bumped(g,vP,vU,m3);float fold=face?folds(vO):0.;if(fold!=0.){n=creased(n,vP,fold*.0096);gm=creased(gm,vP,fold*.0096*.8);}
if(flesh>.01){float h=flesh*(.050+.0022*sin(vO.x*71.+2.*sin(vO.y*39.))*sin(vO.y*83.+vO.x*31.));n=creased(n,vP,h*.0096);gm=creased(gm,vP,h*.0096);}
float lip=face?B.r:0.;vec3 col=skinColour(A,B,vU,R.z,face)*smoothstep(-.05,.5,R.z);if(fold<0.){float k=min(-fold*3.6,.24);col*=vec3(1.-k*.7,1.-k,1.-k);}float rimLid=face?smoothstep(1.66,1.50,length(vec3(abs(vO.x),vO.yz)-vec3(3.095,3.62,8.1)))*step(8.3,vO.z):0.;col=mix(col,mix(col*vec3(.50,.27,.25),vec3(.25,.075,.065)*mix(1.,.5,smoothstep(1.,2.8,uTone.x)),.72),rimLid*mix(.62,.88,smoothstep(3.75,3.45,vO.y)));col=mix(col,vec3(.48,.135,.115)*mix(1.,.50,smoothstep(.8,2.8,uTone.x)),flesh*.85);float r=clamp(A.b-uOil*.13+.05*(1.-uOil),.2,.9);r=mix(r,.34,max(rimLid,flesh)*.8);r=mix(r,r*mix(1.,.45,uGloss),lip);if(!face)r=mix(r,.24,B.r);if(face)r=mix(r,.80,smoothstep(.06,.60,B.a)*min(uScalp,1.));
float oc=ao(),nv=max(dot(n,v),1e-3),vr=length(fwidth(n));r=clamp(sqrt(r*r+min(vr*vr*.9,.22)),.16,1.);float s=shade(vP,g,gl_FragCoord.xy);
float nl=max(mix(dot(n,uSunD),dot(gm,uSunD),.45),0.);vec3 dif=uSun*s*nl/PI+uRim*max(dot(gm,uRimD),0.)/PI+ambient(gm)*aoTint(oc,col)*mix(1.,R.z,.5);
float f0=.028+.010*lip,k2=mix(.17,.45,lip*uGloss);vec3 ns=normalize(mix(gm,n,.45+.25*lip)); // light that glances along the skin must not glitter on every pore
vec3 sp=uSun*s*mix(ggx(ns,v,uSunD,r,f0),ggx(ns,v,uSunD,r*.55,f0),k2)+uRim*mix(ggx(ns,v,uRimD,r,f0),ggx(ns,v,uRimD,r*.55,f0),k2);
vec3 rf=reflect(-v,n);vec2 k=dfg(nv,r);float so=clamp(pow(nv+oc,exp2(-16.*r-1.))-1.+oc,0.,1.)*smoothstep(-.35,.25,dot(rf,g)+oc*.4)*R.z;sp+=mix(around(rf,r),around(rf,r*.55),k2)*(f0*k.x+k.y*.8)*so;sp*=mix(1.,R.z,.6);
// light through what is thin: ears and the wings of the nose
if(face){float thin=smoothstep(7.4,8.6,abs(vO.x))*smoothstep(6.2,4.8,vO.y)*smoothstep(-3.2,-1.6,vO.y);float tr=pow(max(dot(v,-uSunD),0.)*.6+.4*max(dot(-g,uSunD),0.),1.6);dif+=(uSun*tr*.26+uRim*max(dot(-v,uRimD),0.)*.06+uRim*max(dot(g,-uRimD),0.)*.025)*thin*vec3(.90,.17,.08)*mix(1.,.35,smoothstep(.8,2.6,uTone.x));}
vec3 q=sqrt(max(col,vec3(1e-4)));oD=vec4(dif*q,1);oS=vec4(sp,1);oC=vec4(q,1);}`;
// The eye: iris at the bottom, white with veins, the shade of the lids; the wet cornea is a piece of its own above it.
export const EYE_F = HEAD + LIGHT + `
in vec3 vP,vN,vO;in vec2 vU;uniform sampler2D tEye;uniform vec3 uIris1,uIris2;uniform float uIrisWide,uPupil,uVeins,uAgedEye;uniform mat3 uHead;
void main(){vec2 e=(vU-.5)*3.2;float r=length(e),R=.60*uIrisWide,x=r/R;vec2 dir=e/max(r,1e-4);vec3 g=normalize(vN);float pl=uPupil,y=clamp((x-pl)/(1.-pl),0.,1.);
// the pupil widens: the fibres are read from where they would lie at rest
float ry=x<1.?mix(.33,1.,y):x;vec2 ru=dir*ry*.60/3.2+.5;vec3 m=texture(tEye,ru).rgb;vec3 ir=mix(uIris1,uIris2,m.r);ir=mix(ir,uIris2*vec3(1.15,.95,.75),smoothstep(.5,1.,m.g)*.5);ir*=mix(.55,1.,smoothstep(0.,.5,m.g));ir=mix(vec3(dot(ir,vec3(.3,.6,.1))),ir,.90)*1.05;
ir*=mix(1.,.18,smoothstep(.74,1.0,x+.05*(m.r-.5)));ir*=smoothstep(pl-.025,pl+.05,x)*.985+.015;
vec3 w=vec3(.80,.755,.72)*mix(vec3(1),vec3(.93,.80,.72),smoothstep(.70,1.35,r));w=mix(w,w*vec3(.96,.92,.78),uAgedEye*.7);w=mix(w,vec3(.55,.13,.10),texture(tEye,vU).b*uVeins*.62);float inner=smoothstep(.95,1.4,-e.x*sign(vO.x));w=mix(w,vec3(.62,.27,.22),inner*.6);
float lim=smoothstep(.97,1.15,x);w*=mix(1.,.62,smoothstep(.62,1.45,abs(e.x)));vec3 col=mix(ir,w*.86,lim);float oc=ao();vec3 f=uHead*vec3(0,0,1);float lid=smoothstep(.95,.18,(vU.y-.5)*3.2)*.72+.28;
vec3 n=x<1.?normalize(mix(f,g,.2)-uHead*vec3(e*.55,0.)+uHead*vec3(dir*(m.r-.5)*.4,0.)):g;float s=shade(vP,g,gl_FragCoord.xy);
float nl=x<1.?max(dot(n,uSunD)*.75+.25,0.):max((dot(n,uSunD)+.25)/1.25,0.),ca=x<1.?1.+1.5*pow(max(dot(normalize(uHead*vec3(-e,.25)),uSunD),0.),2.5)*smoothstep(pl,1.,x):1.;
vec3 dif=uSun*s*nl/PI*ca+uRim*max(dot(n,uRimD),0.)/PI*.6+ambient(n)*pow(oc,1.4);dif*=lid;oD=vec4(0);oS=vec4(dif*col,1);oC=vec4(0,0,0,1);}`;
export const CORNEA_F = HEAD + NOISE + LIGHT + `
in vec3 vP,vN,vO;in vec2 vU;uniform int uKind;uniform float uWet;
void main(){vec3 g=normalize(vN),v=normalize(uEye-vP);if(!gl_FrontFacing)discard;
if(uKind==1){if(vU.x>.5){vec2 u=vec2((vU.x-.5)*2.,vU.y),q=abs(u-.5)*2.;float up=smoothstep(.34,1.,u.y),k=clamp(.58*pow(up,1.25)+.30*smoothstep(.45,1.,q.x)+.16*smoothstep(.22,0.,u.y),0.,.86);vec3 warm=vec3(.10,.028,.022)*k*(uSun*.12+.10)*.35;oD=vec4(0);oS=vec4(warm,k);oC=vec4(0,0,0,k);return;}}
float r=.05;vec3 n=g;if(uKind==0){float d=length((vU-.5)*3.2),out_=smoothstep(.62,.80,d);n=normalize(g+out_*.045*vec3(fbm(vO*7.,3),fbm(vO*7.+9.,3),fbm(vO*7.+4.,3)));r=mix(.03,.10,out_);}
float s=shade(vP,g,gl_FragCoord.xy),oc=ao(),nv=max(dot(n,v),1e-3);vec3 rf=reflect(-v,n);vec2 k=dfg(nv,r);vec3 e=uSun*s*ggx(n,v,uSunD,r,.026)*.8*(uKind==0?0.:1.)+uRim*ggx(n,v,uRimD,max(r,.05),.026)+around(rf,r+.10)*(.026*k.x+k.y)*.62*smoothstep(.25,.85,oc)*smoothstep(-.35,.2,rf.y+oc*.7);if(uKind==0){vec3 kd=normalize(uBox[0].xyz),kx=normalize(cross(vec3(0,1,0),kd)),ky=cross(kd,kx);vec2 w=vec2(dot(rf,kx),dot(rf,ky))/max(dot(rf,kd),.05);vec2 h=abs(w)-vec2(.13,.19);float lit=dot(rf,kd)>0.?smoothstep(.035,-.015,length(max(h,0.))+min(max(h.x,h.y),0.)):0.;e=e*vec3(.55)+(uBoxC[0]+uSun*.5)*lit*.30*mix(1.,.45,smoothstep(.62,.80,length((vU-.5)*3.2)))*smoothstep(.15,.6,oc);}else e=e*.9*uWet+.3*(uSun*s*pow(max(dot(n,normalize(uSunD+v)),0.),60.)*.10+uBoxC[0]*.012*smoothstep(.2,.9,dot(n,normalize(uBox[0].xyz+v))));oD=vec4(0);oS=vec4(e,0);oC=vec4(0);}`;
export const MOUTH_F = HEAD + NOISE + LIGHT + `in vec3 vP,vN,vO;in vec2 vU;uniform int uKind;uniform float uYellow;
void main(){vec3 n=normalize(vN),v=normalize(uEye-vP);if(!gl_FrontFacing)n=-n;float deep=smoothstep(5.,9.4,vO.z);vec3 c;float r;if(uKind==0){float tip=smoothstep(.9,.25,abs(vO.y+3.25));c=mix(vec3(.70,.63,.53),vec3(.62,.50,.34),uYellow)*(.92+.16*vnoise(vO*6.))*mix(vec3(.82,.62,.46),vec3(1),tip);r=.12;}else{float bud=vnoise(vO*22.),mid=exp(-vO.x*vO.x*14.)*smoothstep(5.6,7.4,vO.z);c=mix(vec3(.47,.13,.115),vec3(.60,.22,.19),vnoise(vO*5.));c=mix(c,vec3(.66,.30,.265),smoothstep(7.8,9.2,vO.z))*(.90+.20*bud)*(1.-.22*mid);r=.30;n=normalize(n+.22*vec3(bud-.5,vnoise(vO*22.+7.)-.5,0));}
n=normalize(n+.10*vec3(fbm(vO*12.,2),fbm(vO*12.+5.,2),0));float oc=mix(ao(),1.,.55*smoothstep(8.2,9.4,vO.z)),s=shade(vP,n,gl_FragCoord.xy);/* the front of the mouth is lit through the lips */vec3 a=ambient(n);a=mix(a,dot(a,vec3(.3333))*(uKind==0?vec3(1.10,.97,.90):vec3(1.22,.90,.84)),.85);/* what light gets in here has come off lips and cheeks: the blue of the sky is gone */vec3 l=uSun*s*max(dot(n,uSunD),0.)/PI+a*oc*oc*(.10+.90*deep),e=uSun*s*ggx(n,v,uSunD,r,.045)+around(reflect(-v,n),r)*(.045*dfg(max(dot(n,v),.001),r).x)*oc*oc*deep;oD=vec4(0);oS=vec4((c*l+e)*mix(.35,1.,deep),1);oC=vec4(0,0,0,1);}`;
// A hair's light: a narrow weak white glance, the coloured one from its far wall, and what passes through (Marschner, after Karis).
export const FIBRE = `
float lobe(vec3 t,vec3 l,vec3 v,float al,float be,out float cp,out float cd){float si=clamp(dot(l,t),-1.,1.),sr=clamp(dot(v,t),-1.,1.),ti=asin(si),tr=asin(sr),th=.5*(ti+tr)-al;cd=cos(.5*(tr-ti));vec3 a=l-si*t,b=v-sr*t;cp=dot(a,b)/sqrt(max(dot(a,a)*dot(b,b),1e-9));return exp(-th*th/(2.*be*be))/(be*2.5066)*cos(ti)/max(cd*cd,.35);}
uniform float uShine;float tilt=0.;
vec3 fibre(vec3 t,vec3 l,vec3 v,vec3 c,float s,float through){float cp,cd,al=radians(-3.5+(s-.5)*4.)+tilt,be=radians(6.);float a=lobe(t,l,v,al,be,cp,cd)*.25*sqrt(max(.5+.5*cp,0.))*(.0465+.9535*pow(1.-sqrt(max(.5+.5*dot(l,v),0.)),5.));float b=lobe(t,l,v,-1.5*al,be*2.2,cp,cd);vec3 z=pow(c,vec3(.8/max(cd,.1)))*exp(17.*cp-16.78);float d=lobe(t,l,v,-.5*al,be*.6,cp,cd);vec3 tt=pow(c,vec3(.5/max(cd,.1)))*exp(-3.65*cp-3.98);return vec3(a)*.70*uShine+b*z*(.4+1.4*s)*uShine*.15+d*tt*through;}`;
export const FUZZ_F = HEAD + LIGHT + FIBRE + `in vec3 vP,vN,vT;in vec2 vU,vH;uniform vec3 uCol;uniform float uDense,uOpaque,uRooted;
void main(){if(vH.y>uDense)discard;vec3 t=normalize(vT),v=normalize(uEye-vP),g=normalize(vN);float s=shade(vP+g*.0006,g,gl_FragCoord.xy),oc=ao();vec3 c=uCol*mix(.75,1.3,fract(vH.y*7.3));float st=sqrt(max(1.-pow(dot(uSunD,t),2.),0.));vec3 q=uSun*s*(c/PI*st*(.35+.65*max(dot(g,uSunD),0.))+fibre(t,uSunD,v,c,vH.y,.12)*max(dot(g,uSunD)+.3,0.)*.16);vec3 f=normalize(v-t*dot(v,t));q+=c*ambient(normalize(g+f*.4))*oc+around(reflect(-v,normalize(g*.5+f)),.5)*.006*oc*uShine;
float a=vH.x*uOpaque*(1.-smoothstep(.55,1.05,vU.y)*.8)*mix(uRooted,1.,smoothstep(0.,.30,vU.y));oD=vec4(0);oS=vec4(q*a,a);oC=vec4(0,0,0,a);}`;
// Cloth: folds baked from its fall, the weave as a tile, seams from their distance, patterns printed along the thread.
export const PRINT = `
float cell(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
// one motif to a place, with sharp edges, none over another; e: metres of one point of the screen
float edge(float d,float e){return clamp(.5-d/e,0.,1.);}
float flower(vec2 q,float r,float e){float l=length(q),k=abs(cos(atan(q.y,q.x)*2.5)),f=edge(l-r*(.50+.50*pow(k,.55)),e);f*=1.-.34*edge(abs(k*l)-r*.055,e+r*.05)*step(r*.26,l)-.16*smoothstep(r*.25,r*.6,l);float c=edge(l-r*.24,e);return mix(f,.12+.88*edge(l-r*.10,e),c);}
float leaf(vec2 q,float r,float e){float t=q.x/r,y=abs(q.y),w=r*.34*pow(max(1.-t*t,0.),.75)*(1.-.25*t),f=edge(y-w+max(abs(t)-.97,0.)*r,e);f*=1.-.70*edge(y-r*.018,e);float v=abs(fract((q.x-y*.9)/(r*.26))-.5)*r*.26;return max(f*(1.-.38*edge(v-r*.012,e)),edge(max(y-r*.016,abs(t+1.12)*r-r*.16),e));}
float print(vec2 m,int k,float e){if(k==1)return edge(-asin(sin(m.y*6.2832/.030))*.030/6.2832,e);if(k==2)return edge(abs(fract(m.x/.016)-.5)*.016-.00045,e)*.6;if(k==3){vec2 s=vec2(edge(-asin(sin(m.x*6.2832/.055))*.055/6.2832,e),edge(-asin(sin(m.y*6.2832/.055))*.055/6.2832,e)),t=vec2(edge(abs(fract(m.x/.055+.14)-.5)*.055-.0016,e),edge(abs(fract(m.y/.055+.14)-.5)*.055-.0016,e));return clamp((s.x+s.y)*.36+(t.x+t.y)*.3,0.,1.);}
if(k==4){vec2 g=m/.022;g.x+=.5*mod(floor(g.y),2.);return edge(length((fract(g)-.5)*.022)-.0039,e);}
if(k==5||k==6){float z=k==5?.040:.039,o=0.;vec2 g=m/z;g.x+=.5*mod(floor(g.y),2.);vec2 i=floor(g),q=(g-i-.5)*z;float a=cell(i),b=cell(i+31.),t=a*6.2832;q-=(vec2(b,cell(i+57.))-.5)*z*.10;mat2 R=mat2(cos(t),sin(t),-sin(t),cos(t));o=k==5?flower(R*q,z*(.27+.09*b),e):leaf(R*q,z*(.40+.05*b),e);
/* small ones where four of them meet */vec2 h=vec2(m.x/z+.5*mod(floor(m.y/z+.5),2.)+.25,m.y/z+.5),p=(fract(h)-.5)*z;t=cell(floor(h)+11.)*6.2832;p=mat2(cos(t),sin(t),-sin(t),cos(t))*p;return max(o,k==5?flower(p,z*.11,e)*.85:leaf(p,z*.15,e)*.8);}return 0.;}
/* from some metres off a print is finer than the points of the screen: four looks at each instead of one */float printFar(vec2 m,int k){vec2 a=dFdx(m)*.25,b=dFdy(m)*.25;float e=max(length(fwidth(m))*.8,.00025);if(dot(a,a)+dot(b,b)<3e-7)return print(m,k,e);return(print(m+a+.4*b,k,e)+print(m-a-.4*b,k,e)+print(m+b-.4*a,k,e)+print(m-b+.4*a,k,e))*.25;}`;
export const CLOTH_F = HEAD + NOISE + LIGHT + PRINT + `in vec3 vP,vN;in vec2 vU;uniform sampler2D tFold,tInfo,tWeave;uniform vec3 uTint,uTint2,uTint3,uTintP;uniform float uPrint;uniform vec2 uWeave;uniform float uRough,uFuzz,uWorn,uStitch,uShoe;uniform int uPattern;
// How much of the second and of the third colour: each of the four nearest points of the picture is read by itself, so between the first and the third the second never shows as a fringe.
vec2 zones(vec2 u){vec2 n=vec2(textureSize(tInfo,0)),p=u*n-.5,i=floor(p),f=p-i,r=vec2(0);for(int k=0;k<4;k++){vec2 o=vec2(k&1,k>>1),w=mix(1.-f,f,o);float z=texelFetch(tInfo,ivec2(clamp(i+o,vec2(0),n-1.)),0).b*2.;r+=w.x*w.y*vec2(smoothstep(.25,.75,z)*(1.-smoothstep(1.25,1.75,z)),smoothstep(1.25,1.75,z));}return clamp((r-.5)/clamp(length(fwidth(p)),.4,1.)+.5,0.,1.);}
// A button: a rim, a shallow dish, four holes and two bars of thread. q in radii from its middle; the way its face leans, and how much of hole and thread there is.
vec4 button(vec2 q,float e,float metal){float l=length(q);vec2 h=abs(q)-.25,o=q/max(l,.001);float lean=-1.1*smoothstep(.52,.64,l)*smoothstep(.76,.68,l)+1.3*smoothstep(.84,.98,l);if(metal>.5)return vec4(o*(lean+1.2*smoothstep(.18,.26,l)*smoothstep(.38,.30,l)),0.,0.);
float hole=smoothstep(.125+e,.125-e,length(h)),bar=max(abs(q.x)-.27,abs(abs(q.y)-.25)-.075),thread=smoothstep(e,-e,bar);return vec4(o*lean+vec2(0.,sign(h.y)*1.4*thread*smoothstep(.02,.07,abs(h.y))),hole*(1.-thread),thread);}
void main(){vec3 g=normalize(vN),v=normalize(uEye-vP);bool back=!gl_FrontFacing&&dot(g,v)<.40;if(back)g=-g;/* a crease that folds over itself stays the outside */vec4 I=texture(tInfo,vU);vec2 Z=zones(vU);vec3 F=textureLod(tFold,vU,0.).xyz,m=texture(tFold,vU).xyz*2.-1.;bool knob=F.z<.25;/* there two channels tell the place on the button */vec2 q=(textureLod(tInfo,vU,0.).ga-.5)*3.;if(knob){I.g=1.;I.a=step(.75,F.x);}vec2 M=vU*uWeave.y;vec4 Wv=texture(tWeave,vU*uWeave.x);vec3 W=Wv.xyz;
float mark=I.a*(1.-smoothstep(.20,.26,I.a)),knit=uShoe*smoothstep(.05,.09,mark),fade=(1.-uShoe)*mark*5.,sole=uShoe*Z.x*(1.-knit),flat_=smoothstep(.25,.6,I.a),d=I.g*.025,own=(1.-flat_)*(1.-sole)*(1.-knit)*(1.-uShoe*Z.y);/* the fourth channel: metal; below it on shoes what is a sock, on denim where it is washed out */
vec4 K=vec4(0);if(knob){float e=length(fwidth(q))*.6;K=button(q,max(e,.02),I.a)*(1.-smoothstep(.25,.7,e));m=vec3(K.xy,1);own=0.;}
float tilt=length(m.xy);if(uShoe<.5&&!knob&&tilt>.42)m.xy*=(.42+(tilt-.42)*.5)/tilt;/* cloth leans no steeper in its small folds */if(back)m.xy=-m.xy;
float far=clamp(length(fwidth(vU*uWeave.x))*1.6,0.,1.);m.xy+=(W.xy*2.-1.)*own*(1.-far)*1.15;m=normalize(m);vec3 n=bumped(g,vP,vU,m);float lean=dot(n,v);if(lean<.12)n=normalize(n+v*(.12-lean));/* what leans away from us would shine like glass */
vec3 c=mix(uTint,uTintP,uPattern>0?printFar(M/uPrint,uPattern)*(1.-clamp(Z.x+Z.y,0.,1.)):0.);c=mix(c,uTint2,Z.x);c=mix(c,uTint3,Z.y);
// worn cloth pales on what stands out, along its seams and where it was washed out; the thread of the seams shows
float raise=I.r-.8;if(uStitch>0.&&!knob)c*=1.+(1.-flat_)*(1.-smoothstep(.0004,.0030,length(fwidth(M))))*.46*fbm(vec3(M.x*900.,M.y*28.,1.),2);/* no two threads took the same dye */
if(uWorn>0.){float w=uWorn*(smoothstep(-.02,.24,raise)*.24+.35*smoothstep(.0045,.001,abs(d-.0035))+.24*(fbm(M.xyy*vec3(9.,5.,3.),3)*.5+.12)+.86*fade);c=mix(c,c*1.6+vec3(.075,.080,.085),clamp(w,0.,.94));}
if(uStitch>0.){float px=length(fwidth(M)),k=smoothstep(.0013+px,.0004,abs(d-.0050))*mix(smoothstep(.2,.4,fract((M.x+M.y)*210.)),.7,clamp(px*300.,0.,1.));c=mix(c,uTint2*1.1,k*.6*clamp(1.3-px*350.,0.,1.));}
// what is pale stays pale in its hollows: light comes there off the cloth itself, not off sky and ground
float pale=smoothstep(.22,.60,dot(c,vec3(.2126,.7152,.0722))),low=smoothstep(.45,.95,I.r);c*=mix(1.,W.z*2.,own)*mix(mix(.76,1.,pale),mix(1.06,1.,pale),low);if(knob){if(Z.x+Z.y<.5&&flat_<.5)c=c*.35+vec3(.016,.010,.007);/* horn, where it has no colour of its own */c=mix(mix(c,c*.12,K.z),uTint*.82,K.w);}
// each cloth shines in its own way: the weave says how much its threads mirror, from sweatshirt (0) to leather (1)
float lace=uShoe*Z.y,gloss=mix(mix(mix(Wv.a,.30,sole),.04,knit),.20,lace);if(knob)gloss=.7;float r=clamp(mix(mix(uRough*(1.10-.38*gloss)+(.5-W.z)*.2*own,.58,sole),.95,knit),.12,1.);r=mix(r,.72,lace);if(knob)r=mix(.40,.8,K.w);float turn=length(fwidth(n));r=clamp(sqrt(r*r+min(turn*turn*.6,.16)),.12,1.);/* fine grain does not glitter */
float oc=ao()*mix(mix(.55,.74,pale),1.,smoothstep(.35,.85,I.r)),nv=max(dot(n,v),1e-3),s=shade(vP+g*.012*smoothstep(.75,.15,dot(g,uSunD)),g,gl_FragCoord.xy);if(back)oc=max(oc*.85,.30);/* light comes through thin cloth */
if(flat_>.5){vec3 fm=mix(vec3(.62,.60,.56),uTint2,.35);float mr=.34;oD=vec4(0);oS=vec4(uSun*s*ggx(n,v,uSunD,mr,.7)*fm+around(reflect(-v,n),mr)*fm*oc,1);oC=vec4(0,0,0,1);return;}
vec3 am=ambient(normalize(mix(n,g,.25+.35*pale)));am=mix(am,vec3(dot(am,vec3(.2126,.7152,.0722))),.80*pale);
float fuzz=knit>.5?.45:uFuzz,wrap=.12*fuzz;vec3 l=uSun*(s*max((dot(n,uSunD)+wrap)/(1.+wrap),0.)+(back?.16*abs(dot(g,uSunD)):0.))/PI+uRim*max(dot(n,uRimD),0.)/PI+am*aoTint(oc,mix(c,vec3(dot(c,vec3(.2126,.7152,.0722))),.7*pale));float f0=.018+.030*gloss;vec3 e=uSun*s*ggx(n,v,uSunD,r,f0)+uRim*ggx(n,v,uRimD,r,f0);vec2 k=dfg(nv,r);e+=around(reflect(-v,n),r)*(f0*k.x+k.y*(.10+.80*gloss))*oc*(1.-.6*fuzz);
// loose fibres catch the light at the edges
float fz=pow(1.-nv,3.5)*fuzz;e+=(ambient(n)*oc+uSun*s*max(dot(n,uSunD)+.3,0.)*.3/PI+uRim*max(dot(n,uRimD)+.3,0.)*.3/PI)*fz*(c*.7+.03);oD=vec4(0);oS=vec4(c*l+e,1);oC=vec4(0,0,0,1);}`;
export const FLOOR_F = HEAD + LIGHT + `in vec3 vP,vN;in vec2 vU;uniform vec3 uF1,uF2;void main(){float s=shade(vP,vec3(0,1,0),gl_FragCoord.xy),oc=ao();vec3 a=ambient(vec3(0,1,0));vec3 l=a+uSun*max(uSunD.y,0.)/PI,k=(a*oc+uSun*s*max(uSunD.y,0.)/PI)/l;float d=length(vP.xz);float f=smoothstep(3.2,.6,d);vec3 q=vec3(1)-(vec3(1)-k)*f;float al=1.-min(min(q.x,q.y),q.z);al=clamp(al*.85,0.,1.);oD=vec4(0);oS=vec4(0,0,0,al);oC=vec4(0,0,0,al);}`;
// Light spreads under the skin and red goes farthest (d'Eon and Luebke); then all is put together with a film curve.
export const SPREAD_F = HEAD + `in vec2 u;out vec4 o;uniform sampler2D tD,tZ;uniform vec2 uDir;uniform vec4 uProj;uniform vec4 uK[25];float lz(vec2 q){return uProj.w/(texture(tZ,q).r*2.-1.+uProj.z);}void main(){vec4 c=texture(tD,u);if(c.a<.01){o=c;return;}float z=lz(u);vec3 s=c.rgb*uK[0].rgb;vec2 e=uDir/z;for(int i=1;i<25;i++){vec2 q=u+e*uK[i].a;vec4 a=texture(tD,q);float w=clamp(a.a,0.,1.)*exp(-abs(lz(q)-z)*160.);s+=mix(c.rgb,a.rgb/max(a.a,.01)*c.a,w)*uK[i].rgb;}o=vec4(s,c.a);}`;
export const FINAL_F = HEAD + BRDF + `in vec2 u;out vec4 o;uniform sampler2D tD,tS,tC,tB;uniform vec3 uF1,uF2;uniform float uExp;uniform vec2 uScreen;
vec3 agx(vec3 v){const mat3 M=mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,.0792237451477643,.0791661274605434,.879142973793104);v=M*v;v=clamp(log2(max(v,1e-10)),-12.47393,4.026069);v=(v+12.47393)/16.5;vec3 a=v*v,b=a*a;v=15.5*b*a-40.14*b*v+31.96*b-6.868*a*v+.4298*a+.1191*v-.00232;v=pow(max(v,0.),vec3(1.22));float l=dot(v,vec3(.2126,.7152,.0722));v=l+1.12*(v-l);const mat3 I=mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,-.0990297440797205,-.0989611768448433,1.15107367264116);return clamp(I*v,0.,1.);}
void main(){vec4 d=texture(tD,u),s=texture(tS,u),a=texture(tC,u);vec2 q=(u-vec2(.40,.60))*vec2(uScreen.x/uScreen.y,1.);vec3 f=mix(uF2,uF1,smoothstep(0.,1.05,length(q)));float al=clamp(a.a,0.,1.);vec3 c=f*(1.-al)+d.rgb*a.rgb/max(d.a,.01)*step(.005,d.a)+s.rgb;c+=texture(tB,u).rgb*.045;o=vec4(agx(c*uExp)+(ign(gl_FragCoord.xy)-.5)/255.,1);}`;
export const GLOW_F = HEAD + `in vec2 u;out vec4 o;uniform sampler2D tS;uniform vec2 uD;uniform float uCut;void main(){vec3 s=vec3(0);float w=0.;for(int i=-6;i<=6;i++){float k=exp(-float(i*i)/14.);vec3 c=texture(tS,u+uD*float(i)).rgb;if(uCut>0.)c=max(c-uCut,0.)/(1.+c);s+=c*k;w+=k;}o=vec4(s/w,1);}`;
