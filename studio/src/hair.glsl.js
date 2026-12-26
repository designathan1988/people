import { HEAD, NOISE } from './noise.glsl.js'; import { LIGHT } from './light.glsl.js'; import { FIBRE } from './scene.glsl.js';
// A strand follows three or four guides. Small locks lie in big ones; each lock runs a little its own way; waves, curls and loose hairs come on top.
// A measured strand (uM > 0) brings its own shape instead: what it has beside its guides, point by point.
// What a strand has beside its guides turns with them along the way. Strands fill the depth of the hair. The same lines are in people_hair_strands.gdshader.
export const HAIR_V = HEAD + `layout(location=0) in uvec4 aG;layout(location=1) in vec4 aW;layout(location=2) in vec3 aO;layout(location=3) in vec3 aC;layout(location=4) in vec4 aS;layout(location=5) in vec3 aRN;layout(location=6) in vec3 aB;layout(location=7) in vec4 aQ;
uniform sampler2D tG;uniform highp usampler2D tTag;uniform sampler2D tShape,tRest;uniform int uM,uCols;uniform float uFlip,uWild,uWarp;uniform mat4 uVP;uniform mat3 uTurn;uniform vec3 uEyeV,uMid;uniform float uPx,uFine,uWide,uCm,uFlat;uniform float uClump,uBind,uDrift,uWave,uWaveStep,uCurl,uCurlStep,uFrizz,uTaper,uTailFrom;uniform int uK;out vec3 vP,vT,vN;out vec4 vI;out float vC,vDeep;
void guide(int g,float w,float y,inout vec3 p,inout vec3 t,inout float high){if(w<=0.)return;int i=clamp(int(y),0,18);float f=y-float(i);vec4 b4=texelFetch(tG,ivec2(i,g),0),c4=texelFetch(tG,ivec2(i+1,g),0);vec3 b=b4.xyz,c=c4.xyz;high+=w*(i<2?texelFetch(tG,ivec2(2,g),0).w*y*.5:mix(b4.w,c4.w,f));vec3 a=i>0?texelFetch(tG,ivec2(i-1,g),0).xyz:2.*b-c,d=i<18?texelFetch(tG,ivec2(i+2,g),0).xyz:2.*c-b,q2=2.*a-5.*b+4.*c-d,q3=3.*b-a-3.*c+d;p+=w*.5*(2.*b+(c-a)*f+q2*f*f+q3*f*f*f);t+=w*.5*((c-a)+2.*q2*f+3.*q3*f*f);}
// turns v as a is turned to b
vec3 turned(vec3 v,vec3 a,vec3 b){float c=dot(a,b);vec3 k=cross(a,b);return v*c+cross(k,v)+k*dot(k,v)/max(1.+c,.08);}
// what the strand adds to its guides at a way h along
// centimetres beside the guides, o along the strand
vec3 beside(float o){float y=clamp(o,0.,1.)*float(uM-1);int i=min(int(y),uM-2);ivec2 q=ivec2((gl_InstanceID%uCols)*uM+i,gl_InstanceID/uCols);vec4 a=texelFetch(tShape,q,0)*255.,b=texelFetch(tShape,q+ivec2(1,0),0)*255.;return mix((a.xyz-128.)*exp2(a.w*.05),(b.xyz-128.)*exp2(b.w*.05),y-float(i))*(.02/127.)*vec3(uFlip,1,1);}
vec3 tx,rx; // which way the strand's first guide runs now, and ran at rest
uniform highp sampler3D tHead,tWorn;uniform mat4 uParts[2];uniform vec4 uHeadBox,uWornBox;uniform int uSolid;
// What is drawn back tight (uSolid 2) already lies on this head as it was measured.
// Every hair by itself stays outside of head, neck, shoulders, arms and clothes.
vec3 out_of(highp sampler3D f,vec3 u,vec3 e){return normalize(vec3(texture(f,u+vec3(e.x,0,0)).r-texture(f,u-vec3(e.x,0,0)).r,texture(f,u+vec3(0,e.y,0)).r-texture(f,u-vec3(0,e.y,0)).r,texture(f,u+vec3(0,0,e.z)).r-texture(f,u-vec3(0,0,e.z)).r)+1e-7);}
vec3 outside(vec3 q,float room,float on){
{mat3 m=mat3(uParts[0]);vec3 p=transpose(m)*(q-uParts[0][3].xyz),n=vec3(textureSize(tHead,0)),u=((p-uHeadBox.xyz)/uHeadBox.w+.5)/n;if(all(greaterThan(u,.5/n))&&all(lessThan(u,1.-.5/n))){float d=texture(tHead,u).r;if(d<room&&uSolid<2)q+=m*out_of(tHead,u,1./n)*min(room-d,.014)*on*smoothstep(.02,.16,u.y);}}
{mat3 m=mat3(uParts[1]);vec3 p=transpose(m)*(q-uParts[1][3].xyz);vec3 n=vec3(textureSize(tWorn,0)),u=((p-uWornBox.xyz)/uWornBox.w+.5)/n;if(any(lessThan(u,.5/n))||any(greaterThan(u,1.-.5/n)))return q;float d=texture(tWorn,u).r;if(d<room+.003)q+=m*out_of(tWorn,u,1./n)*min(room+.003-d,.014)*on*smoothstep(-.026,-.012,d);}
return q;}
float gather; // where hair is tied its strands come together
vec3 lay(float h,float own,float len,vec3 shift,vec3 t0,vec3 t,vec3 l,vec3 n){
float s=h*len,far=smoothstep(.0,1.,s/(.45*len+1.5)),big=uBind*far*mix(1.,.8,smoothstep(.8,1.,h)),small=uClump*smoothstep(0.,4.,s)*smoothstep(0.,.35,h)*mix(1.,.82,smoothstep(.7,1.,h));
if(uTailFrom>0.){float q=h*19./uTailFrom,k=smoothstep(.55,1.,q)*(1.-.5*smoothstep(1.,1.8,q));small=mix(small,.85,k);big=mix(big,.93,k);}
vec3 p;if(uM>0)p=turned(uTurn*beside(own)*uCm,rx,tx)*gather;else{vec3 o=aO+(aC-aO)*small+(aB-aC)*big,m=normalize(t0*.5-uTurn[1]+n*.4);p=turned(turned(shift+uTurn*o*uCm,t0,m),m,t);}
float a1=aS.y*6.2832,a2=aQ.x*6.2832,run=smoothstep(0.,7.,s)*uDrift*uCm;
if(uDrift>0.)p+=run*(l*(.42*sin(s*.23+a2)+.16*sin(s*.61+a1))+n*(.30*(aQ.y-.35)+.10*sin(s*.47+a1*3.)));
p+=(l*(aS.x*2.-1.)+n*(aS.z*1.4-.6))*uWild*min(s,1.6)*uCm;float cr=smoothstep(.2,2.6,s)*uCm,a=s/uCurlStep*6.2832*(aS.y>.5?1.:-1.)+a1*3.+(aS.x-.5)*.9;if(uCurl>0.)p+=(l*cos(a)+n*sin(a))*uCurl*cr*(.70+.6*fract(aS.y*7.7))*(1.+.25*(aS.z-.5));
float w=s/(uWaveStep*(.85+.3*aQ.y))*6.2832+a2+(aS.y-.5)*1.3;if(uWave>0.)p+=(l*sin(w)+n*.45*cos(w*.83+2.))*uWave*cr*smoothstep(1.,9.,s);
if(uFrizz<=0.)return p;float z=aS.z*aS.z*aS.z,b=s*1.7+aS.x*40.;p+=(l*sin(b)+n*cos(b*1.31+aS.z*20.))*uFrizz*uCm*(.18+2.6*z)*smoothstep(0.,4.,s);p+=(l*sin(s*.55+aS.x*31.)+n*sin(s*.43+aS.z*47.))*uFrizz*uCm*(.7+3.*z)*smoothstep(1.,12.,s);
return p;}
// either side of a parting; before and behind the shoulder
bool apart(uint a,uint b){uint s=a&3u,t=b&3u,f=a&12u,k=b&12u;return s!=t&&s!=2u&&t!=2u||f!=k&&f!=0u&&k!=0u;}
// the first two bends lie close to the root, or a hair would run straight through the round of the head
void main(){ivec4 g=ivec4(aG);uint t0=texelFetch(tTag,ivec2(0,g.x),0).r;vec4 W=aW;for(int e=1;e<4;e++){uint t1=texelFetch(tTag,ivec2(0,g[e]),0).r;if(apart(t0,t1))W[e]=0.;}W/=dot(W,vec4(1));
vec4 r0=texelFetch(tG,ivec2(0,g.x),0),r1=texelFetch(tG,ivec2(0,g.y),0),r2=texelFetch(tG,ivec2(0,g.z),0),r3=texelFetch(tG,ivec2(0,g.w),0),e0=texelFetch(tG,ivec2(1,g.x),0),e1=texelFetch(tG,ivec2(1,g.y),0),e2=texelFetch(tG,ivec2(1,g.z),0),e3=texelFetch(tG,ivec2(1,g.w),0),D=aW-W;
vec3 shift=D.x*r0.xyz+D.y*r1.xyz+D.z*r2.xyz+D.w*r3.xyz;float len=dot(W,vec4(r0.w,r1.w,r2.w,r3.w)),cutAt=dot(W,vec4(e0.w,e1.w,e2.w,e3.w));
if(len*cutAt<.10||uM==0&&aS.w<=0.){gl_Position=vec4(2,2,2,1);return;}
int k=gl_VertexID>>1;float s=float(gl_VertexID&1)*2.-1.,h=k<1?0.:k<2?min(.25/max(len*cutAt,.1),1./float(uK-1)):mix(min(.9/max(len*cutAt,.1),2./float(uK-1)),1.,pow(float(k-2)/float(uK-3),1.+.65*uWarp*smoothstep(10.,34.,len*cutAt))),own=h*cutAt,hh=own*mix(1.,(.45+.55*pow(aS.z,.35))*(.80+.20*aQ.x),uTaper)*(uM>0?aS.w:mix(.30,1.,aS.w)),edge=uM>0?aQ.w:aS.w;
vec3 q=vec3(0),t=vec3(0);float y=hh*19.,high=0.;guide(g.x,W.x,y,q,t,high);tx=normalize(t+1e-7);if(uM>0){int w0=max(0,int(y)-3),w1=min(19,int(y)+4);vec3 rw=vec3(0);for(int e=w0;e<=w1;e++)rw+=texelFetch(tRest,ivec2(e,g.x),0).xyz;rw/=float(w1-w0+1);/* where a tip curls round there is no one way it runs */float near_=max(smoothstep(6.,1.,y),smoothstep(.80,.45,length(rw)));tx=normalize(mix(normalize(texelFetch(tG,ivec2(w1,g.x),0).xyz-texelFetch(tG,ivec2(w0,g.x),0).xyz+1e-7),tx,near_)+1e-7);int i=clamp(int(y),0,18);rx=normalize(uTurn*mix(normalize(rw+1e-7),mix(texelFetch(tRest,ivec2(i,g.x),0).xyz,texelFetch(tRest,ivec2(i+1,g.x),0).xyz,y-float(i)),near_)+1e-7);tx=aS.w<.02?rx:normalize(mix(rx,tx,smoothstep(8.,16.,len))+1e-7);/* a short hair goes with the head */}guide(g.y,W.y,y,q,t,high);guide(g.z,W.z,y,q,t,high);guide(g.w,W.w,y,q,t,high);t=normalize(t+1e-7);
vec3 first=normalize(W.x*(e0.xyz-r0.xyz)+W.y*(e1.xyz-r1.xyz)+W.z*(e2.xyz-r2.xyz)+W.w*(e3.xyz-r3.xyz)+1e-7),up=uTurn[1],out_=q-uMid;out_=normalize(out_-up*min(dot(out_,up),0.));
vec3 rn=uTurn*(aRN*vec3(uFlip,1,1)),n=out_*.8+rn*.2+uTurn[0]*.06;n=normalize(n-t*dot(n,t)+1e-6);vec3 l=cross(t,n);
float sc=hh*len,deep=aQ.z*max(high*.92-.0016,0.),lo=0.,up_=.02;if(uM>0){float e=.5/float(uM-1);lo=min(own,e);up_=min(cutAt-own,e);}
gather=1.;if(uM>0){float kn=dot(aW,vec4(texelFetch(tG,ivec2(2,g.x),0).w,texelFetch(tG,ivec2(2,g.y),0).w,texelFetch(tG,ivec2(2,g.z),0).w,texelFetch(tG,ivec2(2,g.w),0).w));if(kn>0.){float z=(hh-kn)*len;gather=z<0.?mix(.10,1.,smoothstep(0.,7.,-z)):mix(.12,.85,smoothstep(0.,14.,z));}}
vec3 at=lay(hh-lo*aS.w,own-lo,len,shift,first,t,l,n),to=lay(hh+up_*(uM>0?aS.w:1.),own+up_,len,shift,first,t,l,n),d=normalize(t*(lo+up_)*(uM>0?aS.w:1.)*len*uCm+to-at+1e-8);if(uM>0){at=h==0.?at:h==1.?to:(at+to)*.5;deep=0.;}
q+=at-n*deep+rn*(uM>0?.0009*smoothstep(0.,.2,sc)*(1.-smoothstep(2.,5.,sc)):(uWild>0.?.0026*smoothstep(0.,.45,sc):.0010*smoothstep(0.,1.,sc))*(1.-smoothstep(5.,10.,sc)));
float w=uWide*(.72+.56*aS.x)*mix(1.,.30,h*h*h)*mix(.55,1.,smoothstep(0.,.5,sc))*mix(.55,1.,max(edge,smoothstep(1.,4.,sc))),px=uFlat>0.?uPx:uPx*distance(uEyeV,q);vC=clamp(w/(px*max(uFine,.01)),0.,1.);
if(uSolid>0)q=outside(q,.0016+.0040*aS.x+.0030*aQ.x,smoothstep(2.5,8.,sc));
q+=normalize(cross(uEyeV-q,d)+1e-7)*s*.5*max(w,px*uFine*mix(1.,.6,h*h*h)*mix(.45,1.,max(smoothstep(.2,.9,edge),smoothstep(1.,4.,sc))));vP=q;vT=d;vN=n;vI=vec4(h,aS.x,sc,aS.y);vDeep=uM>0?aQ.z*1.7*smoothstep(0.,.25,h):deep/uCm;gl_Position=uVP*vec4(q,1);}`;
export const HAIR_F = HEAD + NOISE + LIGHT + FIBRE + `in vec3 vP,vT,vN;in vec4 vI;in float vC,vDeep;uniform vec3 uRoot,uTip,uStreak,uMid;uniform float uStreaks,uGrey,uDepth,uTilt,uReach;
float thick(vec3 p){vec4 q=uS*vec4(p,1);vec3 s=q.xyz*.5+.5;float g=ign(gl_FragCoord.xy)*6.2832,t=0.;for(int i=0;i<10;i++){float r=sqrt((float(i)+.5)/10.)*.0060/uSpan,a=float(i)*2.39996+g;float d=texture(uShadeZ,s.xy+r*vec2(cos(a),sin(a))).r;t+=clamp((s.z-d)*uDepth-.05,0.,9.);}return t/10.;}
// The white glance of the outer wall is narrow and weak, or brown hair looks like plastic; the coloured one carries the shine.
vec3 strand(vec3 t,vec3 l,vec3 v,vec3 c,float s,float through){float cp,cd,al=radians(-3.5+(s-.5)*5.)+tilt,be=radians(6.5);float a=lobe(t,l,v,al,be*.8,cp,cd)*.25*sqrt(max(.5+.5*cp,0.))*(.0465+.9535*pow(1.-sqrt(max(.5+.5*dot(l,v),0.)),5.));float b=lobe(t,l,v,-1.5*al,be*2.2,cp,cd);vec3 z=pow(c,vec3(.8/max(cd,.1)))*exp(17.*cp-16.78);float d=lobe(t,l,v,-.5*al,be*.6,cp,cd);vec3 tt=pow(c,vec3(.5/max(cd,.1)))*exp(-3.65*cp-3.98);return (vec3(a)*.36*(.35+1.3*s)+b*z*(.4+1.4*s)*.19)*uShine+d*tt*through;}
void main(){vec3 t=normalize(vT),v=normalize(uEye-vP);float near_=clamp(vC*2.2,0.,1.),s0=mix(.5,vI.y,mix(.35,1.,near_)),h=vI.x;float whole=vI.z/max(h,.02),small=uReach>0.?step(dot(uTip,vec3(1)),2.4*dot(uRoot,vec3(1)))*(1.-smoothstep(3.,8.,whole)):0.;/* a short hair, as in front of the ear, is not all root; dyed tips stay where they are */vec3 c=mix(uRoot,uTip,uReach>0.?mix(smoothstep(.15,.85,mix(vI.z/uReach,h,.40*smoothstep(6.,14.,vI.z))),smoothstep(-.2,.95,h),small):smoothstep(.10,.95,h));c=mix(c,uStreak,uStreaks*smoothstep(.45,.75,fract(vI.w*5.3+s0*.3))*smoothstep(.5,4.,vI.z));c*=mix(.74,1.28,s0)*mix(.90,1.10,fract(vI.w*9.1));c=mix(c,mix(c,vec3(.33,.322,.308),.40+.60*smoothstep(.2,.8,uGrey))*mix(.74,1.16,s0)*mix(.78,1.12,fract(vI.w*13.7)),mix(uGrey,step(fract(vI.y*17.3+vI.w*3.1)+.001,uGrey),near_*.5));
vec3 out_=normalize(vP-uMid),fn=normalize(v-t*dot(v,t)),n=normalize(normalize(vN)*.55+out_*.25+fn*.45);float e=thick(vP+uSunD*.0012);float lum=clamp(dot(c,vec3(.4)),0.,1.);vec3 tr=exp(-e*vec3(1.05,1.25,1.45)*(1.1-.7*lum));float oc=ao();oc=mix(oc,1.,.50*smoothstep(.05,.4,lum));if(uReach<0.){tr=mix(tr,vec3(1),.45);oc=mix(oc,1.,.5);}float root=uReach<0.?mix(.72,1.,h):mix(.42,1.,smoothstep(0.,mix(2.2,min(2.2,whole*.6),small),vI.z))*exp(-vDeep*mix(.72,.22,smoothstep(.02,.4,lum)));
tilt=(vI.w-.5)*uTilt+(vI.y-.5)*.10;float st=sqrt(max(1.-pow(dot(uSunD,t),2.),0.)),nl=max(dot(n,uSunD),0.);vec3 q=uSun*tr*(strand(t,uSunD,v,c,s0,.7)*mix(.25,1.,smoothstep(-.1,.5,dot(n,uSunD)))+c/PI*st*(.30+1.0*nl));q+=uSun*pow(max(c,1e-4),vec3(.8))*mix(vec3(.02),tr,.7)*.05*st;q+=uSun*c*(.012+.11*lum)*exp(-e*.45*(1.2-lum))*(.6+.4*st);
float back=smoothstep(-.35,.35,dot(out_,uRimD));vec3 b=strand(t,uRimD,v,c,s0,1.)*mix(.34,.62,smoothstep(.02,.3,lum))+c/PI*sqrt(max(1.-pow(dot(uRimD,t),2.),0.))*.35;q+=uRim*b*back;
vec3 rf=reflect(-v,fn);q+=root*oc*(c*ambient(n)*.95+c*ambient(out_)*.28+c*ambient(vec3(0,1,0))*.40*smoothstep(.05,.4,lum)+around(normalize(mix(rf,out_,.25)),.42)*(.006+.12*c)*smoothstep(-.3,.4,dot(out_,v)+.2)*uShine);
oS=vec4(q,1);oD=vec4(0);oC=vec4(0,0,0,1);}`;
