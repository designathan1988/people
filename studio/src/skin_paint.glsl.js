// Paints the skin once, over the flat drawing of face and body. Places are in the scan's own centimetres, the same on every person,
// so face and neck speak of the same pores where they meet. Tone is left out: what is painted is how much melanin and blood each place
// has against the person's own, how rough it is, and its relief. `uOld` paints the second set, the aged and weathered one.
import { HEAD, NOISE } from './noise.glsl.js';
export const PAINT_V = HEAD + `layout(location=0) in vec3 aP;layout(location=1) in vec2 aU;layout(location=2) in vec3 aN;layout(location=3) in vec2 aS;uniform vec4 uBox;out vec3 P,N;out vec2 U,S;void main(){P=aP;N=aN;U=aU;S=aS;gl_Position=vec4(((aU-uBox.xy)/uBox.zw)*2.-1.,0,1);}`;
export const PAINT_F = HEAD + NOISE + `
in vec3 P,N;in vec2 U,S;layout(location=0) out vec4 oA;layout(location=1) out vec4 oH;layout(location=2) out vec4 oB;
uniform float uOld;uniform int uBody;uniform sampler2D tNails;
float blob(vec3 c,vec3 r){vec3 d=(P-c)/r;return exp(-dot(d,d));}
float pair(vec3 c,vec3 r){vec3 d=(vec3(abs(P.x),P.yz)-c)/r;return exp(-dot(d,d));}
float line(float y,float w){return exp(-y*y/(w*w));}
float hairline(float a){return 10.3-3.6*smoothstep(36.,62.,a)-5.6*smoothstep(53.,78.,a);}
void main(){
vec3 A=vec3(abs(P.x),P.yz);float mmx=max(length(dFdx(P))*10.,1e-4),mmy=max(length(dFdy(P))*10.,1e-4);
float isBody=float(uBody);float isFace=(1.-isBody)*step(U.x,.8)*step(.2,U.y);
// Places of the face. On the body they are all zero, and near the neck they fade out before the seam.
float f=1.-isBody;
float nose=f*blob(vec3(0,.2,12.2),vec3(1.55,1.9,1.7)),tip=f*blob(vec3(0,.25,13.),vec3(1.1,1.1,1.2)),wing=f*pair(vec3(1.35,-.3,11.4),vec3(.55,.8,.8)),cheek=f*pair(vec3(4.5,.0,9.),vec3(2.3,2.0,2.6)),brow=f*smoothstep(4.8,7.,P.y)*smoothstep(1.,5.,P.z),chin=f*blob(vec3(0,-6.4,10.9),vec3(1.9,1.5,2.));
float ear=f*smoothstep(7.5,8.1,A.x)*smoothstep(-3.,-1.8,P.y)*smoothstep(5.8,4.8,P.y),lid=f*pair(vec3(3.1,3.75,9.8),vec3(2.,1.05,1.6)),bag=f*pair(vec3(2.9,2.35,9.9),vec3(1.75,.75,1.4));
float neck=smoothstep(-7.5,-9.,P.y)*(1.-chin);
// Lips, from the rings of the drawing.
vec2 fu=(U-vec2(0.,.2))/.8;vec2 q=vec2(fu.x-.5,fu.y-.4345);float ax=min(abs(q.x)/.1085,1.),ed=pow(1.-pow(ax,3.2),.62),top=.0805+.0035*exp(-pow((abs(q.x)-.016)/.010,2.))-.0045*exp(-pow(q.x/.007,2.));
float rl=ax<1.?abs(q.y)/max((q.y>0.?top:.0805)*ed,1e-5):9.;float lip=isFace*smoothstep(1.035,.93,rl+fbm(P*9.,3)*.05);float lipEdge=isFace*smoothstep(1.14,1.02,rl)*smoothstep(.93,1.02,rl);
// Places of the body: far from the neck, in the same centimetres. Hands hang at the sides, the palm looks down and in.
float hand=0.,palm=0.,knuckle=0.,nail=0.;if(uBody==1){hand=smoothstep(41.,45.,A.x);vec3 inw=normalize(vec3(-sign(P.x)*.72,-.55,-.28));palm=hand*smoothstep(-.05,.55,dot(N,inw));nail=smoothstep(.35,.65,texture(tNails,U).r)*step(U.y,.25);}
// Relief, in millimetres.
vec3 g=vec3(1.,mix(1.,1.7,max(brow,neck)),1.);vec3 w=P*10.+vec3(vnoise(P*7.),vnoise(P*7.+9.),vnoise(P*7.+21.))*.9;
vec3 g1=worley(w*g*1.25),g2=worley(w*g*2.7+31.);float net=smoothstep(0.,.34,g1.y-g1.x)*.62+smoothstep(0.,.30,g2.y-g2.x)*.38;
float h=net*(.017+.012*cheek+.012*brow+.012*neck+.020*isBody*smoothstep(-14.,-22.,P.y)+.022*uOld)*(1.-lip);
vec3 v1=worley(P*10.*mix(.92,.78,nose)+7.);float ra=mix(.12,.215,max(nose,.75*cheek))*(.55+.9*v1.z)*(.85+.45*uOld);
float pore=smoothstep(ra,ra*.25,v1.x)*step(.22,v1.z)*(1.-lip)*(1.-lid)*(1.-.75*neck)*(1.-ear)*(1.-.8*isBody);h-=pore*(.042+.050*max(nose,cheek))*(.85+.55*uOld);
h+=fbm(P*3.1,4)*.045+fbm(P*11.,3)*.040;
// Fine lines: forehead, crow's feet, nose to mouth, under the eyes, between the brows, neck.
float t1=P.y+.22*sin(P.x*1.1+1.7)+.10*sin(P.x*2.9),wr=0.;for(int i=0;i<4;i++){float y0=6.3+float(i)*.78+.12*sin(float(i)*7.+1.3);wr+=line(t1-y0+(vnoise(vec3(P.x*2.,float(i),4.))-.5)*.18,.055+.03*uOld)*(.6+.8*vnoise(vec3(P.x*.7,float(i)*3.,9.)));}wr*=brow*smoothstep(4.6,2.,A.x);
float an=atan(P.y-3.35,A.x-4.35),pe=f*smoothstep(4.45,5.,A.x)*smoothstep(6.5,5.3,A.x)*smoothstep(1.4,.5,abs(P.y-3.35))*smoothstep(5.,8.,P.z);wr+=1.2*pe*pow(.5+.5*sin(an*17.+vnoise(P*3.)*3.),5.);
float fold=A.x-(1.75+(-.2-P.y)*.36+.035*pow(max(-P.y,0.),2.));wr+=f*1.7*line(fold,.10)*smoothstep(.35,-.4,P.y)*smoothstep(-3.6,-2.2,P.y)*step(8.,P.z)*mix(.35,1.,uOld);
wr+=bag*pow(.5+.5*sin((P.y-.35*A.x*.3)*13.+vnoise(P*4.)*4.),4.)*.55;wr+=f*line(A.x-.62-.05*(P.y-5.),.07)*smoothstep(3.9,4.6,P.y)*smoothstep(6.6,5.6,P.y)*step(8.,P.z)*mix(.2,1.1,uOld);
float upl=f*isFace*smoothstep(1.7,1.15,rl)*smoothstep(1.,1.12,rl)*pow(.5+.5*sin(q.x*900.+vnoise(P*5.)*4.),3.);wr+=upl*uOld*.12;
wr+=uOld*.55*f*cheek*pow(vnoise(vec3(P.x*2.2+P.y*1.1,P.y*.7-P.x*.4,P.z)*1.6),5.)*2.;
h-=wr*(.018+.30*uOld)*(1.-lip);
float ring=pow(.5+.5*sin(P.y*3.2+fbm(P*.8,2)*5.),14.)*smoothstep(-7.5,-9.,P.y)*smoothstep(-20.,-13.,P.y);h-=ring*(.03+.24*uOld);
float vin=vnoise(vec3(q.x*760.+sin(q.y*90.)*1.2,q.y*34.,3.))*.6+vnoise(vec3(q.x*1700.,q.y*80.,8.))*.4;h+=lip*((pow(vin,1.6)-.4)*mix(.15,.22,uOld)*smoothstep(1.1,.55,rl)-.02)+lipEdge*.05;
// Hands: lines across the knuckles and the creases of the palm; nails stand a little proud.
if(uBody==1){float cr=pow(.5+.5*sin(dot(P,vec3(.35*sign(P.x),-.8,.45))*9.+fbm(P*2.,2)*4.),6.)*hand*(1.-palm);h-=cr*(.05+.10*uOld)*(1.-nail);h-=palm*pow(1.-abs(vnoise(P*1.3+3.)*2.-1.),12.)*.22;h=mix(h,.12+.01*sin(P.x*60.),nail);knuckle=hand*(1.-palm)*vnoise(P*.9);}
// Melanin and blood against the person's own.
float mel=1.+.10*brow+.12*fbm(P*1.4,4)+.18*fbm(P*5.,4)-.06*cheek-.05*lid;
float blood=.82+.48*cheek*(.8+.8*vnoise(P*2.3))+.52*tip+.55*wing+.50*ear+.28*chin+.32*lid+.55*fbm(P*4.3,4)+.35*fbm(P*17.,3);
float shade=line(fold,.35)*smoothstep(.2,-.6,P.y)*smoothstep(-4.,-2.4,P.y)*f;blood+=.18*shade;mel+=.10*shade;mel+=bag*.16;blood+=bag*.24;
float cav=smoothstep(.55,.15,net);mel+=.05*cav;blood+=.14*pore+.07*cav;
float nostril=isFace*smoothstep(1.25,.75,length((P*vec3(sign(P.x),1,1)-vec3(.72,-.05,10.7))/vec3(.62,P.y>-.05?1.18:.80,1.05)));blood+=nostril*.7;mel+=nostril*1.6;
// Age spots and small broken veins on the second set.
vec3 sp=worley(P*.9+5.);float spot=smoothstep(.34,.18,sp.x+.10*fbm(P*6.,3))*step(.62,sp.z);mel+=uOld*spot*.55*max(max(cheek,brow),max(hand,.35));mel+=uOld*.30*fbm(P*2.2+8.,4);blood+=uOld*(max(cheek,nose)*smoothstep(.06,.0,abs(vnoise(P*6.+fbm(P*9.,2)*2.)-.5))*.5);
if(uBody==1){mel=mix(mel,.42+.12*vnoise(P*2.),palm);blood+=palm*.55+knuckle*.45;float ve=smoothstep(.05,.0,abs(vnoise(P*.55+vec3(0,fbm(P*.9,2)*1.6,0))-.5))*hand*(1.-palm);h+=ve*.10*(.4+uOld);mel+=ve*.05;mel=mix(mel,.40,nail);blood=mix(blood,1.1,nail);}
float rough=.565-.095*nose-.05*brow-.05*chin+.06*cheek+.06*neck+.08*(1.-net)+.10*pore+.10*fbm(P*6.,3)+.05*uOld+.05*isBody*smoothstep(-14.,-24.,P.y);rough=mix(rough,.37+.12*vin,lip);rough-=.10*wing;rough=mix(rough,.26,nail);
float cavity=(1.-nostril)*(1.-pore*.45-cav*.12-min(wr,1.)*mix(.10,.32,uOld)*(1.-lip));
oA=vec4(mel*.5,blood/3.,clamp(rough,.12,.95),1);oH=vec4(h,mmx,mmy,cavity);
// Second drawing: lips, freckles by order of appearance, the shaved beard, the roots under the hair.
vec3 vs=worley(P*3.7);float reg=max(cheek,max(nose,.55*brow))+.10+.25*isBody*smoothstep(-14.,-20.,P.y);vec3 vt=worley(P*6.9+17.);float fj=.07*fbm(P*30.,2),fr=max(smoothstep(.36,.16,vs.x+fj)*(1.-.75*vs.z),smoothstep(.38,.14,vt.x+fj)*(1.-.8*vt.z)*.9)*clamp(reg*1.5,0.,1.);
float ne=.35*sin(P.x*2.3+1.1*sin(P.y*1.9))+.30*sin(P.z*3.1+P.y*2.2+1.7)+.20*sin(P.x*6.1-P.y*5.3+P.z*4.7);
// where a beard grows: the same fields as in generator/build_beard.py
float bl=-2.7+5.7*exp(-max(P.z-2.3,0.)/2.5),bc=smoothstep(bl+.9,bl-1.,P.y+.30*ne);bc*=.55+.45*smoothstep(bl,bl-2.4,P.y+.3*ne);float be=1.35+.95*smoothstep(-3.6,-1.2,P.y);bc*=smoothstep(be-.3,be+1.,P.z+.25*ne);bc=max(bc,.60*smoothstep(1.,1.8,P.z)*smoothstep(4.1,2.8,P.z+.3*ne)*smoothstep(4.,2.4,P.y+.3*ne)*smoothstep(-2.6,-.8,P.y));float bt=-9.2+3.1*smoothstep(5.4,1.4,P.z);bc*=smoothstep(bt-1.3,bt+1.6,P.y+.25*ne);
bc*=1.-.8*exp(-pow((A.x-1.75)/.62,2.)-pow((P.y+4.75)/.5,2.))*smoothstep(8.,10.,P.z);float bo=1.45+1.75*pow(clamp((-1.2-P.y)/2.2,0.,1.),.8),bm=smoothstep(-1.05,-1.45,P.y+.10*ne)*smoothstep(bo+.30,bo-.45,A.x+.15*ne)*smoothstep(-3.9,-3.2,P.y)*smoothstep(8.6,9.6,P.z);
float jaw=clamp(max(bc,bm)*(1.-lip)*f*isFace,0.,1.);vec3 vb=worley(P*10.*1.05+53.);float stub=smoothstep(.20,.08,vb.x)*step(.22,vb.z);
// the same line as line_height() in generator/build_hair.py and line() in generator/groom.py; told so that skinColour's step gives back what is meant here
float axc=A.x,turned=degrees(atan(axc,max(P.z,.01))),back=smoothstep(-1.5,-4.5,P.z),low=1.9-4.3*back-.4*smoothstep(4.,0.,axc)*back,un=P.x*1.3+P.z*.9-P.y*.7;
float hy=hairline(turned),hs=(hairline(turned+1.)-hairline(turned-1.))/.30,hd=(P.y-hy)/sqrt(1.+hs*hs)+.16*sin(un*.83+1.1)*sin(un*.31+4.)+.10*sin(un*2.7+3.*sin(un*.71));
float scalp=P.z>0.?smoothstep(-.05,1.8,hd+.25*fbm(P*3.,3)):smoothstep(low-.4,low+2.3,P.y+.35*fbm(P*3.,3));/* hairs stand singly at the line, close together a good centimetre behind it */scalp*=(1.-ear*smoothstep(4.8,3.9,P.y))*f*smoothstep(.75,1.15,length((vec2(abs(U.x-.4)-.341,U.y-.690))/vec2(.023,.038)));/* no hair in the bowl of the ear */vec3 vr=worley(P*10.*1.3+91.);
oB=vec4(uBody==1?nail:lip,fr,jaw*(.32+.68*stub),scalp>.98?1.:scalp<.004?0.:.06+.54*(.5-sin(asin(1.-2.*scalp*mix(.55+.45*smoothstep(.34,.12,vr.x),1.,scalp))/3.)));}`;
// Heights become normals; colours run on past the edge of each island.
export const BAKE_F = HEAD + `in vec2 u;layout(location=0) out vec4 oA;layout(location=1) out vec4 oN;layout(location=2) out vec4 oB;uniform sampler2D tH,tA,tB;uniform ivec2 uSize;
void main(){ivec2 p=ivec2(gl_FragCoord.xy),z=p,m=uSize-1;if(texelFetch(tA,p,0).a<.5){float hit=0.;for(int r=1;r<26&&hit<.5;r+=(r<8?1:3))for(int k=0;k<16;k++){float a=float(k)*.3927;ivec2 q=clamp(p+ivec2(round(vec2(cos(a),sin(a))*float(r))),ivec2(0),m);if(texelFetch(tA,q,0).a>.5){z=q;hit=1.;break;}}}
vec4 c=texelFetch(tA,z,0),h=texelFetch(tH,z,0);
#define H(o) (texelFetch(tA,clamp(z+o,ivec2(0),m),0).a>.5?texelFetch(tH,clamp(z+o,ivec2(0),m),0).x:h.x)
float gx=(H(ivec2(1,0))-H(ivec2(-1,0)))/(2.*max(h.y,.004)),gy=(H(ivec2(0,1))-H(ivec2(0,-1)))/(2.*max(h.z,.004));vec3 n=normalize(vec3(-gx,-gy,1));if(c.a<.5){c=vec4(.5,.3,.55,1);n=vec3(0,0,1);h.w=1.;}
oA=c;oN=vec4(n.xy*.5+.5,h.w,1);oB=texelFetch(tB,z,0);}`;
