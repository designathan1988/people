// Shader text shared by the painter and the scene.
export const HEAD = `#version 300 es
precision highp float;precision highp int;precision highp sampler2D;precision highp sampler2DShadow;
const float PI=3.14159265;
`;
export const NOISE = `
uvec3 pcg(uvec3 v){v=v*1664525u+1013904223u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;v^=v>>16u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;return v;}
vec3 hash(ivec3 c){return vec3(pcg(uvec3(c+ivec3(40000))))/4294967295.;}
float vnoise(vec3 p){ivec3 i=ivec3(floor(p));vec3 f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);float r=0.;for(int k=0;k<8;k++){ivec3 o=ivec3(k&1,(k>>1)&1,k>>2);vec3 w=mix(1.-u,u,vec3(o));r+=w.x*w.y*w.z*hash(i+o).x;}return r;}
float fbm(vec3 p,int n){float s=0.,a=.5;for(int i=0;i<n;i++){s+=a*(vnoise(p)-.5);p=p*2.03+17.1;a*=.5;}return s;}
vec3 worley(vec3 p){ivec3 i=ivec3(floor(p));vec3 f=fract(p);float a=9.,b=9.,id=0.;for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){ivec3 o=ivec3(x,y,z);vec3 r=hash(i+o);float d=distance(vec3(o)+r*.86+.07,f);if(d<a){b=a;a=d;id=r.y;}else if(d<b)b=d;}return vec3(a,b,id);}
`;
export const SCREEN_V = HEAD + `out vec2 u;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);u=p;gl_Position=vec4(p*2.-1.,0,1);}`;
