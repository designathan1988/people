shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx, skip_vertex_transform, blend_mix, depth_draw_never;
// A beard lets the skin be seen: its hairs are drawn as sheer as they are fine. A head of hair is not, there one hair lies on the next.
#define SHEER
#include "people_hair_strands.gdshaderinc"
