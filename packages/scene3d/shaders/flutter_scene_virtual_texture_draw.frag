// The default shader of a VirtualTextureDraw: one texture per layer, all cut
// by the alpha of the first.
precision highp float;

#define FLUTTER_SCENE_VIRTUAL_TEXTURE_DRAW
#include <virtual_texture_bake.glsl>

uniform sampler2D layer_texture;
uniform sampler2D coverage_texture;

out vec4 frag_color;

void main() {
  vec2 uv = VirtualTextureDrawUv();
  vec4 tint = VirtualTextureDrawColor();
  float coverage = texture(coverage_texture, uv).a * tint.a;
  vec3 value = texture(layer_texture, uv).rgb;
  // Only the first layer is a color. The rest hold values such as normals.
  if (VirtualTextureLayer() == 0) value *= tint.rgb;
  frag_color = vec4(value * coverage, coverage);
}
