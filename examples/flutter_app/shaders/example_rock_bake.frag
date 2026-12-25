// The boulders of the Virtual Texture example, laid out by texture coordinates
// from 0 to 1 instead of by world position.

#include <noise.glsl>
#include <virtual_texture_bake.glsl>

out vec4 frag_color;

void main() {
  highp vec2 uv = VirtualTexturePosition() * vec2(8.0, 4.0);
  int octaves = int(
      clamp(log2(0.2 / max(VirtualTextureTexelSize() * 8.0, 1e-6)), 1.0, 6.0));
  float grain = 0.5 + 0.5 * NoiseFbm2(uv * 5.0, 21, octaves, 2.0, 0.6);
  float moss = smoothstep(0.5, 0.65, 0.5 + 0.5 * NoiseFbm2(uv, 5, octaves, 2.0, 0.5));
  vec3 color = mix(vec3(0.16, 0.15, 0.14), vec3(0.46, 0.44, 0.40), grain);
  color = mix(color, vec3(0.13, 0.20, 0.05) * (0.5 + grain), moss);
  frag_color = vec4(sqrt(color), 1.0);
}
