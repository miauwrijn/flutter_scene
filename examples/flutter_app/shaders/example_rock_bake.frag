// The boulders of the Virtual Texture example, laid out by texture coordinates
// from 0 to 1 instead of by world position.

#include <noise.glsl>
#include <virtual_texture_bake.glsl>

out vec4 frag_color;

// Six octaves of noise from `size` down, around 0. Each fades out as texels grow
// past it, so every level is the finer one averaged.
float Detail(highp vec2 p, int seed, float size, float gain) {
  float sum = 0.0;
  float amplitude = (1.0 - gain) / (1.0 - pow(gain, 6.0));
  for (int i = 0; i < 6; i++) {
    float left = VirtualTextureDetail(size / 8.0);
    if (left <= 0.0) break;
    sum += amplitude * left * NoiseSimplex2(p / size, seed + i);
    amplitude *= gain;
    size *= 0.5;
  }
  return sum;
}

void main() {
  highp vec2 uv = VirtualTexturePosition() * vec2(8.0, 4.0);
  float grain = 0.5 + 0.5 * Detail(uv, 21, 0.2, 0.6);
  float moss = smoothstep(0.5, 0.65, 0.5 + 0.5 * Detail(uv, 5, 1.0, 0.5));
  vec3 color = mix(vec3(0.16, 0.15, 0.14), vec3(0.46, 0.44, 0.40), grain);
  color = mix(color, vec3(0.13, 0.20, 0.05) * (0.5 + grain), moss);
  frag_color = vec4(sqrt(color), 1.0);
}
