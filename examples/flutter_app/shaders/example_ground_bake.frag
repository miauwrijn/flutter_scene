// The ground of the Virtual Texture example, computed once per cache texel.
// Too much noise to run in every pixel of every frame, which is the point.

#include <noise.glsl>
#include <virtual_texture_bake.glsl>

uniform GroundInfo {
  float path_width;
  float stones;
}
ground;

out vec4 frag_color;

// Five octaves of noise from `size` world units down, around 0. Each fades out
// as texels grow past it, so every level is the finer one averaged.
float Detail(highp vec2 p, int seed, float size, float gain) {
  float sum = 0.0;
  float amplitude = (1.0 - gain) / (1.0 - pow(gain, 5.0));
  for (int i = 0; i < 5; i++) {
    float left = VirtualTextureDetail(size);
    if (left <= 0.0) break;
    sum += amplitude * left * NoiseSimplex2(p / size, seed + i);
    amplitude *= gain;
    size *= 0.5;
  }
  return sum;
}

float PathCenter(float x) { return 5.0 * sin(x * 0.08) + 1.5 * sin(x * 0.23); }

// 0 on the path, 1 on the grass, with a ragged edge. A texel wider than the path
// holds the share of it that is grass.
float Grass(highp vec2 p) {
  float across = p.y - PathCenter(p.x);
  float width = ground.path_width - 0.5 * Detail(p, 11, 1.0, 0.5);
  float soft = 0.25 + 0.5 * VirtualTextureTexelSize();
  return 1.0 - smoothstep(-soft, soft, width - across) -
         smoothstep(-soft, soft, width + across) + 1.0;
}

// Pebbles three to a unit, which cover a fifth of the path on average.
float StoneHeight(highp vec2 p) {
  float d = NoiseCellular2(p * 3.0, 5, kNoiseCellularEuclidean,
                           kNoiseCellularDistance, 1.0);
  return ground.stones * mix(0.205, smoothstep(-0.55, -0.95, d),
                             VirtualTextureDetail(1.0 / 3.0));
}

float Height(highp vec2 p) {
  float grass = Grass(p);
  float turf = 0.05 * Detail(p, 3, 1.0 / 6.0, 0.6);
  return grass * (0.06 + turf) + (1.0 - grass) * 0.09 * StoneHeight(p);
}

void main() {
  highp vec2 p = VirtualTexturePosition();
  if (VirtualTextureLayer() == 0) {
    float grass = Grass(p);
    float patches = 0.5 + 0.5 * Detail(p, 7, 1.0 / 0.15, 0.5);
    float blades = 0.5 + 0.5 * Detail(p, 9, 1.0 / 9.0, 0.6);
    vec3 turf = mix(vec3(0.07, 0.15, 0.03), vec3(0.22, 0.26, 0.07), patches) *
                (0.55 + 0.9 * blades);
    vec3 soil = mix(vec3(0.24, 0.16, 0.09), vec3(0.34, 0.25, 0.16), blades);
    vec3 color =
        mix(mix(soil, vec3(0.42, 0.40, 0.37), StoneHeight(p)), turf, grass);
    // Eight bits a channel, so stored gamma encoded.
    frag_color = vec4(sqrt(color), 1.0);
  } else {
    // Differences across the texel and centered on it. One-sided ones would
    // move the bumps by half a texel, by another distance on every level.
    highp float e = max(VirtualTextureTexelSize(), 0.004);
    highp vec2 half_step = vec2(0.5 * e, 0.0);
    vec2 slope =
        vec2(Height(p + half_step.xy) - Height(p - half_step.xy),
             Height(p + half_step.yx) - Height(p - half_step.yx)) / e;
    vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));
    float roughness = mix(0.75, 0.95, Grass(p));
    // Alpha is the height, from 0 to 0.16.
    frag_color = vec4(n.xz * 0.5 + 0.5, roughness,
                      clamp(Height(p) / 0.16, 0.0, 1.0));
  }
}
