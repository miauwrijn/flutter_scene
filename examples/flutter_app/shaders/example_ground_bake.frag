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

// Octaves of detail starting at `size` world units that this texel can hold.
int Octaves(float size) {
  return int(clamp(log2(size / (2.0 * VirtualTextureTexelSize())), 1.0, 5.0));
}

float PathDistance(highp vec2 p) {
  return abs(p.y - 5.0 * sin(p.x * 0.08) - 1.5 * sin(p.x * 0.23));
}

// 0 on the path, 1 on the grass, with a ragged edge.
float Grass(highp vec2 p) {
  float edge = PathDistance(p) + 0.5 * NoiseFbm2(p, 11, Octaves(1.0), 2.0, 0.5);
  return smoothstep(-0.25, 0.25, edge - ground.path_width);
}

float StoneHeight(highp vec2 p) {
  if (VirtualTextureTexelSize() > 0.08) return 0.0;
  float d = NoiseCellular2(p * 3.0, 5, kNoiseCellularEuclidean,
                           kNoiseCellularDistance, 1.0);
  return ground.stones * smoothstep(-0.55, -0.95, d);
}

float Height(highp vec2 p) {
  float grass = Grass(p);
  float turf = 0.05 * NoiseFbm2(p * 6.0, 3, Octaves(0.16), 2.0, 0.6);
  return grass * (0.06 + turf) + (1.0 - grass) * 0.09 * StoneHeight(p);
}

void main() {
  highp vec2 p = VirtualTexturePosition();
  if (VirtualTextureLayer() == 0) {
    float grass = Grass(p);
    float patches = 0.5 + 0.5 * NoiseFbm2(p * 0.15, 7, 3, 2.0, 0.5);
    float blades = 0.5 + 0.5 * NoiseFbm2(p * 9.0, 9, Octaves(0.11), 2.0, 0.6);
    vec3 turf = mix(vec3(0.07, 0.15, 0.03), vec3(0.22, 0.26, 0.07), patches) *
                (0.55 + 0.9 * blades);
    vec3 soil = mix(vec3(0.24, 0.16, 0.09), vec3(0.34, 0.25, 0.16), blades);
    vec3 color =
        mix(mix(soil, vec3(0.42, 0.40, 0.37), StoneHeight(p)), turf, grass);
    // Eight bits a channel, so stored gamma encoded.
    frag_color = vec4(sqrt(color), 1.0);
  } else {
    // Finite differences a texel apart.
    highp float e = max(VirtualTextureTexelSize(), 0.004);
    float h = Height(p);
    vec2 slope =
        vec2(Height(p + vec2(e, 0.0)) - h, Height(p + vec2(0.0, e)) - h) / e;
    vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));
    float roughness = mix(0.75, 0.95, Grass(p));
    frag_color = vec4(n.xz * 0.5 + 0.5, roughness, 1.0);
  }
}
