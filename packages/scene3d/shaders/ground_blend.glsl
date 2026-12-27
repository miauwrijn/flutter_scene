// Blends the foot of a surface into uneven ground, for a material that knows
// the ground's height map. See "Blending into the ground" in doc/materials.md.
#ifndef FLUTTER_SCENE_GROUND_BLEND_GLSL
#define FLUTTER_SCENE_GROUND_BLEND_GLSL

struct Ground {
  highp float height;
  vec3 normal;
};

// Reads the ground at world position p. The first channel of heights holds its
// height in world units at the corners of a grid. area is (the world x and z of
// the first corner, 1 / the size along x and z).
Ground ReadGround(highp sampler2D heights, highp vec4 area, highp vec2 p) {
  highp vec2 cells = vec2(textureSize(heights, 0) - 1);
  highp vec2 at = clamp((p - area.xy) * area.zw, 0.0, 1.0) * cells;
  // Blended here, since a float texture may not support filtering.
  highp vec2 corner = min(floor(at), cells - 1.0);
  highp vec2 between = at - corner;
  ivec2 texel = ivec2(corner);
  highp float a = texelFetch(heights, texel, 0).r;
  highp float b = texelFetch(heights, texel + ivec2(1, 0), 0).r;
  highp float c = texelFetch(heights, texel + ivec2(0, 1), 0).r;
  highp float d = texelFetch(heights, texel + ivec2(1, 1), 0).r;
  Ground ground;
  ground.height =
      mix(mix(a, b, between.x), mix(c, d, between.x), between.y);
  highp vec2 slope = vec2(mix(b - a, d - c, between.y),
                          mix(c - a, d - b, between.x)) * cells * area.zw;
  ground.normal = normalize(vec3(-slope.x, 1.0, -slope.y));
  return ground;
}

// Puts a normal map's tangent space normal, whose y points up, on the ground.
vec3 GroundDetailNormal(vec3 normal, vec3 detail) {
  return normalize(
      vec3(normal.x + detail.x, normal.y * detail.y, normal.z + detail.z));
}

// How much of the ground shows on a surface this far above it, from 1 where
// they meet to 0 at blend_height.
float GroundBlendAmount(float above, float blend_height) {
  float amount = 1.0 - smoothstep(0.0, max(blend_height, 1e-4), above);
  return amount * amount;
}

#endif  // FLUTTER_SCENE_GROUND_BLEND_GLSL
