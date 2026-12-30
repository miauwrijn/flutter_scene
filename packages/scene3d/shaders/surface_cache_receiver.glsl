// The lit shader's read of the surface cache, which the engine resolves for
// each view at reduced resolution (flutter_scene_surface_cache_resolve.comp).
//
// Requires the `irradiance_field` sampler, and the FragInfo block unless
// SURFACE_CACHE_NO_FRAG_INFO is defined. In this mode gi_atlas.y is negative,
// gi_counts.xy is the reduced resolution, and gi_grid.w the intensity.

struct SurfaceCacheLight {
  // The irradiance over pi for a normal n is x + dot(yzw, n).
  highp vec4 red;
  highp vec4 green;
  highp vec4 blue;
  // How much of this light to take, and the rest from the environment. 0 where
  // the cache has none.
  float coverage;
};

// Geometry-aware bilinear upsampling. Texels are weighted by how well their
// depth matches the plane of this surface, predicted from [view_depth] and its
// screen derivative [depth_slope]. A surface that is not in the depth prepass
// uses the light of what is behind it.
SurfaceCacheLight SampleSurfaceCacheAt(highp vec2 inverse_resolution,
                                       ivec2 size, bool orthographic,
                                       highp float intensity,
                                       highp float view_depth,
                                       highp vec2 depth_slope) {
  highp vec2 position =
      gl_FragCoord.xy * inverse_resolution * vec2(size) - 0.5;
  highp vec2 base = floor(position);
  highp vec2 fraction = position - base;
  highp vec2 pixels_per_texel = 1.0 / (vec2(size) * inverse_resolution);
  highp float inverse_depth = 1.0 / max(view_depth, 1e-6);
  highp vec2 inverse_slope = -depth_slope * inverse_depth * inverse_depth;
  highp float tolerance = 0.02 * abs(view_depth) +
                          0.5 * (abs(depth_slope.x) + abs(depth_slope.y)) +
                          1e-4;
  highp vec4 texels[4];
  highp vec4 weights = vec4(0.0);
  for (int i = 0; i < 4; i++) {
    ivec2 corner = ivec2(i - (i / 2) * 2, i / 2);
    ivec2 coord = clamp(ivec2(base) + corner, ivec2(0), size - ivec2(1));
    texels[i] = texelFetch(irradiance_field, coord + ivec2(0, 2), 0);
    highp vec2 offset = (vec2(coord) - position) * pixels_per_texel;
    highp float expected =
        orthographic
            ? view_depth + dot(depth_slope, offset)
            : 1.0 / max(inverse_depth + dot(inverse_slope, offset), 1e-12);
    highp float delta = abs(texels[i].a - expected);
    vec2 bilinear = mix(1.0 - fraction, fraction, vec2(corner));
    float weight = bilinear.x * bilinear.y *
                       clamp(1.0 - delta / tolerance, 0.0, 1.0) +
                   1e-4;
    weights[i] = texels[i].a > 0.0 ? weight : 0.0;
  }
  highp float weight_sum = dot(weights, vec4(1.0));
  weights /= max(weight_sum, 1e-6);
  SurfaceCacheLight light;
  light.red = vec4(0.0);
  light.green = vec4(0.0);
  light.blue = vec4(0.0);
  light.coverage = 0.0;
  highp float read = 0.0;
  for (int i = 0; i < 4; i++) {
    // Skips texels from another surface, which saves three reads each.
    if (weights[i] < 0.01) continue;
    ivec2 corner = ivec2(i - (i / 2) * 2, i / 2);
    ivec2 coord = clamp(ivec2(base) + corner, ivec2(0), size - ivec2(1));
    highp vec4 any = texels[i];
    highp vec4 red =
        texelFetch(irradiance_field, coord + ivec2(size.x, 2), 0);
    highp vec3 green =
        texelFetch(irradiance_field, coord + ivec2(0, 2 + size.y), 0).rgb;
    highp vec3 blue =
        texelFetch(irradiance_field, coord + ivec2(size.x, 2 + size.y), 0).rgb;
    light.red += vec4(any.r, red.rgb) * weights[i];
    light.coverage += red.a * weights[i];
    read += weights[i];
    light.green += vec4(any.g, green) * weights[i];
    light.blue += vec4(any.b, blue) * weights[i];
  }
  light.red *= intensity;
  light.green *= intensity;
  light.blue *= intensity;
  light.coverage /= max(read, 1e-6);
  return light;
}

// The irradiance over pi for [normal].
highp vec3 EvaluateSurfaceCache(SurfaceCacheLight light, highp vec3 normal) {
  highp vec4 q = vec4(1.0, normal);
  return max(vec3(dot(light.red, q), dot(light.green, q), dot(light.blue, q)),
             vec3(0.0));
}

// How much of the environment's reflection reaches a surface, by how its light
// compares to [sky], what the open environment would give for the same normal.
// Without it a closed room reflects the sky.
vec3 SurfaceCacheReflectionScale(highp vec3 irradiance, highp vec3 sky) {
  return vec3(clamp(irradiance / max(sky, vec3(1e-6)), 0.0, 1.0));
}

#ifndef SURFACE_CACHE_NO_FRAG_INFO
bool IndirectLightIsSurfaceCache() { return frag_info.gi_atlas.y < 0.0; }

SurfaceCacheLight SampleSurfaceCache(highp float view_depth,
                                     highp vec2 depth_slope) {
  return SampleSurfaceCacheAt(
      frag_info.ssao_params.zw, ivec2(frag_info.gi_counts.xy),
      frag_info.view_projection.z > 0.5, frag_info.gi_grid.w, view_depth,
      depth_slope);
}
#endif
