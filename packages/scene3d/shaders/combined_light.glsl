// The point and spot lights that reach a pixel, as one light: the lights pass
// (flutter_scene_combined_lights.frag) sums them at half the view's size and the
// materials read the sum, so a material shades one light however many there are.
//
// A texel is the view's pixel at twice its coordinates. x: the row of the light
// that adds the most, plus 1, or 0 for none. y: the pixel's view depth. z: the
// largest channel of the radiance, and w its hue, 8 bits a channel. The radiance
// is what the row's light would need to have at the surface to light it as much
// as all of them do.

#ifndef COMBINED_LIGHT_GLSL_
#define COMBINED_LIGHT_GLSL_

highp vec4 PackCombinedLight(int light_row, highp float depth,
                             highp vec3 radiance) {
  highp float most = max(radiance.r, max(radiance.g, radiance.b));
  if (light_row < 0 || most <= 0.0) return vec4(0.0, depth, 0.0, 0.0);
  highp vec3 hue = floor(clamp(radiance / most, 0.0, 1.0) * 255.0 + 0.5);
  return vec4(float(light_row) + 1.0, depth, most,
              hue.r * 65536.0 + hue.g * 256.0 + hue.b);
}

highp vec3 UnpackCombinedRadiance(highp vec4 texel) {
  return vec3(floor(texel.w / 65536.0),
              mod(floor(texel.w / 256.0), 256.0),
              mod(texel.w, 256.0)) * (texel.z / 255.0);
}

// The light at the pixel [at], a surface at [depth]: its radiance, and in w its
// row, or -1 for none.
highp vec4 ReadCombinedLight(highp sampler2D lights, highp ivec2 size,
                             highp vec2 at, highp float depth) {
  highp vec2 position = (at - 0.5) * 0.5;
  highp vec2 base = floor(position);
  highp vec2 f = position - base;
  highp vec3 sum = vec3(0.0);
  highp float weights = 0.0;
  highp float heaviest = -1.0;
  highp float light_row = -1.0;
  highp vec4 closest = vec4(0.0);
  highp float closest_delta = 1e30;
  for (int i = 0; i < 4; i++) {
    ivec2 corner = ivec2(i - (i / 2) * 2, i / 2);
    highp vec4 texel = texelFetch(
        lights, clamp(ivec2(base) + corner, ivec2(0), size - ivec2(1)), 0);
    highp float delta = abs(texel.y - depth);
    highp vec2 bilinear = mix(1.0 - f, f, vec2(corner));
    highp float weight = bilinear.x * bilinear.y *
        clamp(1.0 - delta / (0.03 * abs(depth) + 1e-4), 0.0, 1.0);
    if (delta < closest_delta) {
      closest_delta = delta;
      closest = texel;
    }
    if (weight <= 0.0) continue;
    weights += weight;
    sum += UnpackCombinedRadiance(texel) * weight;
    if (texel.x > 0.5 && weight * texel.z > heaviest) {
      heaviest = weight * texel.z;
      light_row = texel.x - 1.0;
    }
  }
  if (weights > 1e-4) return vec4(sum / weights, light_row);
  return vec4(UnpackCombinedRadiance(closest), closest.x - 1.0);
}

#endif  // COMBINED_LIGHT_GLSL_
