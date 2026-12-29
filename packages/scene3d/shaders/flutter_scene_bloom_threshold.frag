// Bloom prefilter: extracts the bright part of the scene color with a
// soft-knee threshold, writing it into the first bloom mip. Works on the
// premultiplied linear HDR color, the light each pixel actually holds, so
// light at zero alpha (additive draws over a transparent background) blooms
// too.
//
// The first mip can be many times smaller than the scene, so each texel
// averages its whole source footprint as an exact box: every source texel the
// box touches is weighted by how much of it the box covers. Adjacent boxes
// tile the source, so a highlight contributes the same total at any position.
// A single tap would catch a small highlight at full strength or miss it
// entirely depending on its sub-pixel position, which pops as things move
// and stamps blocky copies through the blur chain.
uniform BloomThresholdInfo {
  float threshold;
  float knee;
  // 0 for a plain box average (the second stage of a two-stage prefilter).
  float apply_threshold;
  // Firefly suppression (0 = off): within each aligned 2x2 group of source
  // texels, a tap is weighted by 1 / (1 + luminance / this scale), so an
  // isolated extreme pixel (a mirror glint of a small light) cannot flood
  // the bloom or flicker as it moves, while a uniformly bright region keeps
  // its full brightness.
  float firefly_scale;
  // Source texels per bloom texel, per axis.
  vec2 footprint;
  vec2 source_size;
  // Soft highlight compression (0 = off): a color whose brightest channel is
  // b is scaled by 1 / (1 + b / this), so no source texel blooms brighter
  // than this while ordinary highlights pass nearly unchanged.
  float highlight;
}
threshold_info;

uniform sampler2D source;

in vec2 v_uv;

out vec4 frag_color;

// Matches kMaxBloomThresholdTaps in bloom_pass.dart.
const int kMaxTaps = 16;

// The bright parts of four texels. A column is a texel.
mat4x3 Threshold(mat4x3 color) {
  // Bound to [0, half-float max] before anything else: an infinite sample makes
  // the contribution below Inf/Inf = NaN. The floor comes first so a NaN maps
  // to 0; min(NaN, x) returns x on most GPUs, which would bloom a NaN pixel at
  // full strength across the screen.
  vec4 brightness;
  for (int i = 0; i < 4; i++) {
    color[i] = min(max(color[i], vec3(0.0)), vec3(65504.0));
    brightness[i] = max(color[i].r, max(color[i].g, color[i].b));
  }
  vec4 compression = vec4(1.0);
  if (threshold_info.highlight > 0.0) {
    compression = 1.0 / (1.0 + brightness / threshold_info.highlight);
    brightness *= compression;
  }

  // Soft knee around the threshold so the bloom fades in gradually.
  float knee = threshold_info.knee;
  vec4 soft =
      clamp(brightness - threshold_info.threshold + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-4);
  vec4 contribution = compression *
      max(soft, brightness - threshold_info.threshold) / max(brightness, 1e-4);
  return mat4x3(color[0] * contribution.x, color[1] * contribution.y,
                color[2] * contribution.z, color[3] * contribution.w);
}

// The intermediate target is an integer multiple of the first mip. Each
// complete 2x2 block is one bilinear tap. For an odd scale the final row
// and column have half the weight and sample on their last texel centers.
// The thresholded stage stays per texel, since averaging before the knee or
// highlight compression loses isolated glints.
vec3 ReduceBox(vec2 origin, vec2 size, vec2 footprint) {
  vec3 sum = vec3(0.0);
  for (int y = 0; y < kMaxTaps; y += 2) {
    if (float(y) >= footprint.y) break;
    float h = min(2.0, footprint.y - float(y));
    for (int x = 0; x < kMaxTaps; x += 2) {
      if (float(x) >= footprint.x) break;
      float w = min(2.0, footprint.x - float(x));
      vec2 center = origin + vec2(float(x), float(y)) + 0.5 * vec2(w, h);
      sum += texture(source, center / size).rgb * (w * h);
    }
  }
  return sum / (footprint.x * footprint.y);
}

vec3 ThresholdBox(vec2 lo, vec2 size) {
  vec2 hi = lo + threshold_info.footprint;
  // The aligned 2x2 groups the box touches. Groups align to even source
  // texels, so neighboring bloom texels group a shared texel the same way.
  vec2 first_group = floor(floor(lo) * 0.5);
  ivec2 groups = ivec2(floor((ceil(hi) - 1.0) * 0.5) - first_group) + 1;
  ivec2 last = ivec2(size + 0.5) - 1;
  // 0 where there is no suppression.
  float falloff = threshold_info.firefly_scale > 0.0
      ? 1.0 / threshold_info.firefly_scale : 0.0;
  vec3 sum = vec3(0.0);
  for (int gy = 0; gy < groups.y; gy++) {
    for (int gx = 0; gx < groups.x; gx++) {
      // How much the box covers of the group's two columns and two rows.
      vec2 corner = (first_group + vec2(float(gx), float(gy))) * 2.0;
      vec2 first = max(min(hi, corner + 1.0) - max(lo, corner), 0.0);
      vec2 second = max(min(hi, corner + 2.0) - max(lo, corner + 1.0), 0.0);
      vec4 coverage = vec4(first.x, second.x, first.x, second.x) *
                      vec4(first.y, first.y, second.y, second.y);
      ivec2 a = clamp(ivec2(corner), ivec2(0), last);
      ivec2 b = clamp(ivec2(corner) + 1, ivec2(0), last);
      mat4x3 taps = Threshold(mat4x3(texelFetch(source, a, 0).rgb,
                                     texelFetch(source, ivec2(b.x, a.y), 0).rgb,
                                     texelFetch(source, ivec2(a.x, b.y), 0).rgb,
                                     texelFetch(source, b, 0).rgb));
      // The group's Karis-weighted average, carried by the box coverage of
      // its texels. Unweighted, this is exactly the box average.
      vec4 weight =
          coverage / (1.0 + vec3(0.2126, 0.7152, 0.0722) * taps * falloff);
      sum += taps * weight * (dot(coverage, vec4(1.0)) /
                              max(dot(weight, vec4(1.0)), 1e-12));
    }
  }
  return sum / (threshold_info.footprint.x * threshold_info.footprint.y);
}

void main() {
  vec2 size = threshold_info.source_size;
  vec2 footprint = threshold_info.footprint;
  vec2 lo = v_uv * size - 0.5 * footprint;
  if (threshold_info.apply_threshold < 0.5) {
    // Snap interpolation roundoff back to the integer source boundary.
    frag_color = vec4(ReduceBox(floor(lo + 0.5), size, footprint), 1.0);
  } else {
    frag_color = vec4(ThresholdBox(lo, size), 1.0);
  }
}
