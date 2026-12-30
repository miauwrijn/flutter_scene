// Temporal Anti-Aliasing (TAA) resolve shader.
//
// Performs velocity dilation, camera reprojection from linear depth,
// Catmull-Rom history sampling, a filter over the jittered samples, then YCoCg
// variance clipping, the history mix, and optional sharpening, all on
// tone-mapped color so extreme HDR values stay stable.

uniform TaaInfo {
  mat4 current_to_previous_view_projection;
  vec4 projection_params; // xy: projection scale (view_projection.glsl), z: far, w: near
  vec4 jitter_params; // xy: current jitter NDC, zw: previous jitter NDC
  vec4 taa_settings; // x: minimumCurrentWeight, y: varianceGamma, z: sharpness, w: objectMotion
  vec4 screen_size; // xy: width, height, zw: 1.0/width, 1.0/height
  vec4 projection_offset; // xy: NDC position of the view axis, z: 1 orthographic
} info;

#include <view_projection.glsl>

// Whether planar depth [d] is a surface inside the view volume. Orthographic
// volumes can start behind the eye, so the lower bound is the near plane.
bool IsSurfaceDepth(float d) {
  return d >= info.projection_params.w && d < info.projection_params.z;
}

uniform sampler2D current_color;
uniform sampler2D history_color;
uniform sampler2D velocity_texture;
uniform sampler2D current_depth;
uniform sampler2D previous_depth;

in vec2 v_uv;

#ifdef TAA_UNSHARPENED
out vec4 out_history;
#else
layout(location = 0) out vec4 frag_color;
// The history the next frame reads. It stays unsharpened, or sharpening would
// accumulate over the frames.
layout(location = 1) out vec4 out_history;
#endif

// How fast the weight of a sample falls off with its squared distance in pixels.
const float kFilterFalloff = 4.0;
// Pixels that move by kMovingPixels or more give the current frame at least
// kMovingWeight, since each resampling blurs the history a little.
const float kMovingWeight = 0.25;
const float kMovingPixels = 0.5;

const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);

vec3 RGB2YCoCg(vec3 c) {
  return vec3(
    0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
    0.5 * c.r - 0.5 * c.b,
    -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
  );
}

vec3 YCoCg2RGB(vec3 c) {
  return vec3(
    c.x + c.y - c.z,
    c.x + c.z,
    c.x - c.y - c.z
  );
}

vec3 ToneMap(vec3 c) {
  c = max(vec3(0.0), c);
  float luma = dot(c, kLuma);
  return c / (1.0 + luma);
}

vec3 UnToneMap(vec3 c) {
  c = max(vec3(0.0), c);
  float luma = dot(c, kLuma);
  return c / max(1.0 - luma, 1e-4);
}

// UnToneMap for a mixed color, kept just below white where it would blow up.
vec3 UnToneMapClamped(vec3 c) {
  float luma = dot(c, kLuma);
  return max(vec3(0.0), UnToneMap(luma > 0.999 ? c * (0.999 / luma) : c));
}

// Moves [history] toward the neighborhood mean [mu] until it is inside
// [box_min, box_max]. Unlike clamping each axis, the result lies between two
// real colors, so no channel goes negative and gets zeroed into a new hue.
vec3 ClipTowardMean(vec3 history, vec3 mu, vec3 box_min, vec3 box_max) {
  vec3 offset = history - mu;
  // Nudge flat axes off zero so the division below stays finite.
  offset += step(abs(offset), vec3(1e-6)) * 1e-6;
  vec3 room = mix(box_min - mu, box_max - mu, step(vec3(0.0), offset));
  vec3 limit = max(room / offset, vec3(0.0));
  return mu + offset * min(1.0, min(limit.x, min(limit.y, limit.z)));
}

// 5-tap Catmull-Rom history filter to prevent texture softening.
// [neighbor_luma] is the luminance of the left, right, top and bottom taps.
vec4 SampleCatmullRom(sampler2D tex, vec2 uv, vec2 texel_size,
                      out vec4 neighbor_luma) {
  vec2 sample_pos = uv / texel_size;
  vec2 tc = floor(sample_pos - 0.5) + 0.5;
  vec2 f = sample_pos - tc;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;

  vec2 w0 = f2 - 0.5 * (f3 + f);
  vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  vec2 w3 = 0.5 * (f3 - f2);
  vec2 w2 = 1.0 - w0 - w1 - w3;

  vec2 w12 = w1 + w2;
  vec2 tc12 = tc + w2 / w12;

  vec2 tc0 = tc - 1.0;
  vec2 tc3 = tc + 2.0;

  vec4 up = textureLod(tex, vec2(tc12.x, tc0.y) * texel_size, 0.0);
  vec4 left = textureLod(tex, vec2(tc0.x, tc12.y) * texel_size, 0.0);
  vec4 middle = textureLod(tex, vec2(tc12.x, tc12.y) * texel_size, 0.0);
  vec4 right = textureLod(tex, vec2(tc3.x, tc12.y) * texel_size, 0.0);
  vec4 down = textureLod(tex, vec2(tc12.x, tc3.y) * texel_size, 0.0);
  neighbor_luma = vec4(dot(left.rgb, kLuma), dot(right.rgb, kLuma),
                       dot(up.rgb, kLuma), dot(down.rgb, kLuma));
  vec4 result = up * (w12.x * w0.y) + left * (w0.x * w12.y) +
                middle * (w12.x * w12.y) + right * (w3.x * w12.y) +
                down * (w12.x * w3.y);

  return result / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
}

void main() {
  vec2 uv = v_uv;
  vec2 texel_size = info.screen_size.zw;

  // 1. Velocity dilation: find closest depth of the pixel and its corners.
  float closest_depth = 1e8;
  vec2 closest_uv = uv;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if ((dx == 0) != (dy == 0)) continue;
      vec2 tap_uv = uv + vec2(float(dx), float(dy)) * texel_size;
      float d = textureLod(current_depth, tap_uv, 0.0).r;
      if (IsSurfaceDepth(d) && d < closest_depth) {
        closest_depth = d;
        closest_uv = tap_uv;
      }
    }
  }

  // 2. Sample object velocity.
  vec4 obj_vel = textureLod(velocity_texture, closest_uv, 0.0);
  vec2 object_delta = (obj_vel.b > 0.5 && info.taa_settings.w > 0.5) ? obj_vel.rg : vec2(0.0);

  // 3. Compute camera velocity at closest depth.
  float depth = closest_depth < 1e7 ? closest_depth : textureLod(current_depth, uv, 0.0).r;
  vec2 screen_ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  vec2 unjittered_ndc = screen_ndc - info.jitter_params.xy;

  vec4 prev_clip;
  if (IsSurfaceDepth(depth)) {
    vec3 view_pos = ViewPositionFromNdc(unjittered_ndc, depth,
                                        info.projection_params.xy,
                                        info.projection_offset.xyz);
    prev_clip = info.current_to_previous_view_projection * vec4(view_pos, 1.0);
  } else if (info.projection_offset.z > 0.5) {
    // Parallel rays have no point at infinity; reproject the far plane.
    vec3 far_pos = ViewPositionFromNdc(unjittered_ndc, info.projection_params.z,
                                       info.projection_params.xy,
                                       info.projection_offset.xyz);
    prev_clip = info.current_to_previous_view_projection * vec4(far_pos, 1.0);
  } else {
    vec3 view_dir = ViewPositionFromNdc(unjittered_ndc, 1.0,
                                       info.projection_params.xy,
                                       info.projection_offset.xyz);
    prev_clip = info.current_to_previous_view_projection * vec4(view_dir, 0.0);
  }

  bool history_valid = true;
  bool disoccluded = false;
  vec2 total_velocity_uv;
  vec2 history_uv;
  vec2 unjittered_uv = vec2(unjittered_ndc.x * 0.5 + 0.5, 0.5 - unjittered_ndc.y * 0.5);

  if (prev_clip.w <= 1e-6) {
    history_valid = false;
    history_uv = uv;
    total_velocity_uv = vec2(0.0);
  } else {
    vec2 prev_screen_ndc = prev_clip.xy / prev_clip.w;
    vec2 prev_uv_camera = vec2(prev_screen_ndc.x * 0.5 + 0.5, 0.5 - prev_screen_ndc.y * 0.5);
    vec2 camera_velocity_uv = unjittered_uv - prev_uv_camera;

    total_velocity_uv = camera_velocity_uv + object_delta;
    // History is already resolved on unjittered pixel centers, so reproject
    // from [uv] rather than [unjittered_uv] (which would shift history by
    // -jitter every frame).
    history_uv = uv - total_velocity_uv;

    if (history_uv.x < 0.0 || history_uv.x > 1.0 || history_uv.y < 0.0 || history_uv.y > 1.0) {
      history_valid = false;
    } else if (IsSurfaceDepth(depth)) {
      float prev_depth = textureLod(previous_depth, history_uv, 0.0).r;
      float expected_depth = info.projection_offset.z > 0.5
          ? prev_clip.z * (info.projection_params.z - info.projection_params.w) +
                info.projection_params.w
          : prev_clip.w;
      // Only flag disocclusion when a foreground occluder uncovered a farther
      // background surface. Never reject when a thin foreground surface (wire,
      // foliage) reprojects onto background depth, or TAA turns off on thin geometry.
      if (IsSurfaceDepth(prev_depth) &&
          (expected_depth - prev_depth) / max(abs(depth), 1.0) > 0.25) {
        disoccluded = true;
      }
    }
  }

  // 5. Neighborhood statistics, tone-mapped like the mix below so one
  // extreme HDR pixel cannot blow open the clip box, then variance clipping
  // in YCoCg.
  vec4 current_sample = textureLod(current_color, uv, 0.0);
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 neighbor_min = vec3(1e6);
  vec3 neighbor_max = vec3(-1e6);
  float alpha_min = 1e6;
  float alpha_max = -1e6;

  // The jitter moves the samples off the pixel centers, so each is weighted by
  // its distance to the center of this pixel.
  vec2 pixel_center =
      info.jitter_params.xy * vec2(0.5, -0.5) * info.screen_size.xy;
  vec3 filtered = vec3(0.0);
  float filter_sum = 0.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 tap_uv = uv + vec2(float(dx), float(dy)) * texel_size;
      vec4 tap = textureLod(current_color, tap_uv, 0.0);
      vec3 col = ToneMap(tap.rgb);
      alpha_min = min(alpha_min, tap.a);
      alpha_max = max(alpha_max, tap.a);
      vec2 offset = vec2(float(dx), float(dy)) - pixel_center;
      float filter_weight = exp(-kFilterFalloff * dot(offset, offset));
      filtered += col * filter_weight;
      filter_sum += filter_weight;
      vec3 ycocg = RGB2YCoCg(col);
      m1 += ycocg;
      m2 += ycocg * ycocg;
      neighbor_min = min(neighbor_min, ycocg);
      neighbor_max = max(neighbor_max, ycocg);
    }
  }

  vec3 tm_curr = filtered / filter_sum;

  vec3 mu = m1 / 9.0;
  vec3 sigma = sqrt(max(vec3(0.0), m2 / 9.0 - mu * mu));
  float gamma = info.taa_settings.y;
  vec3 box_min = max(neighbor_min, mu - sigma * gamma);
  vec3 box_max = min(neighbor_max, mu + sigma * gamma);

  // 6. History sampling and clipping. The Catmull-Rom lobes can undershoot
  // beside a bright edge, so the sample is kept non-negative first.
  vec4 neighbor_luma;
  vec4 history_rgba =
      SampleCatmullRom(history_color, history_uv, texel_size, neighbor_luma);
  vec3 history_sample = max(vec3(0.0), history_rgba.rgb);
  vec3 history_ycocg = RGB2YCoCg(ToneMap(history_sample));
  vec3 tm_hist = max(vec3(0.0), YCoCg2RGB(ClipTowardMean(history_ycocg, mu, box_min, box_max)));

  // 7. Tone-mapped mix.
  float vel_len = length(total_velocity_uv * info.screen_size.xy);
  float moving_weight = max(info.taa_settings.x, kMovingWeight);
  float weight = mix(info.taa_settings.x, moving_weight,
                     clamp(vel_len / kMovingPixels, 0.0, 1.0));
  if (disoccluded) {
    weight = max(weight, 0.35);
  }
  if (!history_valid) {
    weight = 1.0;
  }
  vec3 resolved_tm = mix(tm_hist, tm_curr, weight);

  float clamped_history_alpha = clamp(
      history_rgba.a,
      clamp(alpha_min, 0.0, 1.0),
      clamp(alpha_max, 0.0, 1.0));
  float resolved_alpha = mix(
      clamped_history_alpha,
      clamp(current_sample.a, 0.0, 1.0),
      weight);
  out_history = vec4(UnToneMapClamped(resolved_tm), resolved_alpha);

#ifndef TAA_UNSHARPENED
  // 8. Optional sharpening of luminance only, against the neighboring history,
  // applied as one scale on every channel so the hue cannot change.
  float sharpness = info.taa_settings.z;
  if (sharpness > 0.0) {
    float luma = dot(resolved_tm, kLuma);
    // Tone-maps the luminances like the colors.
    neighbor_luma /= 1.0 + neighbor_luma;
    float sharpened = luma + (luma - dot(neighbor_luma, vec4(0.25))) * sharpness;
    vec2 luma_min = min(neighbor_luma.xy, neighbor_luma.zw);
    vec2 luma_max = max(neighbor_luma.xy, neighbor_luma.zw);
    sharpened = clamp(sharpened, min(luma, min(luma_min.x, luma_min.y)),
                      max(luma, max(luma_max.x, luma_max.y)));
    resolved_tm *= sharpened / max(luma, 1e-6);
  }
  frag_color = vec4(UnToneMapClamped(resolved_tm), resolved_alpha);
#endif
}
