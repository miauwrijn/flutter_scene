// Sums the point and spot lights that reach each surface of the depth prepass,
// shadows included, for the materials to shade as one (see combined_light.glsl).
// Reads the lights as they do.

precision highp float;

#define FLUTTER_SCENE_SHADOW_CATCHER
#define FLUTTER_SCENE_SKIP_SSAO

uniform highp sampler2D linear_depth;

out highp vec4 frag_color;

// What the materials get as varyings.
highp vec3 v_position;
highp vec3 v_viewvector;

#include <material_engine_lighting.glsl>
#include <material_shadow_sampling.glsl>
#include <combined_light.glsl>

vec3 OctToView(vec2 e) {
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) *
           vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

void main() {
  ivec2 size = textureSize(linear_depth, 0);
  ivec2 pixel = min(ivec2(gl_FragCoord.xy) * 2, size - ivec2(1));
  highp vec4 surface = texelFetch(linear_depth, pixel, 0);
  highp float depth = surface.r;
  highp vec3 view = ViewPositionFromUv(
      (vec2(pixel) + 0.5) / vec2(size), depth,
      vec2(frag_info.scene_inputs.w, frag_info.camera_forward.w),
      frag_info.view_projection.xyz);
  highp mat3 to_world = mat3(frag_info.camera_right.xyz,
                             frag_info.camera_up.xyz,
                             frag_info.camera_forward.xyz);
  v_viewvector = -(to_world * view);
  v_position = frag_info.camera_position.xyz - v_viewvector;
  vec3 normal = to_world * OctToView(surface.gb);

  highp vec3 sum = vec3(0.0);
  highp float strongest = 0.0;
  float strongest_cosine = 1.0;
  int strongest_row = -1;
  highp vec2 slice = PunctualLightSlice();
  int first = int(slice.x + 0.5);
  int count = depth > 0.0 ? int(slice.y + 0.5) : 0;
  for (int i = 0; i < count; i++) {
    int light_row = int(FetchPunctualIndex(first + i) + 0.5);
    highp vec4 l0 = FetchPunctualTexel(light_row, 0);
    highp vec4 l1 = FetchPunctualTexel(light_row, 1);
    float type = l0.w;
    highp vec3 radiance = l1.rgb;
    float shadow_weight = 1.0;
    vec3 to_light;
    if (type < 0.5) {
      to_light = -normalize(FetchPunctualTexel(light_row, 2).xyz);
      if (dot(normal, to_light) <= 0.0) continue;
    } else {
      // As in material_lighting.glsl, which explains the terms.
      highp vec3 offset = l0.xyz - v_position;
      highp float distance_sq = dot(offset, offset);
      highp float reach = distance_sq * l1.w * l1.w;
      if (reach >= 1.0 || dot(offset, normal) <= 0.0) continue;
      to_light = offset * inversesqrt(max(distance_sq, 1e-8));
      highp vec4 l3 = FetchPunctualTexel(light_row, 3);
      highp vec4 l11 = FetchPunctualTexel(light_row, 11);
      float window = 1.0 - reach * reach;
      radiance *= window * window /
          max(pow(max(distance_sq, l3.w * l3.w), l3.z * 0.5), 1e-4);
      highp vec4 l2 = FetchPunctualTexel(light_row, 2);
      bool profiled = l11.x > -0.5;
      if (profiled) {
        radiance *= PhotometricProfile(
            int(l11.x + 0.5),
            dot(normalize(type > 1.5 ? l2.xyz : l11.yzw), -to_light));
      }
      if (type > 1.5) {
        float cone = profiled ? 1.0
            : clamp(dot(normalize(l2.xyz), -to_light) * l2.w + l3.x, 0.0, 1.0);
        if (cone <= 0.0) continue;
        radiance *= cone * cone * EvaluateSpotCookie(light_row, v_position);
      }
      highp float faintest = frag_info.model_scale.w;
      highp float most = max(radiance.r, max(radiance.g, radiance.b));
      if (most <= 0.0) continue;
      if (faintest > 0.0) {
        shadow_weight = smoothstep(faintest, 2.0 * faintest, most);
      }
    }
    if (shadow_weight > 0.0 && frag_info.shadow_atlas_params.x > 0.5) {
      float shadow = 1.0;
      if (FetchPunctualTexel(light_row, 8).x < -0.5) {
        shadow = SampleVirtualPunctualShadow(light_row, type, v_position,
                                             normal, 1.0);
      } else if (type > 1.5 && FetchPunctualTexel(light_row, 3).y > -0.5) {
        shadow = SampleSpotShadowScaled(light_row, v_position, normal, 1.0);
      } else if (type > 0.5 && FetchPunctualTexel(light_row, 3).y > -0.5) {
        shadow = SamplePointShadow(light_row, v_position, normal);
      }
      radiance *= mix(1.0, shadow, shadow_weight);
    }
    float cosine = dot(normal, to_light);
    highp vec3 lit = radiance * cosine;
    sum += lit;
    highp float amount = max(lit.r, max(lit.g, lit.b));
    if (amount > strongest) {
      strongest = amount;
      strongest_cosine = cosine;
      strongest_row = light_row;
    }
  }
  // The material multiplies by the cosine of its own normal again.
  frag_color = PackCombinedLight(strongest_row, depth,
                                 sum / max(strongest_cosine, 0.05));
}
