// The sun's shadow once per screen pixel, on the surfaces of the depth prepass,
// so a surface made of many small triangles does not look it up again for every
// one that touches the pixel. Written into the occlusion texture at the view's
// own size: red the ambient occlusion, green the sun's visibility, and blue and
// alpha what the occlusion pass keeps there (a bent normal or the depth).

precision highp float;

uniform sampler2D linear_depth;
uniform sampler2D shadow_map;
uniform sampler2D ao_texture;

// The fields virtual_shadow.glsl reads keep their names in the lit shaders.
uniform SunShadowMaskInfo {
  highp mat4 light_space_matrix[4];
  highp vec4 directional_light_direction;
  highp vec4 camera_right;
  // View space (right, up, forward) to the world.
  highp mat4 view_to_world;
  // xy the projection scale. z: 0 without occlusion, 1 for the layout with the
  // depth in ba, 2 for the one with a bent normal. w: 1 when green of
  // ao_texture is the contact shadow.
  highp vec4 projection;
  // xyz the projection offset (see view_projection.glsl), w the far depth.
  highp vec4 offset;
  // x the depth where shadows end (0 never), y the width of the fade before
  // it, z the shadow's strength.
  highp vec4 fade;
  highp float shadow_bias;
  highp float shadow_normal_bias;
  highp float shadow_softness;
  highp float reserved;
}
frag_info;

in vec2 v_uv;

out vec4 frag_color;

highp float mask_view_depth;
highp float GetFragmentViewDepth() { return mask_view_depth; }

#define SHADOW_TEXEL_SIZE 0.0
#include <view_projection.glsl>
#include <perspective_shadow_slope.glsl>
#include <directional_shadow.glsl>
#include <virtual_shadow.glsl>
#include <ssao_depth_pack.glsl>

vec3 OctToView(vec2 e) {
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) *
           vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

// The occlusion at this pixel, whose depth is [depth].
vec4 Occlusion(ivec2 pixel, highp float depth) {
  if (frag_info.projection.z < 0.5) {
    return vec4(1.0, 1.0, PackOcclusionDepth(depth));
  }
  ivec2 size = textureSize(ao_texture, 0);
  if (size == textureSize(linear_depth, 0)) {
    return texelFetch(ao_texture, pixel, 0);
  }
  if (frag_info.projection.z > 1.5) return textureLod(ao_texture, v_uv, 0.0);
  // Smaller than the view: the four nearest, by how near their depth is.
  highp vec2 position = v_uv * vec2(size) - 0.5;
  highp vec2 base = floor(position);
  highp vec2 f = position - base;
  vec2 sum = vec2(0.0);
  float weights = 0.0;
  vec2 closest = vec2(1.0);
  highp float closest_delta = 1e30;
  for (int i = 0; i < 4; i++) {
    ivec2 corner = ivec2(i - (i / 2) * 2, i / 2);
    vec4 texel = texelFetch(
        ao_texture, clamp(ivec2(base) + corner, ivec2(0), size - ivec2(1)), 0);
    highp float delta = abs(UnpackOcclusionDepth(texel.ba) - depth);
    vec2 bilinear = mix(1.0 - f, f, vec2(corner));
    float weight = bilinear.x * bilinear.y *
                   clamp(1.0 - delta / (0.03 * abs(depth) + 1e-4), 0.0, 1.0);
    sum += texel.rg * weight;
    weights += weight;
    if (delta < closest_delta) {
      closest_delta = delta;
      closest = texel.rg;
    }
  }
  return vec4(weights > 1e-4 ? sum / weights : closest,
              PackOcclusionDepth(depth));
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  highp vec4 surface = texelFetch(linear_depth, pixel, 0);
  highp float depth = surface.r;
  mask_view_depth = depth;
  bool background = depth <= 0.0 || depth >= frag_info.offset.w;
  vec4 result = background ? vec4(1.0, 1.0, PackOcclusionDepth(depth))
                           : Occlusion(pixel, depth);
  float contact = frag_info.projection.w > 0.5 ? result.g : 1.0;
  float fade = 0.0;
  highp float limit = frag_info.fade.x;
  if (limit > 0.0) {
    highp float width = max(frag_info.fade.y, limit * 0.1);
    fade = smoothstep(limit - width, limit, depth);
  }
  fade = 1.0 - (1.0 - fade) * clamp(frag_info.fade.z, 0.0, 1.0);

  float visible = 1.0;
  if (!background && fade < 1.0) {
    // Both normals (see depth_normal_pack.glsl). The triangle's own is the
    // plane the filter follows, free of relief. The shaded one stands in where
    // it was made to differ, as on a blade of grass whose normals point up, and
    // where the triangle faces away from the sun, as at the edge of a round
    // object's lit side.
    highp vec2 packed = floor(surface.gb * 8388608.0 + 0.5);
    highp vec2 low = packed - floor((packed + 128.0) / 256.0) * 256.0;
    vec3 shaded = mat3(frag_info.view_to_world) * OctToView(surface.gb);
    vec3 n = low == vec2(0.0)
                 ? shaded
                 : mat3(frag_info.view_to_world) * OctToView(low / 127.0);
    vec3 to_sun = -normalize(frag_info.directional_light_direction.xyz);
    float shaded_sun = dot(shaded, to_sun);
    if (shaded_sun > 0.0 &&
        (dot(n, shaded) < 0.8 || dot(n, to_sun) <= 0.0)) {
      n = shaded;
    }
    // A leaf is lit from either side.
    if (dot(n, to_sun) < 0.0) n = -n;
    highp vec3 view = ViewPositionFromUv(v_uv, depth, frag_info.projection.xy,
                                         frag_info.offset.xyz);
    highp vec3 world = (frag_info.view_to_world * vec4(view, 1.0)).xyz;
    visible = mix(SampleVirtualShadow(
                      OffsetShadowReceiver(world, n, to_sun,
                                           frag_info.shadow_normal_bias),
                      n),
                  1.0, fade);
  }
  frag_color = vec4(result.r, min(visible, contact), result.ba);
}
