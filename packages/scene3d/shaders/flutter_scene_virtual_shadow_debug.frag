// Shows how a light's virtual shadow map serves the view (see
// VirtualShadowDebugView), over the finished picture. Runs the lookup the
// materials run, on the surfaces of the depth prepass.

precision highp float;

#define FLUTTER_SCENE_VIRTUAL_SHADOW_DEBUG

uniform sampler2D scene_color;
uniform sampler2D linear_depth;
uniform sampler2D shadow_map;
// A texel per pool slot, red its VirtualShadowPageState over 255.
uniform sampler2D page_states;

// The fields virtual_shadow.glsl reads keep their names in the lit shaders.
uniform VirtualShadowDebugInfo {
  highp mat4 light_space_matrix[4];
  highp vec4 directional_light_direction;
  highp vec4 camera_right;
  // View space (right, up, forward) to the world.
  highp mat4 view_to_world;
  // xy the projection scale, z where the view starts across the screen, w the
  // VirtualShadowDebugView.
  highp vec4 projection;
  // xyz the projection offset (see view_projection.glsl), w the far depth.
  highp vec4 offset;
  // xy one page_states texel, z the pool's height over the atlas's, w the
  // screen's width over its height.
  highp vec4 states;
  highp float shadow_bias;
  highp float shadow_normal_bias;
  highp float shadow_softness;
  // Whether to show a local light in place of the directional light.
  highp float shows_local;
  // The light's cone or cube faces, world to clip space. local_maps x the first
  // map, y how many, z the radius of the filter on a map. local_bias x the
  // depth bias, y the normal bias, z the radius of the light. A panel has its
  // half axes, in the world, in local_across and local_up.
  highp mat4 local_matrices[6];
  highp vec4 local_maps;
  highp vec4 local_bias;
  highp vec4 local_across;
  highp vec4 local_up;
}
frag_info;

in vec2 v_uv;

out vec4 frag_color;

highp float debug_view_depth;
highp float GetFragmentViewDepth() { return debug_view_depth; }

#include <view_projection.glsl>
#include <perspective_shadow_slope.glsl>
#include <virtual_shadow.glsl>

vec3 HueColor(float hue) {
  return clamp(abs(fract(hue + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0,
               0.0, 1.0);
}

// The color of the page in pool slot [slot] by what became of it this frame.
vec3 PageStateColor(highp float slot, highp float columns) {
  highp float row = floor((slot + 0.5) / columns);
  highp vec2 at = vec2(slot - row * columns, row) + 0.5;
  float state = floor(
      textureLod(page_states, at * frag_info.states.xy, 0.0).r * 255.0 + 0.5);
  vec3 color = vec3(0.15);
  if (state > 0.5) color = vec3(0.1, 0.8, 0.2);
  if (state > 1.5) color = vec3(0.15, 0.35, 1.0);
  if (state > 2.5) color = vec3(1.0, 0.15, 0.1);
  return color;
}

highp vec3 WorldPosition(highp vec2 uv, highp float depth) {
  highp vec3 view = ViewPositionFromUv(uv, depth, frag_info.projection.xy,
                                       frag_info.offset.xyz);
  return (frag_info.view_to_world * vec4(view, 1.0)).xyz;
}

void main() {
  vec4 lit = texture(scene_color, v_uv);
  float view = frag_info.projection.w;
  highp vec4 grid = frag_info.light_space_matrix[1][0];
  highp float depth = textureLod(linear_depth, v_uv, 0.0).r;
  debug_view_depth = depth;
  highp vec3 world = WorldPosition(v_uv, depth);
  // The surface's normal from its neighbors, the nearer one each way so an
  // edge does not bend it.
  highp vec3 dx = dFdx(world);
  highp vec3 dy = dFdy(world);
  highp vec3 facing = cross(dx, dy);
  vec3 n = facing / max(length(facing), 1e-12);
  if (dot(n, frag_info.directional_light_direction.xyz) > 0.0) n = -n;
  bool seen = depth > 0.0 && depth < frag_info.offset.w;
  vec3 color = lit.rgb;

  if (view > 5.5) {
    // The pool itself, square, with each page's depths and state.
    highp vec2 at = vec2((v_uv.x - 0.5) * frag_info.states.w + 0.5, v_uv.y);
    color = vec3(0.05);
    if (at.x >= 0.0 && at.x < 1.0) {
      highp vec2 cell =
          at * vec2(grid.z, floor(grid.w / kVirtualShadowPageTexels + 0.5));
      highp float slot = floor(cell.y) * grid.z + floor(cell.x);
      highp vec2 atlas_uv = fract(cell);
      highp vec2 texel = (floor(cell) + atlas_uv) * kVirtualShadowPageTexels;
      float caster =
          textureLod(shadow_map,
                     texel * frag_info.light_space_matrix[1][1].xy, 0.0).r;
      vec3 state = PageStateColor(slot, grid.z);
      bool border = any(lessThan(atlas_uv, vec2(0.04))) ||
                    any(greaterThan(atlas_uv, vec2(0.96)));
      color = border ? state : state * 0.35 + vec3(caster < 1.0 ? 0.45 : 0.0);
    }
  } else if (seen) {
    highp vec4 pixel = frag_info.light_space_matrix[1][2];
    highp float pixel_width = VirtualShadowPixelWidth(
        pixel, frag_info.light_space_matrix[1][3], depth);
    float visibility = 1.0;
    float rays = 0.0;
    highp float level = 0.0;
    highp float map = 0.0;
    bool reached = true;
    VirtualShadowPage page;
    if (frag_info.shows_local < 0.5) {
      visibility =
          SampleVirtualShadow(world + n * frag_info.shadow_normal_bias, n);
      rays = virtual_shadow_rays;
      highp vec3 position =
          (frag_info.light_space_matrix[0] * vec4(world, 1.0)).xyz;
      level = VirtualShadowLevel(
          max(pixel_width, pixel.z),
          position.xy - frag_info.light_space_matrix[1][3].xy, grid.y, grid.x);
      page = FindVirtualShadowPage(position.xy, level);
    } else {
      reached = false;
      for (int i = 0; i < 6; i++) {
        highp mat4 m = frag_info.local_matrices[i];
        highp vec4 clip =
            m * vec4(world + n * frag_info.local_bias.y, 1.0);
        highp vec3 proj = clip.xyz / max(clip.w, 1e-4);
        highp vec2 uv = proj.xy * 0.5 + 0.5;
        bool inside = clip.w > 0.0 && uv.x >= 0.0 && uv.x <= 1.0 &&
            uv.y >= 0.0 && uv.y <= 1.0 && proj.z >= 0.0 && proj.z <= 1.0;
        if (!reached && float(i) < frag_info.local_maps.y && inside) {
          reached = true;
          map = frag_info.local_maps.x + float(i);
          highp float half_width =
              1.0 / max(length(vec3(m[0][0], m[1][0], m[2][0])), 1e-4);
          highp float radius = frag_info.local_bias.z;
          VirtualShadowSource source = VirtualShadowSource(
              vec3(radius, 0.0, 0.0), vec3(0.0, radius, 0.0), false);
          highp vec3 across = frag_info.local_across.xyz;
          highp vec3 up = frag_info.local_up.xyz;
          if (dot(up, up) > 0.0) {
            // The matrix's rows hold the face's axes.
            highp mat3 to_face = mat3(m);
            highp vec3 along = vec3(m[0][3], m[1][3], m[2][3]);
            source = VirtualShadowSource(
                vec3((to_face * across).xy, dot(along, across)),
                vec3((to_face * up).xy, dot(along, up)), true);
          }
          level = VirtualLocalShadowLevel(map, clip.w, half_width,
                                          frag_info.local_maps.z);
          visibility = SampleVirtualLocalShadow(
              map, vec3(uv, proj.z),
              PerspectiveReceiverPlaneDepthSlope(m, proj, n), clip.w,
              length(vec3(m[0][2], m[1][2], m[2][2])), half_width,
              frag_info.local_bias.x, frag_info.local_maps.z, level, source);
          rays = virtual_shadow_rays;
          page = FindVirtualLocalShadowPage(map, uv, level);
        }
      }
    }
    highp float size = page.texel * kVirtualShadowPageTexels;
    highp vec2 cell = floor(page.corner / size + 0.5);
    float shade = 0.35 + 0.65 * dot(lit.rgb, vec3(0.2126, 0.7152, 0.0722));
    if (reached) {
      if (view < 1.5) {
        color = vec3(visibility);
      } else if (view < 2.5) {
        // The level found, striped where a finer one was asked for.
        color = HueColor(page.level * 0.381966) * shade;
        bool stripe = fract((gl_FragCoord.x + gl_FragCoord.y) / 12.0) < 0.5;
        if (page.level > level + 0.5 && stripe) color *= 0.4;
      } else if (view < 3.5) {
        highp float hash =
            fract(sin(dot(cell, vec2(12.9898, 78.233)) + page.level * 37.7 +
                      map) *
                  43758.5453);
        color = mix(HueColor(hash), vec3(1.0), 0.2) * shade;
      } else if (view < 4.5) {
        highp vec2 slot = floor(page.origin / kVirtualShadowPageTexels + 0.5);
        color = PageStateColor(slot.y * grid.z + slot.x, grid.z) * shade;
      } else {
        // The rays taken, blue for few to red for many.
        float share = rays / max(frag_info.light_space_matrix[1][1].w, 1.0);
        color = HueColor((1.0 - clamp(share, 0.0, 1.0)) * 0.66) * shade;
      }
      if (!page.found) color = vec3(1.0, 0.0, 1.0);
    }
  }
  bool shown = v_uv.x >= frag_info.projection.z;
  frag_color = shown ? vec4(color, 1.0) : lit;
}
