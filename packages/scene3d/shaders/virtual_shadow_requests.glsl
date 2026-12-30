// Finds which virtual shadow pages a visible point needs, one for the
// directional light and one for each spot cone or cube face that reaches it.
// Shared by the compute shader that marks them all and by the fragment shader
// that reports one of them.

#ifndef VIRTUAL_SHADOW_REQUESTS_GLSL_
#define VIRTUAL_SHADOW_REQUESTS_GLSL_

#include <view_projection.glsl>
#include <shadow_cube_face.glsl>
#include <virtual_shadow_level.glsl>

// A row per light, from VirtualShadowLocalLights.rowsTexture. The first four
// texels of a spot light are the world to its clip space. The first of a point
// light is its position, and how far it reaches. In the last, x is the light's
// first map, y the half width of a map at a distance of 1, z the radius of the
// filter on a map, and w whether it is a point light.
uniform highp sampler2D local_lights;

// The depth of the nearest translucent surface, a texel per block. The opaque
// depth prepass leaves those out.
uniform highp sampler2D translucent_depth;

uniform VirtualShadowRequestInfo {
  // View space (right, up, forward) to light space, and to the world.
  highp mat4 view_to_light;
  highp mat4 view_to_world;
  // xy the projection scale, zw the block jitter in UV.
  highp vec4 projection;
  // xyz the projection offset (see view_projection.glsl), w the far depth.
  highp vec4 offset;
  // As light_space_matrix[1] in virtual_shadow.glsl.
  highp vec4 grid;
  highp vec4 pixel;
  highp vec4 eye;
  // x the rows of local_lights, y whether the primary directional light has
  // pages, z how far its filter reaches in the world, w the depth where the
  // shadows of directional lights end.
  highp vec4 lights;
  // xy the blocks across the screen, z the frame, w whether translucent_depth
  // holds anything.
  highp vec4 blocks;
  // View space to light space for the directional lights after the primary one.
  // Only x and y count, so the z of each column holds the eye in light space, how
  // far the filter reaches and whether the light has pages.
  highp mat4 suns[3];
  // x the local maps that are not small, y those that are.
  highp vec4 maps;
}
info;

// The most directional lights with pages.
const int kVirtualShadowMaxSuns = 4;

// A page wanted at one level of a map.
struct VirtualShadowRequest {
  float map;
  float level;
  // Light-space units for the directional light, a fraction of the map for the
  // others, and the same for how far the filter reaches around it.
  highp vec2 position;
  highp float reach;
  bool wanted;
};

// What directional light [index] asks for, 0 the primary one.
VirtualShadowRequest RequestSun(int index, highp vec3 view) {
  highp mat4 to_light = info.view_to_light;
  highp float width = VirtualShadowPixelWidth(info.pixel, info.eye, view.z);
  // The eye, the filter's reach and whether the light has pages.
  highp vec4 sun = vec4(info.eye.xy, info.lights.zy);
  if (index == 0) {
    width = max(width, info.pixel.z);
  } else {
    if (index == 1) to_light = info.suns[0];
    if (index == 2) to_light = info.suns[1];
    if (index == 3) to_light = info.suns[2];
    sun = vec4(to_light[0].z, to_light[1].z, to_light[2].z, to_light[3].z);
  }
  highp vec2 position = (to_light * vec4(view, 1.0)).xy;
  VirtualShadowRequest request;
  request.map =
      index == 0 ? 0.0 : kVirtualShadowFirstSunMap + float(index - 1);
  request.level =
      VirtualShadowLevel(width, position - sun.xy, info.grid.y, info.grid.x);
  request.position = position;
  request.reach = sun.z;
  // Past their end nothing reads the pages. A view to the horizon would ask for
  // thousands.
  request.wanted = sun.w > 0.5 && view.z < info.lights.w;
  return request;
}

VirtualShadowRequest RequestLocal(float map, highp vec2 uv, highp float depth,
                                  highp float half_width, highp float radius,
                                  highp float pixel_width) {
  VirtualShadowRequest request;
  request.map = map;
  request.position = uv;
  request.reach = radius;
  request.level = VirtualShadowLocalLevel(
      map, VirtualShadowLocalWidth(pixel_width, depth, half_width, radius));
  request.wanted = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
  return request;
}

VirtualShadowRequest RequestSpot(highp mat4 matrix, highp vec4 map,
                                 highp vec3 world, highp float pixel_width) {
  highp vec4 clip = matrix * vec4(world, 1.0);
  highp float depth = max(clip.w, 1e-4);
  VirtualShadowRequest request =
      RequestLocal(map.x, clip.xy / depth * 0.5 + 0.5, depth, map.y, map.z,
                   pixel_width);
  request.wanted = request.wanted && clip.w > 0.0 && clip.z >= 0.0 &&
      clip.z <= clip.w;
  return request;
}

VirtualShadowRequest RequestPoint(highp vec4 light, highp vec4 map,
                                  highp vec3 world, highp float pixel_width) {
  highp vec3 from_light = world - light.xyz;
  float face = ShadowCubeFace(from_light);
  highp vec3 local = ShadowCubeFaceVector(face, from_light);
  highp float depth = max(local.z, 1e-4);
  VirtualShadowRequest request =
      RequestLocal(map.x + face, local.xy / depth * 0.5 + 0.5, depth, map.y,
                   map.z, pixel_width);
  request.wanted = request.wanted && local.z <= light.w;
  return request;
}

// The view-space point at [uv] with view depth [depth].
highp vec3 RequestViewPosition(highp vec2 uv, highp float depth) {
  return ViewPositionFromUv(uv, depth, info.projection.xy, info.offset.xyz);
}

// What the light in row [index] of local_lights asks for at [world].
VirtualShadowRequest RequestLight(int index, highp vec3 world,
                                  highp float pixel_width) {
  highp vec4 first = texelFetch(local_lights, ivec2(0, index), 0);
  highp vec4 map = texelFetch(local_lights, ivec2(4, index), 0);
  VirtualShadowRequest request;
  if (map.w > 0.5) {
    request = RequestPoint(first, map, world, pixel_width);
  } else {
    request = RequestSpot(mat4(first,
                               texelFetch(local_lights, ivec2(1, index), 0),
                               texelFetch(local_lights, ivec2(2, index), 0),
                               texelFetch(local_lights, ivec2(3, index), 0)),
                          map, world, pixel_width);
  }
  return request;
}

bool RequestIsVisible(highp float depth) {
  return depth > 0.0 && depth < info.offset.w;
}

// The depth of the translucent surface in the block at [block_uv], or 0 where
// there is none in front of [opaque_depth]. It was drawn with the jitter on.
highp float RequestTranslucentDepth(highp vec2 block_uv,
                                    highp float opaque_depth) {
  highp float depth = textureLod(translucent_depth, block_uv, 0.0).r;
  return info.blocks.w > 0.5 && depth < opaque_depth ? depth : 0.0;
}

#endif  // VIRTUAL_SHADOW_REQUESTS_GLSL_
