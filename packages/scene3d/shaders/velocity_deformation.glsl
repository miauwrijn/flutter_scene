// How a mesh deforms in its vertex stage, now and in the frame before, for the
// motion vector vertex shaders.

#include <velocity_morph.glsl>

#ifdef FLUTTER_SCENE_SWAY
#include <surface_sway.glsl>

uniform VelocitySwayInfo {
  vec4 shape;
  vec4 wind;
  vec4 time;  // x: now, y: the frame before.
}
sway_info;

vec3 Swayed(vec3 world_position, vec3 origin, float time) {
  return world_position + SurfaceSwayOffset(world_position, origin,
                                            sway_info.shape, sway_info.wind,
                                            time);
}
#endif
