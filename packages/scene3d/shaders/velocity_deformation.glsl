// How a mesh deforms in its vertex stage, now and in the frame before, for the
// motion vector vertex shaders.

#ifdef FLUTTER_SCENE_MORPH_TARGETS
#include <flutter_scene_morph.glsl>

// The MorphInfo of the frame before.
uniform PreviousMorphInfo {
  vec4 morph_params;
  vec4 morph_pairs[kMaxMorphTargets];
}
previous_morph_info;

vec3 PreviousMorphedPosition(vec3 base_position) {
  vec3 result = base_position;
  int count = int(previous_morph_info.morph_params.x);
  for (int i = 0; i < kMaxMorphTargets; i++) {
    if (i >= count) {
      break;
    }
    result += previous_morph_info.morph_pairs[i].y *
        MorphDelta(int(previous_morph_info.morph_pairs[i].x), gl_VertexIndex);
  }
  return result;
}
#else
#define MorphedPosition(base_position) (base_position)
#define PreviousMorphedPosition(base_position) (base_position)
#endif

#ifdef FLUTTER_SCENE_SWAY
#include <surface_sway.glsl>

uniform VelocitySwayInfo {
  vec4 shape;
  vec4 wind;
  vec4 up;
  vec4 time;  // x: now, y: the frame before.
}
sway_info;

// model is what placed the mesh.
vec3 Swayed(vec3 world_position, mat4 model, float time) {
  return world_position +
         SurfaceSwayOffset(world_position, model[3].xyz,
                           SurfaceSwayUp(mat3(model), sway_info.up),
                           sway_info.shape, sway_info.wind, time);
}
#endif
