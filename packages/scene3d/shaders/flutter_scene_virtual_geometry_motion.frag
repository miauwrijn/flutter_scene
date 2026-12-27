// Puts the motion of virtual geometry over that of the other surfaces, in the
// form flutter_scene_linear_depth_velocity.frag writes.
precision highp float;

uniform GeometryMotionInfo {
  // x 1 when motion_below holds anything.
  vec4 info;
}
motion_info;

// xy the motion beyond the camera's, z 1 on a surface that moved, w its depth.
uniform highp sampler2D geometry_motion;
uniform highp sampler2D motion_below;
uniform highp sampler2D linear_depth;

in vec2 v_uv;

out vec4 frag_velocity;

void main() {
  frag_velocity = motion_info.info.x > 0.5
      ? textureLod(motion_below, v_uv, 0.0) : vec4(0.0);
  ivec2 size = textureSize(geometry_motion, 0);
  vec4 motion = texelFetch(
      geometry_motion, clamp(ivec2(v_uv * vec2(size)), ivec2(0), size - 1), 0);
  bool is_in_front =
      textureLod(linear_depth, v_uv, 0.0).r >= motion.w * 0.999;
  if (motion.z > 0.5 && is_in_front) {
    frag_velocity = vec4(motion.xy, 1.0, 1.0);
  }
}
