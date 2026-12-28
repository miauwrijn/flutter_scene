// The movement of a SurfaceSway, for vertex shaders and compute shaders alike.
#ifndef SURFACE_SWAY_GLSL_
#define SURFACE_SWAY_GLSL_

// What a point's height above the origin is measured along, as SurfaceSwayOffset
// takes it. model is what places the mesh. up is (the direction in the mesh that
// is up, or zero for the world's up; 1 where the world's up is z, or 0 for y).
//
// Along a direction of the mesh the height is the one above the mesh's own
// ground plane, so that a mesh slanted to follow a slope is at rest all along
// its foot.
vec4 SurfaceSwayUp(mat3 model, vec4 up) {
  vec3 world_up = up.w > 0.5 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
  if (dot(up.xyz, up.xyz) < 0.5) return vec4(world_up, up.w);
  vec3 across = cross(model[1], model[2]);
  float volume = dot(model[0], across);
  if (volume == 0.0) return vec4(world_up, up.w);
  vec3 normal = across * up.x + cross(model[2], model[0]) * up.y +
                cross(model[0], model[1]) * up.z;
  return vec4(normal * (length(model * up.xyz) / volume), up.w);
}

// How far a point has swayed. origin is where the surface is anchored, and up
// comes from SurfaceSwayUp.
//
// shape is (the most it moves, the height above the origin where it starts to
// move, the height over which that grows to the full amount, turbulence). wind
// is (direction over the ground, radians a second, radians a unit).
vec3 SurfaceSwayOffset(vec3 point, vec3 origin, vec4 up, vec4 shape, vec4 wind,
                       float time) {
  if (shape.x <= 0.0) return vec3(0.0);
  bool z_up = up.w > 0.5;
  vec2 ground = z_up ? point.xy : point.xz;
  float height =
      clamp((dot(point - origin, up.xyz) - shape.y) / shape.z, 0.0, 1.0);
  float phase = time * wind.z - dot(ground, wind.xy) * wind.w;
  float gust = (sin(phase) + shape.w * sin(2.7 * phase + 1.3)) /
               (1.0 + shape.w);
  vec2 moved = wind.xy * (shape.x * height * height * (0.5 + 0.5 * gust));
  return z_up ? vec3(moved, 0.0) : vec3(moved.x, 0.0, moved.y);
}

#endif
