// The faces of a point light's shadow cube.

#ifndef SHADOW_CUBE_FACE_GLSL_
#define SHADOW_CUBE_FACE_GLSL_

// The face [direction] from the light falls on: +X, -X, +Y, -Y, +Z, -Z.
float ShadowCubeFace(highp vec3 direction) {
  highp vec3 size = abs(direction);
  return size.x >= size.y && size.x >= size.z
             ? (direction.x >= 0.0 ? 0.0 : 1.0)
         : size.y >= size.z ? (direction.y >= 0.0 ? 2.0 : 3.0)
                            : (direction.z >= 0.0 ? 4.0 : 5.0);
}

// Turns [v] from the world into the frame of [face]: right, up, and away from
// the light.
highp vec3 ShadowCubeFaceVector(float face, highp vec3 v) {
  return face < 0.5   ? vec3(v.z, v.y, v.x)
         : face < 1.5 ? vec3(-v.z, v.y, -v.x)
         : face < 2.5 ? vec3(v.x, v.z, v.y)
         : face < 3.5 ? vec3(-v.x, v.z, -v.y)
         : face < 4.5 ? vec3(-v.x, v.y, v.z)
                      : vec3(v.x, v.y, -v.z);
}

#endif  // SHADOW_CUBE_FACE_GLSL_
