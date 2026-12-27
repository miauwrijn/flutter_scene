// The depth slope of a surface in a spot light's or cube face's shadow map.

#ifndef PERSPECTIVE_SHADOW_SLOPE_GLSL_
#define PERSPECTIVE_SHADOW_SLOPE_GLSL_

// Analytical receiver-plane depth gradient (dz/du, dz/dv) in spot-tile UV space
// for a perspective shadow matrix `m`, NDC point `proj`, and smooth geometric
// normal `n`. Keeps wide soft-shadow PCF kernels acne-free on tilted surfaces
// without screen-derivative triangle seams. Single-return so the surrounding
// punctual loop emits no nested do/break loop.
highp vec2 PerspectiveReceiverPlaneDepthSlope(highp mat4 m, highp vec3 proj,
                                              vec3 n) {
  highp vec2 slope = vec2(0.0);
  highp vec3 r0 = vec3(m[0][0], m[1][0], m[2][0]);
  highp vec3 r1 = vec3(m[0][1], m[1][1], m[2][1]);
  highp vec3 r2 = vec3(m[0][2], m[1][2], m[2][2]);
  highp vec3 r3 = vec3(m[0][3], m[1][3], m[2][3]);
  highp vec3 gu = 0.5 * (r0 - proj.x * r3);
  highp vec3 gv = 0.5 * (r1 - proj.y * r3);
  highp vec3 gz = r2 - proj.z * r3;
  highp float det = dot(cross(gu, gv), n);
  if (abs(det) > 1e-6) {
    slope = clamp(
        vec2(dot(cross(gz, gv), n), dot(cross(gu, gz), n)) / det,
        vec2(-2.0), vec2(2.0));
  }
  return slope;
}

#endif  // PERSPECTIVE_SHADOW_SLOPE_GLSL_
