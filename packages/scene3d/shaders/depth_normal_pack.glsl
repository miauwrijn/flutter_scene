// The two normals the depth prepass keeps in the green and blue channels of
// its fp32 target: the smooth one a surface is shaded with, and the flat one of
// the triangle itself, for whatever reasons about where the surface is rather
// than how it looks. Requires material_varyings.glsl.
//
// Both are view space and octahedral. A channel is a whole number of 2^-23:
// the smooth component in steps of 2^-15, plus -127 to 127 for the flat one.
// So a reader of the channel as it is gets the smooth normal, within 2^-15,
// and surface_cache_screen.glsl unpacks both. With both small parts 0 the flat
// normal is the smooth one, which is also what a plain normal reads as when it
// is written in steps of 2^-15 (canvas_world_encoding.dart).

// Flat normals nearer the smooth one than this cosine (1 degree) are taken to be
// it, which keeps flat surfaces exact and rounding in the derivatives of a very
// large triangle out of the result. It has to stay below the nudge in
// DirectionBin(), or shallow relief would pick the patch.
const float kFlatNormalSame = 0.99985;

// The normal of the triangle's plane in world space, toward the viewer, or
// zero for a triangle seen edge on. [camera_forward] is only read when
// [orthographic]. Takes derivatives, so call it before any branch or discard,
// and it has no early return, after which Direct3D reads them as zero.
highp vec3 FlatWorldNormal(highp vec3 camera_forward, bool orthographic) {
  highp vec3 dx = dFdx(v_viewvector);
  highp vec3 dy = dFdy(v_viewvector);
  // Scaled first, or up close their product would underflow.
  highp float scale = max(max(length(dx), length(dy)), 1e-20);
  highp vec3 n = cross(dx / scale, dy / scale);
  highp float size = length(n);
  highp vec3 to_viewer = orthographic ? -camera_forward : v_viewvector;
  highp float side = dot(n, to_viewer) < 0.0 ? -1.0 : 1.0;
  return size < 1e-6 ? vec3(0.0) : n * (side / size);
}

highp vec2 DepthNormalOct(highp vec3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  return n.z >= 0.0 ? n.xy
                    : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0,
                                               n.y >= 0.0 ? 1.0 : -1.0);
}

// The channels for the unit world normals [smooth_normal] and [flat_normal],
// given the view's axes in world space. A zero [flat_normal] means there is
// none.
highp vec2 PackDepthNormals(highp vec3 smooth_normal, highp vec3 flat_normal,
                            highp vec3 right, highp vec3 up,
                            highp vec3 forward) {
  highp vec3 n = vec3(dot(smooth_normal, right), dot(smooth_normal, up),
                      dot(smooth_normal, forward));
  highp vec2 packed = floor(DepthNormalOct(n) * 32767.0 + 0.5) * 256.0;
  if (dot(flat_normal, flat_normal) > 0.5 &&
      dot(flat_normal, smooth_normal) < kFlatNormalSame) {
    n = vec3(dot(flat_normal, right), dot(flat_normal, up),
             dot(flat_normal, forward));
    highp vec2 low = floor(DepthNormalOct(n) * 127.0 + 0.5);
    if (low == vec2(0.0)) low.x = 1.0;
    packed += low;
  }
  return packed / 8388608.0;
}
