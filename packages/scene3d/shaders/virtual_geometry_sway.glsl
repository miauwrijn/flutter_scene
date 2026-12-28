// Where the wind takes a bounding sphere.
//
// Include virtual_geometry_common.glsl and virtual_geometry_tables.glsl first.
#include <surface_sway.glsl>

// How a drawable sways: its material's shape and wind, and what its height is
// measured along (SurfaceSwayUp).
struct SwayOf {
  vec4 up, shape, wind;
};

SwayOf SwayOfMesh(int mesh, vec4 up) {
  int o = int(MeshTexel(mesh * kMeshTexels + 1).x + 0.5) * kMaterialTexels;
  return SwayOf(up, MaterialTexel(o + 1), MaterialTexel(o + 2));
}

// A sphere around all that is in one at rest. It moves with the wind and grows
// only by how much the wind differs inside it. Growing it by the whole reach
// would make a twig as large as a branch, which hardly anything hides.
//
// anchor is (the instance's origin, reach).
vec4 Swayed(vec4 sphere, vec4 anchor, SwayOf sway) {
  if (anchor.w <= 0.0) return sphere;
  float most = sway.shape.x;
  // The part of the reach that is not the wind's.
  float rest = anchor.w - most;
  if (most <= 0.0 || rest < -1e-4 * most) return Grown(sphere, anchor.w);
  float radius = sphere.w + max(rest, 0.0);
  float at = dot(sphere.xyz - anchor.xyz, sway.up.xyz) - sway.shape.y;
  float spread = radius * length(sway.up.xyz);
  float low = clamp((at - spread) / sway.shape.z, 0.0, 1.0);
  float high = clamp((at + spread) / sway.shape.z, 0.0, 1.0);
  float turbulence = sway.shape.w;
  float gusts = 0.5 * radius * abs(sway.wind.w) *
                (1.0 + 2.7 * turbulence) / (1.0 + turbulence);
  float differs = most * (high * high - low * low + high * high * gusts);
  if (differs >= most) return Grown(sphere, anchor.w);
  vec3 moved = SurfaceSwayOffset(sphere.xyz, anchor.xyz, sway.up, sway.shape,
                                 sway.wind, view.target.w);
  return vec4(sphere.xyz + moved, radius + differs);
}
