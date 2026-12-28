// What the virtual geometry kernels share. The selections match
// VirtualGeometryReference, which the tests compare them to.
//
// The tables are vec4 texels. Counts are exact floats, vertex and triangle
// indices are packed bits (virtual_geometry_index.glsl).
//   meshes     7: (first cluster, clusters, first vertex, first triangle),
//                 (material, finest error, levels, root node),
//                 bounding sphere, position grid (origin, step),
//                 uv grid (origin, step), the second channel's, (its first
//                 triangle, whether it has one, voxel step, the first
//                 triangle of the joints)
//   clusters   7: bounds, error sphere, parent error sphere,
//                 (error, parent error, first triangle, triangles),
//                 normal cone or bricks, two texels of group spheres
//   instances  5: rows of the transform, (kind, mesh or assembly, reach,
//                 1 + first joint or 0), (tint, draw distance)
//   assemblies 2: (part, far mesh, first placement, placements),
//                 (part radius, root node, -, -)
//   placements 6: rows of the transform, (shade, -, -, -), group sphere,
//                 (group error, -, -, -)
//   drawables  5: rows of the world transform,
//                 (instance, placement, or -1 for none and -2 - first joint
//                 where it is posed, mesh, its page's tag),
//                 (the instance's origin, reach)
//   materials  3: (its mask or -1, whether it shows both sides, 1 + where its
//                 height map starts among the masks or 0, -), and the shape and
//                 the wind of its sway
// A reach is how far a material may move a surface from where it was baked.
layout(std430) buffer;

#include <virtual_geometry_index.glsl>

const float kInfiniteError = 1e30;
const int kMeshTexels = 7;
const int kClusterTexels = 7;
const int kInstanceTexels = 5;
const int kAssemblyTexels = 2;
const int kPlacementTexels = 6;
const int kDrawableTexels = 6;
const int kMaterialTexels = 4;

#include <virtual_geometry_counters.glsl>

uniform GeometryViewInfo {
  mat4 view_projection;
  vec4 planes[6];
  // xyz the eye, w the pixels one unit covers at distance 1.
  vec4 eye;
  // x the error allowed in pixels, y the least distance errors are measured
  // at, z the near plane, w the largest triangle drawn in software, in pixels.
  vec4 rule;
  // The capacity of each list: x instances, y drawables, z software clusters,
  // w hardware clusters.
  vec4 counts;
  // xy the target's size, z the frame's index, which moves the dither, or -1
  // when nothing averages frames, w the time in seconds.
  vec4 target;
}
view;

// The clusters of the software rasterizer, of the hardware one, and those that
// the first occlusion pass held back share a buffer.
int HardwareList() { return int(view.counts.z); }
int OccludedList() { return int(view.counts.z) + int(view.counts.w); }

// The largest scale of a transform.
float ScaleOf(vec4 r0, vec4 r1, vec4 r2) {
  float s = 0.0;
  for (int c = 0; c < 3; c++) {
    s = max(s, r0[c] * r0[c] + r1[c] * r1[c] + r2[c] * r2[c]);
  }
  return sqrt(s);
}

vec3 Apply(vec4 r0, vec4 r1, vec4 r2, vec3 p) {
  return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w,
              dot(r2.xyz, p) + r2.w);
}

vec4 SphereThrough(vec4 r0, vec4 r1, vec4 r2, float scale, vec4 s) {
  return vec4(Apply(r0, r1, r2, s.xyz), s.w * scale);
}

// A sphere around everything in one that moves up to reach.
vec4 Grown(vec4 sphere, float reach) {
  return vec4(sphere.xyz, sphere.w + reach);
}

// How much of a height map shows, by the pixels between its lowest and highest
// point. Under kLeastRelief it moves nothing a view can see, and the clusters
// it would move are drawn as they are.
const float kLeastRelief = 2.0;
float ReliefShown(float pixels) {
  return clamp(pixels / kLeastRelief - 1.0, 0.0, 1.0);
}

// The transform that applies b and then a.
void Compose(vec4 a0, vec4 a1, vec4 a2, vec4 b0, vec4 b1, vec4 b2,
             out vec4 o0, out vec4 o1, out vec4 o2) {
  mat3 b = mat3(b0.x, b1.x, b2.x, b0.y, b1.y, b2.y, b0.z, b1.z, b2.z);
  vec3 bt = vec3(b0.w, b1.w, b2.w);
  o0 = vec4(a0.xyz * b, dot(a0.xyz, bt) + a0.w);
  o1 = vec4(a1.xyz * b, dot(a1.xyz, bt) + a1.w);
  o2 = vec4(a2.xyz * b, dot(a2.xyz, bt) + a2.w);
}

#ifdef VIRTUAL_GEOMETRY_PAGES
#include <virtual_geometry_pages.glsl>
#else
float PageTag() { return 0.0; }
void SetPage(float tag) {}

// Toward the eye, not normalized.
vec3 ToEye(vec3 p) { return view.eye.xyz - p; }

// The pixels one unit covers at a point.
float PixelsAt(vec3 p) { return view.eye.w / length(ToEye(p)); }

// The pixels an error covers at the nearest point of a sphere.
float Projected(float error, vec4 s) {
  if (error <= 0.0) return 0.0;
  float d = length(s.xyz - view.eye.xyz) - s.w;
  return error * view.eye.w / max(d, view.rule.y);
}

bool Outside(vec4 s) {
  // Without a return in the loop, which the WGSL translator cannot place.
  float nearest = 1e30;
  for (int k = 0; k < 6; k++) {
    vec4 p = view.planes[k];
    nearest = min(nearest, dot(p.xyz, s.xyz) + p.w);
  }
  return nearest < -s.w;
}

// Whether a cone of normals in a sphere faces away from the eye everywhere.
bool FacesAway(vec4 s, vec3 axis, float sine) {
  vec3 v = s.xyz - view.eye.xyz;
  return dot(v, axis) - s.w >= sine * (length(v) + s.w);
}
#endif

// Whether a sphere lies wholly past the near plane.
bool PastNear(vec4 s) {
  return length(s.xyz - view.eye.xyz) - s.w >= view.rule.z * 2.0;
}

// Whether a cluster's triangles are small enough to draw a lane each.
bool IsSoftware(vec4 s, float reach, float triangles) {
  float d = length(s.xyz - view.eye.xyz) - s.w - reach;
  if (d < view.rule.z * 2.0) return false;
  float span = 2.0 * s.w * view.eye.w / d;
  return span / sqrt(max(triangles, 1.0)) <= view.rule.w;
}

// The sphere around 16 triangles or bricks of a cluster, relative to the
// cluster's bounds, 6 bits a component. A negative code has none.
const int kGroupTriangles = 16;
const int kClusterGroups = 8;
vec4 GroupSphere(vec4 bounds, float code) {
  uint q = uint(code);
  vec3 c = vec3(float(q & 63u), float((q >> 6u) & 63u),
                float((q >> 12u) & 63u)) / 31.5 - 1.0;
  return vec4(bounds.xyz + c * bounds.w, float(q >> 18u) / 62.0 * bounds.w);
}

// A cluster whose fifth texel is past this in w holds voxel bricks there,
// (first brick, bricks, -, w), instead of a normal cone.
const float kBrickMarker = 2.5;
