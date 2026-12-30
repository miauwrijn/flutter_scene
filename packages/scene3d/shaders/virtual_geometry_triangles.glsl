// The tables a rasterizer reads, and the corners and masks of triangles.
layout(local_size_x = 64) in;
#include <virtual_geometry_common.glsl>
#include <virtual_geometry_tables.glsl>

// Vertices, and then triangles.
layout(binding = 1) readonly buffer Geometry { uint w[]; } geometry;
layout(binding = 2) readonly buffer Drawables { vec4 t[]; } drawables;
layout(binding = 3) readonly buffer ClusterLists { vec4 t[]; } lists;
// The pyramid of virtual_geometry_occlusion.glsl, then the depth of every pixel,
// then the id of what it sees.
// A kernel that uses only one of these two leaves the other out, since it counts
// toward the storage buffers a stage may bind.
#ifndef VIRTUAL_GEOMETRY_NO_SCREEN
layout(binding = 4) buffer Screen { uint d[]; } screen;
#endif
#ifndef VIRTUAL_GEOMETRY_NO_COUNTERS
layout(binding = 5) buffer Counters { uint n[]; } counters;
#endif

uint VertexWord(int i) { return geometry.w[i]; }
uint TriangleWord(int i) {
  return geometry.w[int(table_info.surfaces.w) + i];
}

#include <virtual_geometry_attributes.glsl>
#include <surface_sway.glsl>

int DepthWord(int pixel) { return int(table_info.frame.x) + pixel; }

int MaskOf(int mesh) {
  int material = int(MeshTexel(mesh * kMeshTexels + 1).x + 0.5);
  float mask = MaterialTexel(material * kMaterialTexels).x;
  return mask < -0.5 ? -1 : int(mask + 0.5);
}

// Whether a mask is set at a coordinate, repeating. A mask is a header, (offset,
// side, uv scale, -), and then its bits.
bool MaskBit(int mask, vec2 uv) {
  vec4 header = MaskTexel(mask);
  int side = int(header.y + 0.5);
  ivec2 p = clamp(ivec2(fract(uv * header.z) * float(side)), ivec2(0),
                  ivec2(side - 1));
  int bit = p.y * side + p.x;
  float bits = MaskTexel(int(header.x + 0.5) + (bit >> 6))[(bit >> 4) & 3];
  return ((int(bits + 0.5) >> (bit & 15)) & 1) != 0;
}

// Narrows a row of pixels to those whose centers can pass the three edges of a
// triangle. The callers still test each pixel, so guard only has to cover
// rounding.
void SpanClip(vec2 a, vec2 b, vec2 c, float py, float inv, vec3 dx,
              float guard, inout float first, inout float last) {
  float px = first + 0.5, from = first, least = 1e-3 * abs(inv);
  vec3 e;
  e.x = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv;
  e.y = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv;
  e.z = 1.0 - e.x - e.y;
  for (int k = 0; k < 3; k++) {
    // An edge nearly level with the row could cross it anywhere.
    if (abs(dx[k]) < least) continue;
    float edge = -e[k] / dx[k];
    if (dx[k] > 0.0) {
      first = max(first, from + ceil(edge - guard));
    } else {
      last = min(last, from + floor(edge + guard));
    }
  }
}

// The corner of a voxel's square, which faces the eye, covers the voxel, and is
// at least a pixel across.
vec3 VoxelCorner(vec3 center, int corner, float half_size) {
  vec2 c = vec2(corner == 1 || corner == 2 ? 1.0 : -1.0,
                corner >= 2 ? 1.0 : -1.0);
  vec3 to_eye = normalize(ToEye(center));
  vec3 right = vec3(-to_eye.y, to_eye.x, 0.0);
  float len = length(right.xy);
  right = len < 1e-3 ? vec3(1.0, 0.0, 0.0) : right / len;
  vec3 up = cross(to_eye, right);
  float extent = max(half_size, 0.6 / PixelsAt(center)) * 1.75;
  return center + (c.x * right + c.y * up) * extent;
}

// How far a point of a drawable has swayed at a time.
vec3 SwayAt(int drawable, vec3 point, float time) {
  int o = drawable * kDrawableTexels;
  vec4 anchor = drawables.t[o + 4];
  if (anchor.w <= 0.0) return vec3(0.0);
  int mesh = int(drawables.t[o + 3].z + 0.5);
  int m = int(MeshTexel(mesh * kMeshTexels + 1).x + 0.5) * kMaterialTexels;
  return SurfaceSwayOffset(point, anchor.xyz, drawables.t[o + 5],
                           MaterialTexel(m + 1), MaterialTexel(m + 2), time);
}

// Where the joints of a drawable start, or below 0 without any.
int FirstJoint(int drawable) {
  return int(floor(-drawables.t[drawable * kDrawableTexels + 3].y + 0.5)) - 2;
}

const int kInfluenceWords = 4;
// The run of a vertex that no morph target moves.
const uint kNoRun = 0x80000000u;
const int kMostTargets = 256;
const int kJointWords = 24;

vec4 JointRow(int word) {
  int at = int(table_info.frame.w) + word;
  return uintBitsToFloat(uvec4(geometry.w[at], geometry.w[at + 1],
                               geometry.w[at + 2], geometry.w[at + 3]));
}

// The first word of a vertex's joints: two pairs of them, their weights, and the
// run of its morph targets, counted from the mesh's first joints.
int InfluenceWord(int mesh, int v) {
  int first = UnpackIndex(MeshTexel(mesh * kMeshTexels).z);
  return UnpackIndex(MeshTexel(mesh * kMeshTexels + 6).w) * kTriangleWords +
         (v - first) * kInfluenceWords;
}

// The signed parts of a word, of so many bits each.
vec3 SignedParts(uint word, int bits) {
  int low = 32 - bits;
  return vec3(float(int(word << uint(low)) >> low),
              float(int(word << uint(low - bits)) >> low),
              float(int(word << uint(low - 2 * bits)) >> low));
}

// How far the morph targets move a vertex at rest and turn its normal, in this
// frame (0) or the last (1).
void MorphAt(int mesh, int v, int first_joint, int frame, out vec3 position,
             out vec3 normal) {
  position = normal = vec3(0.0);
  uint run = TriangleWord(InfluenceWord(mesh, v) + 3);
  if (run == kNoRun) return;
  int at = (UnpackIndex(MeshTexel(mesh * kMeshTexels + 6).w) + int(run)) *
           kTriangleWords;
  bool more = true;
  for (int i = 0; i < kMostTargets && more; i++) {
    uint a = TriangleWord(at + 2 * i), b = TriangleWord(at + 2 * i + 1);
    // The weights lie before the joints, that of the first target last.
    vec4 weight = JointRow(first_joint * kJointWords - 4 * int(b >> 24u) - 4);
    position += SignedParts(a, 10) * (frame == 0 ? weight.x : weight.y);
    normal += SignedParts(b, 8) * weight.z;
    more = (a >> 31u) == 0u;
  }
}

// The transform from rest to the world of a vertex that joints move, in this
// frame (0) or the last (1).
void PoseAt(int mesh, int v, int first_joint, int frame, out vec4 r0,
            out vec4 r1, out vec4 r2) {
  int at = InfluenceWord(mesh, v);
  uint weights = TriangleWord(at + 2);
  r0 = r1 = r2 = vec4(0.0);
  for (int k = 0; k < 4; k++) {
    float weight = float((weights >> uint(8 * k)) & 255u) / 255.0;
    if (weight <= 0.0) continue;
    uint pair = TriangleWord(at + (k >> 1));
    int joint = int((pair >> uint(16 * (k & 1))) & 0xFFFFu);
    int o = (first_joint + joint) * kJointWords + frame * 12;
    r0 += JointRow(o) * weight;
    r1 += JointRow(o + 4) * weight;
    r2 += JointRow(o + 8) * weight;
  }
}

// The world position of a corner of a triangle, with its uv and vertex.
vec3 CornerAt(int drawable, int triangle, int c, out vec2 uv, out vec4 p0,
              out vec4 p1) {
  int o = drawable * kDrawableTexels;
  vec4 r0 = drawables.t[o], r1 = drawables.t[o + 1], r2 = drawables.t[o + 2];
  int mesh = int(drawables.t[o + 3].z + 0.5);
  PackedTriangle tri = TriangleAt(triangle);
  VertexAt(mesh, tri.v[c], p0, p1);
  uv = p1.xy;
  int first_joint = FirstJoint(drawable);
  if (first_joint >= 0) {
    vec3 moved, turned;
    MorphAt(mesh, tri.v[c], first_joint, 0, moved, turned);
    p0.xyz += moved;
    PoseAt(mesh, tri.v[c], first_joint, 0, r0, r1, r2);
  }
  vec3 w = Apply(r0, r1, r2, p0.xyz);
  w += SwayAt(drawable, w, view.target.w);
  if (tri.code != 0) {
    w = VoxelCorner(w, ((tri.code - 1) >> (2 * c)) & 3,
                    VoxelHalfSize(mesh, tri) * ScaleOf(r0, r1, r2));
  }
  return w;
}

// Which side of a drawable's triangles its material leaves out: 1 the back, -1
// what is the back in a mirrored drawable, 0 neither.
float HiddenSide(int drawable) {
  int o = drawable * kDrawableTexels;
  int mesh = int(drawables.t[o + 3].z + 0.5);
  int material = int(MeshTexel(mesh * kMeshTexels + 1).x + 0.5);
  if (MaterialTexel(material * kMaterialTexels).y > 0.5) return 0.0;
  vec3 r0 = drawables.t[o].xyz, r1 = drawables.t[o + 1].xyz,
       r2 = drawables.t[o + 2].xyz;
  return dot(cross(r0, r1), r2) < 0.0 ? -1.0 : 1.0;
}

// The same for one triangle. The squares of voxels have no back.
float HiddenSideOf(int drawable, int triangle) {
  return TriangleAt(triangle).code != 0 ? 0.0 : HiddenSide(drawable);
}

bool IsHiddenBack(float side, vec3 a, vec3 b, vec3 c) {
  return side != 0.0 &&
         (dot(cross(b - a, c - a), a - view.eye.xyz) > 0.0) == (side > 0.0);
}

// The mask of a triangle, or -1. Voxels have none.
int TriangleMask(int drawable, int triangle) {
  if (TriangleAt(triangle).code != 0) return -1;
  return MaskOf(int(drawables.t[drawable * kDrawableTexels + 3].z + 0.5));
}
