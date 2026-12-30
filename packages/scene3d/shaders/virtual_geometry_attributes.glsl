// Reads the packed vertices and triangles that VirtualGeometryTables writes, a
// vertex in five words and a triangle in two.
//
// Include virtual_geometry_common.glsl and virtual_geometry_tables.glsl, and
// define VertexWord and TriangleWord first.
const int kVertexWords = 5;
const int kTriangleWords = 2;
// A voxel brick takes the room of four triangles.
const int kBrickTriangles = 4;

struct PackedTriangle {
  ivec3 v;
  // For half of a voxel's square, 1 + c0 + 4 c1 + 16 c2 with the corners it
  // spans, and its single vertex in all of v. Otherwise 0.
  int code;
  // Half the size of the voxel, in steps of the mesh.
  int voxel_size;
};

PackedTriangle TriangleAt(int t) {
  uint a = TriangleWord(t * kTriangleWords);
  uint b = TriangleWord(t * kTriangleWords + 1);
  PackedTriangle r;
  ivec3 v = ivec3(int(a));
  r.code = r.voxel_size = 0;
  if ((b >> 31u) != 0u) {
    r.code = int(b & 127u);
    r.voxel_size = int((b >> 8u) & 0xFFFFu);
  } else {
    // The lowest vertex, how far the next two lie from it, and its corner.
    v.y += int(b & 16383u);
    v.z += int((b >> 14u) & 16383u);
    uint low = (b >> 28u) & 3u;
    v = low == 0u ? v : (low == 1u ? v.zxy : v.yzx);
  }
  r.v = v;
  return r;
}

// A vertex on the grid of its mesh, (origin, step). The step is a power of two,
// so meshes that share a vertex place it alike.
vec3 GridPosition(vec4 grid, int v) {
  uint a = VertexWord(v * kVertexWords);
  uint b = VertexWord(v * kVertexWords + 1);
  return grid.xyz + vec3(float(a & 0x1FFFFFu),
                         float((a >> 21u) | ((b & 1023u) << 11u)),
                         float((b >> 10u) & 0x1FFFFFu)) * grid.w;
}

vec3 VertexPosition(int mesh, int v) {
  return GridPosition(MeshTexel(mesh * kMeshTexels + 3), v);
}

vec2 UvAt(int mesh, int v) {
  vec4 uv = MeshTexel(mesh * kMeshTexels + 4);
  uint word = VertexWord(v * kVertexWords + 4);
  return uv.xy + vec2(float(word & 0xFFFFu), float(word >> 16u)) * uv.zw;
}

vec3 UnpackNormal(float packed) {
  vec2 e = vec2(floor(packed / 4096.0), mod(packed, 4096.0)) / 4095.0 * 2.0 -
           1.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0,
                                    n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

// Half the size of the voxel that a triangle belongs to.
float VoxelHalfSize(int mesh, PackedTriangle triangle) {
  return float(triangle.voxel_size) * MeshTexel(mesh * kMeshTexels + 6).z;
}

// Position and packed normal, then uv, packed color, and packed tangent.
void VertexAt(int mesh, int v, out vec4 p0, out vec4 p1) {
  vec4 uv = MeshTexel(mesh * kMeshTexels + 4);
  uint c = VertexWord(v * kVertexWords + 2);
  uint d = VertexWord(v * kVertexWords + 3);
  uint e = VertexWord(v * kVertexWords + 4);
  p0 = vec4(VertexPosition(mesh, v), float(c & 0xFFFFFFu));
  p1 = vec4(uv.x + float(e & 0xFFFFu) * uv.z, uv.y + float(e >> 16u) * uv.w,
            float(d & 0xFFFFFFu), float((c >> 24u) | ((d >> 24u) << 8u)));
}

// The second texture channel, which lies after the mesh's triangles.
vec2 SecondUvAt(int mesh, int v) {
  vec4 at = MeshTexel(mesh * kMeshTexels + 6);
  if (at.y < 0.5) return vec2(0.0);
  vec4 uv = MeshTexel(mesh * kMeshTexels + 5);
  int first = UnpackIndex(MeshTexel(mesh * kMeshTexels).z);
  uint word = TriangleWord(UnpackIndex(at.x) * kTriangleWords + v - first);
  return uv.xy + vec2(float(word & 0xFFFFu), float(word >> 16u)) * uv.zw;
}

// The tangent packed as an angle around a normal, and the bitangent's sign in
// w. That is 0 where there is none.
vec4 TangentAt(vec3 n, float bits) {
  uint code = uint(bits + 0.5);
  if ((code & 0x7FFFu) == 0u) return vec4(0.0);
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float b = n.x * n.y * a;
  float angle = float((code & 0x7FFFu) - 1u) / 32767.0 * 6.28318530718;
  return vec4(vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x) * cos(angle) +
                  vec3(b, s + n.y * n.y * a, -n.y) * sin(angle),
              (code & 0x8000u) != 0u ? -1.0 : 1.0);
}

// The first or second texel of a brick.
vec4 BrickTexel(int brick, int i) {
  int o = brick * kTriangleWords + i * 4;
  return uintBitsToFloat(uvec4(TriangleWord(o), TriangleWord(o + 1),
                               TriangleWord(o + 2), TriangleWord(o + 3)));
}
