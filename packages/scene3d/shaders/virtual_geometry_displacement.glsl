// Moves triangles in and out by a height map while they are drawn.
//
// A triangle becomes a grid with as many segments along each edge as the view
// can show. Pieces of the grid are drawn a lane each. The points on an edge
// depend on that edge alone, so triangles that share it leave no gap.
//
// Include virtual_geometry_triangles.glsl first.
const int kMostSegments = 128;
// The most segments along the edge of a piece.
const int kPieceSegments = 8;

struct HeightMap {
  // Its first texel among the masks, 4 heights to a texel.
  int first;
  ivec2 size;
  int levels;
  float scale, middle, repeat;
  // The pixels of the map along a local unit.
  float density;
};

// Where the height map of a mesh starts among the masks, or -1.
int HeightMapOf(int mesh) {
  int material = int(MeshTexel(mesh * kMeshTexels + 1).x + 0.5);
  return int(MaterialTexel(material * kMaterialTexels).z + 0.5) - 1;
}

HeightMap HeightMapAt(int header) {
  vec4 a = MaskTexel(header), b = MaskTexel(header + 1);
  HeightMap map;
  map.first = int(a.x + 0.5);
  map.size = ivec2(a.yz + 0.5);
  map.levels = int(a.w + 0.5);
  map.scale = b.x;
  map.middle = b.y;
  map.repeat = b.z;
  map.density = b.w;
  return map;
}

int Wrapped(int p, int size) {
  return p - size * int(floor(float(p) / float(size)));
}

// The heights of so many texels of a row next to each other, of which 4 share a
// read.
vec4 HeightRow(int first, ivec2 size, ivec2 p, int count) {
  int row = first * 4 + Wrapped(p.y, size.y) * size.x;
  int at = -1;
  vec4 texel = vec4(0.0), heights = vec4(0.0);
  for (int k = 0; k < count; k++) {
    int i = row + Wrapped(p.x + k, size.x);
    if (i >> 2 != at) {
      at = i >> 2;
      texel = MaskTexel(at);
    }
    heights[k] = texel[i & 3];
  }
  return heights / 65535.0;
}

// Where a level of the map starts, and its size.
int LevelStart(HeightMap map, int level, out ivec2 size) {
  int first = map.first;
  size = map.size;
  for (int l = 0; l < level; l++) {
    first += (size.x * size.y + 3) >> 2;
    size = max(size >> 1, ivec2(1));
  }
  return first;
}

float LevelHeight(HeightMap map, vec2 uv, int level) {
  ivec2 size;
  int first = LevelStart(map, level, size);
  vec2 at = uv * vec2(size) - 0.5;
  ivec2 p = ivec2(floor(at));
  vec2 f = at - vec2(p);
  vec2 low = HeightRow(first, size, p, 2).xy;
  vec2 high = HeightRow(first, size, p + ivec2(0, 1), 2).xy;
  return mix(mix(low.x, low.y, f.x), mix(high.x, high.y, f.x), f.y);
}

// How the height changes along the map at a level, from the texels on either
// side.
vec2 LevelSlope(HeightMap map, vec2 uv, int level) {
  ivec2 size;
  int first = LevelStart(map, level, size);
  vec2 at = uv * vec2(size) - 0.5;
  ivec2 p = ivec2(floor(at));
  vec2 f = at - vec2(p);
  vec2 below = HeightRow(first, size, p - ivec2(0, 1), 2).xy;
  vec4 low = HeightRow(first, size, p - ivec2(1, 0), 4);
  vec4 high = HeightRow(first, size, p + ivec2(-1, 1), 4);
  vec2 above = HeightRow(first, size, p + ivec2(0, 2), 2).xy;
  vec4 across = mix(low, high, f.y);
  vec2 along = mix(high.yz - below, above - low.yz, f.y);
  return vec2(mix(across.z - across.x, across.w - across.y, f.x),
              mix(along.x, along.y, f.x)) * 0.5 * vec2(size);
}

// How far a point moves along its normal, in local units.
float OffsetAt(HeightMap map, vec2 uv, float level) {
  uv = fract(uv * map.repeat);
  int low = int(level);
  float height = LevelHeight(map, uv, low);
  if (level > float(low)) {
    height = mix(height, LevelHeight(map, uv, low + 1), level - float(low));
  }
  return (height - map.middle) * map.scale;
}

// The triangle that LoadSplit read, in local units.
int split_drawable = 0;
HeightMap split_map;
vec3 split_p[3], split_n[3];
vec2 split_uv[3];
vec4 split_r0, split_r1, split_r2;
float split_scale = 1.0, split_pixels = 1.0;
// For the edge across from each corner its segments, and whether it runs
// against the triangle.
int split_segments[3];
bool split_turned[3];

float SplitPixelsAt(vec3 local) {
  return PixelsAt(Apply(split_r0, split_r1, split_r2, local)) * split_scale;
}

bool IsBefore(vec3 a, vec3 b) {
  if (a.x != b.x) return a.x < b.x;
  if (a.y != b.y) return a.y < b.y;
  return a.z < b.z;
}

// Reads a triangle, to split it into segments of so many pixels.
void LoadSplit(int drawable, int triangle, int mesh, int header,
               float pixels) {
  int o = drawable * kDrawableTexels;
  split_drawable = drawable;
  split_map = HeightMapAt(header);
  split_r0 = drawables.t[o];
  split_r1 = drawables.t[o + 1];
  split_r2 = drawables.t[o + 2];
  split_scale = ScaleOf(split_r0, split_r1, split_r2);
  split_pixels = pixels;
  PackedTriangle tri = TriangleAt(triangle);
  for (int c = 0; c < 3; c++) {
    vec4 p0, p1;
    VertexAt(mesh, tri.v[c], p0, p1);
    split_p[c] = p0.xyz;
    split_n[c] = UnpackNormal(p0.w);
    split_uv[c] = p1.xy;
  }
  for (int e = 0; e < 3; e++) {
    int a = e == 2 ? 0 : e + 1, b = 3 - e - a;
    bool turned = IsBefore(split_p[b], split_p[a]);
    int low = turned ? b : a, high = turned ? a : b;
    vec3 along = split_p[high] - split_p[low];
    float most =
        max(SplitPixelsAt(split_p[low]),
            max(SplitPixelsAt(split_p[low] + along * 0.5),
                SplitPixelsAt(split_p[high])));
    // No detail lies between the pixels of the map.
    float texels = length((split_uv[high] - split_uv[low]) * split_map.repeat *
                          vec2(split_map.size));
    float segments = min(length(along) * most / pixels, texels * 2.0);
    split_segments[e] =
        int(clamp(ceil(segments), 1.0, float(kMostSegments)));
    split_turned[e] = turned;
  }
}

vec3 SplitNormal(vec3 n) {
  return dot(n, n) > 1e-12 ? normalize(n) : split_n[0];
}

// The level of the map with a pixel for each segment at a point.
float SplitLevel(vec3 local) {
  float level = log2(max(
      split_map.density * split_pixels / SplitPixelsAt(local), 1.0));
  return min(level, float(split_map.levels - 1));
}

// The world position and the uv of a point of the grid, which has side segments
// to an edge. The parts of at, one for each corner, add up to side.
vec3 SplitPoint(ivec3 at, int side, out vec2 uv) {
  vec3 p, n;
  int e = at.x == 0 ? 0 : (at.y == 0 ? 1 : (at.z == 0 ? 2 : -1));
  if (e >= 0) {
    int a = e == 2 ? 0 : e + 1, b = 3 - e - a;
    int low = split_turned[e] ? b : a, high = split_turned[e] ? a : b;
    // The nearest point that the other triangle has as well.
    float segments = float(split_segments[e]);
    float t = floor(float(at[high]) * segments / float(side) + 0.5) / segments;
    float from = 1.0 - t;
    p = t < 0.5 ? split_p[low] + (split_p[high] - split_p[low]) * t
                : split_p[high] + (split_p[low] - split_p[high]) * from;
    n = split_n[low] * from + split_n[high] * t;
    uv = t < 0.5 ? split_uv[low] + (split_uv[high] - split_uv[low]) * t
                 : split_uv[high] + (split_uv[low] - split_uv[high]) * from;
  } else {
    vec3 w = vec3(at) / float(side);
    p = split_p[0] * w.x + split_p[1] * w.y + split_p[2] * w.z;
    n = split_n[0] * w.x + split_n[1] * w.y + split_n[2] * w.z;
    uv = split_uv[0] * w.x + split_uv[1] * w.y + split_uv[2] * w.z;
  }
  float shown = ReliefShown(SplitPixelsAt(p) * abs(split_map.scale));
  p += SplitNormal(n) * (shown * OffsetAt(split_map, uv, SplitLevel(p)));
  vec3 world = Apply(split_r0, split_r1, split_r2, p);
  return world + SwayAt(split_drawable, world, view.target.w);
}

ivec3 GridStep(int row, int column, int side) {
  return ivec3(side - row, row - column, column);
}

// The corners of piece i of a triangle with side pieces to an edge, as steps of
// a piece.
void PieceCorners(int i, int side, out ivec3 a, out ivec3 b, out ivec3 c) {
  int row = int(sqrt(float(i) + 0.5));
  int k = i - row * row, column = k >> 1;
  a = GridStep(row, column, side);
  if ((k & 1) == 0) {
    b = GridStep(row + 1, column, side);
    c = GridStep(row + 1, column + 1, side);
  } else {
    b = GridStep(row + 1, column + 1, side);
    c = GridStep(row, column + 1, side);
  }
}

// Where on the triangle a local point of the moved surface came from.
vec3 SplitOrigin(vec3 point) {
  vec3 e1 = split_p[1] - split_p[0], e2 = split_p[2] - split_p[0];
  vec3 face = cross(e1, e2);
  float area = max(dot(face, face), 1e-30);
  vec3 up = face / sqrt(area);
  float height = dot(point - split_p[0], up);
  vec3 b = vec3(1.0 / 3.0);
  for (int i = 0; i < 4; i++) {
    vec3 n = SplitNormal(split_n[0] * b.x + split_n[1] * b.y +
                         split_n[2] * b.z);
    vec3 v = point - n * (height / max(dot(n, up), 0.1)) - split_p[0];
    b.y = dot(cross(v, e2), face) / area;
    b.z = dot(cross(e1, v), face) / area;
    b.x = 1.0 - b.y - b.z;
    b = clamp(b, 0.0, 1.0);
    b /= b.x + b.y + b.z;
  }
  return b;
}

// The local normal of the moved surface, not normalized.
vec3 DisplacedNormal(vec3 b) {
  vec3 p = split_p[0] * b.x + split_p[1] * b.y + split_p[2] * b.z;
  vec3 n = SplitNormal(split_n[0] * b.x + split_n[1] * b.y + split_n[2] * b.z);
  vec2 uv = split_uv[0] * b.x + split_uv[1] * b.y + split_uv[2] * b.z;
  float level = SplitLevel(p);
  vec2 at = fract(uv * split_map.repeat);
  int low = int(level);
  vec2 slope = LevelSlope(split_map, at, low);
  if (level > float(low)) {
    slope = mix(slope, LevelSlope(split_map, at, low + 1), level - float(low));
  }
  slope *= split_map.scale * split_map.repeat;
  vec3 e1 = split_p[1] - split_p[0], e2 = split_p[2] - split_p[0];
  vec3 face = cross(e1, e2);
  float along1 = dot(slope, split_uv[1] - split_uv[0]);
  float along2 = dot(slope, split_uv[2] - split_uv[0]);
  return n - (cross(e2, face) * along1 + cross(face, e1) * along2) /
                 max(dot(face, face), 1e-30);
}
