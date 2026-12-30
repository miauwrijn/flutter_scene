// The rasterizer of the depth and the id kernels. One lane draws a triangle or
// a voxel brick. Triangles too large for that go to a list, for a workgroup
// each.
//
// Depth is the distance along the view, which is the w of clip space. All
// depth is drawn before the ids, because the atomics that are available
// everywhere cannot write both at once.
#include <virtual_geometry_triangles.glsl>

// The kernels define what drawing means to them.
void DrawPixel(int at, float dist, uint id);
// Whether geometry between these depths may still change a pixel.
bool MayDraw(int at, float nearest, float farthest);

// The most pixels in the box of a triangle, and of a voxel brick, that one lane
// draws. The other lanes of its workgroup wait for the slowest, so what is
// larger takes a workgroup of its own.
const float kLaneTrianglePixels = 128.0;
const float kLaneBrickPixels = 16.0;

// Draws a triangle between world positions, unless it shows its hidden side
// (HiddenSideOf). False when its box holds more than most pixels, or it reaches
// the near plane.
//
// clip has the corners in clip space.
bool RasterClipped(float hidden, vec3 corners[3], vec4 clip[3], vec2 uvs[3],
                   int mask, float most, uint id) {
  vec2 sp[3];
  vec3 iw;
  vec2 size = view.target.xy;
  vec3 depths = vec3(clip[0].w, clip[1].w, clip[2].w);
  if (max(depths.x, max(depths.y, depths.z)) < view.rule.z) return true;
  if (min(depths.x, min(depths.y, depths.z)) < view.rule.z) return false;
  for (int c = 0; c < 3; c++) {
    vec4 cp = clip[c];
    sp[c] = vec2(cp.x / cp.w * 0.5 + 0.5, 0.5 - cp.y / cp.w * 0.5) * size;
    iw[c] = 1.0 / cp.w;
  }
  vec2 lo = max(ceil(min(sp[0], min(sp[1], sp[2])) - 0.5), vec2(0.0));
  vec2 hi = min(floor(max(sp[0], max(sp[1], sp[2])) - 0.5), size - 1.0);
  if (hi.x < lo.x || hi.y < lo.y) return true;
  if (IsHiddenBack(hidden, corners[0], corners[1], corners[2])) return true;
  if ((hi.x - lo.x + 1.0) * (hi.y - lo.y + 1.0) > most) return false;
  float area = (sp[1].x - sp[0].x) * (sp[2].y - sp[0].y) -
               (sp[1].y - sp[0].y) * (sp[2].x - sp[0].x);
  if (abs(area) < 1e-12) return true;
  float inv = 1.0 / area;
  vec3 dx = vec3(sp[1].y - sp[2].y, sp[2].y - sp[0].y, sp[0].y - sp[1].y) *
            inv;
  for (float y = lo.y; y <= hi.y; y += 1.0) {
    float py = y + 0.5;
    float first = lo.x, last = hi.x;
    // Testing a few pixels takes less than finding the ends of the row.
    if (last - first > 3.0) {
      SpanClip(sp[0], sp[1], sp[2], py, inv, dx, 0.02, first, last);
    }
    for (float x = first; x <= last; x += 1.0) {
      vec2 p = vec2(x + 0.5, py);
      vec3 b;
      b.x = ((sp[1].x - p.x) * (sp[2].y - p.y) -
             (sp[1].y - p.y) * (sp[2].x - p.x)) * inv;
      b.y = ((sp[2].x - p.x) * (sp[0].y - p.y) -
             (sp[2].y - p.y) * (sp[0].x - p.x)) * inv;
      b.z = 1.0 - b.x - b.y;
      if (min(b.x, min(b.y, b.z)) < 0.0) continue;
      b *= iw;
      float dist = 1.0 / (b.x + b.y + b.z);
      b *= dist;
      int at = int(y) * int(size.x) + int(x);
      if (!MayDraw(at, dist, dist)) continue;
      if (mask >= 0 &&
          !MaskBit(mask, b.x * uvs[0] + b.y * uvs[1] + b.z * uvs[2])) {
        continue;
      }
      DrawPixel(at, dist, id);
    }
  }
  return true;
}

bool RasterCorners(float hidden, vec3 corners[3], vec2 uvs[3], int mask,
                   float most, uint id) {
  vec4 clip[3];
  for (int c = 0; c < 3; c++) {
    clip[c] = view.view_projection * vec4(corners[c], 1.0);
  }
  return RasterClipped(hidden, corners, clip, uvs, mask, most, id);
}

// Draws a triangle. False when it is too large, as in RasterCorners().
bool RasterTriangle(int drawable, int triangle, float most, uint id) {
  int mask = TriangleMask(drawable, triangle);
  vec3 corners[3];
  vec2 uvs[3];
  for (int c = 0; c < 3; c++) {
    vec4 p0, p1;
    corners[c] = CornerAt(drawable, triangle, c, uvs[c], p0, p1);
  }
  return RasterCorners(HiddenSideOf(drawable, triangle), corners, uvs, mask,
                       most, id);
}

// A brick is 4 by 4 by 4 cells, with a bit for each that holds a voxel. A ray
// for each pixel stops at the first voxel that covers it.
struct Brick {
  // From the brick's grid, where a cell is 1 wide, to the world.
  mat4 world_from_grid;
  // The x, y and w rows of clip space from the grid.
  vec4 row_x, row_y, row_w;
  vec3 eye;
  float cell;
  uint lo, hi;
  // The brick's first voxel in its cluster. Voxel i is triangles 2i and 2i + 1.
  int first_voxel, first_triangle;
  int mesh;
  // Tells it from other bricks by where it lies in the mesh, so that its look
  // does not depend on where it is stored.
  uint seed;
  // The box around the filled cells.
  vec3 box_lo, box_hi;
};

// How many cells wide the square of a voxel is, for its half size over a cell.
const float kBrickCoverage = 3.5;

// The brick with t0 as its first texel, in a drawable with the given rows and
// mesh that has moved by so much.
Brick BrickIn(vec4 r0, vec4 r1, vec4 r2, int mesh, vec3 moved, vec4 t0,
              int brick, int first_triangle) {
  Brick b;
  uvec4 q = uvec4(BrickTexel(brick, 1) + 0.5);
  b.mesh = mesh;
  b.cell = t0.w;
  uvec3 bits = floatBitsToUint(t0.xyz);
  b.seed = ((bits.x * 73856093u) ^ (bits.y * 19349663u) ^
            (bits.z * 83492791u)) * 2654435761u;
  b.seed ^= b.seed >> 15;
  b.lo = (q.x & 0xFFFFu) | ((q.y & 0xFFFFu) << 16u);
  b.hi = q.z | ((q.w & 0xFFFFu) << 16u);
  b.first_voxel = int(q.w >> 16u);
  b.first_triangle = first_triangle;
  uint e0 = q.x >> 16u, e1 = q.y >> 16u;
  b.box_lo = vec3(float(e0 & 3u), float((e0 >> 2u) & 3u), float(e0 >> 4u));
  b.box_hi =
      vec3(float(e1 & 3u), float((e1 >> 2u) & 3u), float(e1 >> 4u)) + 1.0;
  vec3 origin = Apply(r0, r1, r2, t0.xyz) + moved;
  mat3 m = mat3(vec3(r0.x, r1.x, r2.x), vec3(r0.y, r1.y, r2.y),
                vec3(r0.z, r1.z, r2.z)) * b.cell;
  b.world_from_grid = mat4(vec4(m[0], 0.0), vec4(m[1], 0.0), vec4(m[2], 0.0),
                           vec4(origin, 1.0));
  mat4 a = view.view_projection * b.world_from_grid;
  b.row_x = vec4(a[0][0], a[1][0], a[2][0], a[3][0]);
  b.row_y = vec4(a[0][1], a[1][1], a[2][1], a[3][1]);
  b.row_w = vec4(a[0][3], a[1][3], a[2][3], a[3][3]);
  b.eye = inverse(m) * (view.eye.xyz - origin);
  return b;
}

Brick BrickAt(int drawable, int brick, int first_triangle) {
  int o = drawable * kDrawableTexels;
  vec4 r0 = drawables.t[o], r1 = drawables.t[o + 1], r2 = drawables.t[o + 2];
  vec4 t0 = BrickTexel(brick, 0);
  // A brick moves as a whole.
  vec3 moved = SwayAt(drawable, Apply(r0, r1, r2, t0.xyz + 2.0 * t0.w),
                      view.target.w);
  return BrickIn(r0, r1, r2, int(drawables.t[o + 3].z + 0.5), moved, t0, brick,
                 first_triangle);
}

// The pixels a brick may cover and its range of depth. False when it covers
// none or reaches the near plane.
bool BrickBox(Brick b, out vec2 lo, out vec2 hi, out float nearest,
              out float farthest) {
  vec2 size = view.target.xy;
  vec2 mn = vec2(1e30), mx = vec2(-1e30);
  nearest = 1e30;
  farthest = 0.0;
  // The x, y and w of a corner, and from there along each side of the box.
  vec4 g = vec4(b.box_lo, 1.0);
  vec3 across = b.box_hi - b.box_lo;
  vec3 corner = vec3(dot(b.row_x, g), dot(b.row_y, g), dot(b.row_w, g));
  vec3 side_x = vec3(b.row_x.x, b.row_y.x, b.row_w.x) * across.x;
  vec3 side_y = vec3(b.row_x.y, b.row_y.y, b.row_w.y) * across.y;
  vec3 side_z = vec3(b.row_x.z, b.row_y.z, b.row_w.z) * across.z;
  for (int c = 0; c < 8; c++) {
    vec3 at = corner + float(c & 1) * side_x + float((c >> 1) & 1) * side_y +
              float(c >> 2) * side_z;
    float w = at.z;
    if (w < view.rule.z) return false;
    nearest = min(nearest, w);
    farthest = max(farthest, w);
    vec2 sp = vec2(at.x / w * 0.5 + 0.5, 0.5 - at.y / w * 0.5) * size;
    mn = min(mn, sp);
    mx = max(mx, sp);
  }
  lo = max(ceil(mn - 0.5), vec2(0.0));
  hi = min(floor(mx - 0.5), size - 1.0);
  return hi.x >= lo.x && hi.y >= lo.y;
}

// The index in its cluster of the voxel in a cell.
int BrickVoxel(Brick b, int bit) {
  int below = bit < 32
      ? bitCount(b.lo & ((1u << uint(bit)) - 1u))
      : bitCount(b.lo) + bitCount(b.hi & ((1u << uint(bit - 32)) - 1u));
  return b.first_voxel + below;
}

// Whether a voxel covers a pixel. One that fills only part of its cell is
// dithered by that part, which temporal antialiasing averages. Without it the
// voxel is drawn whole or not at all, or it would sparkle.
bool VoxelCovers(Brick b, int voxel, vec2 pixel) {
  PackedTriangle triangle = TriangleAt(b.first_triangle + 2 * voxel);
  float cover = clamp(
      kBrickCoverage * VoxelHalfSize(b.mesh, triangle) / b.cell, 0.0, 1.0);
  cover *= cover;
  if (cover >= 0.999) return true;
  uint seed = (b.seed + uint(voxel - b.first_voxel)) * 2654435761u;
  seed ^= seed >> 15;
  if (view.target.z < 0.0) {
    return float(seed & 0xFFFFu) < cover * 65536.0;
  }
  vec2 q = pixel + view.target.z * 5.588238 + float(seed & 4095u) * 7.31;
  return fract(52.9829189 * fract(dot(q, vec2(0.06711056, 0.00583715)))) <
         cover;
}

// The first voxel that covers a pixel, its depth, and where in the grid.
bool BrickTrace(Brick b, vec2 pixel, out float dist, out int voxel,
                out vec3 hit) {
  vec2 ndc = vec2(pixel.x / view.target.x * 2.0 - 1.0,
                  1.0 - pixel.y / view.target.y * 2.0);
  // The ray is where the planes of the pixel's column and row meet. That stays
  // exact far away, where a point on the ray less the eye does not.
  vec3 d = cross(b.row_x.xyz - ndc.x * b.row_w.xyz,
                 b.row_y.xyz - ndc.y * b.row_w.xyz);
  if (dot(b.row_w.xyz, d) < 0.0) d = -d;
  vec3 o = b.eye;
  float enter = 0.0, leave = 1e30;
  for (int a = 0; a < 3; a++) {
    if (abs(d[a]) < 1e-20) {
      if (o[a] < b.box_lo[a] || o[a] > b.box_hi[a]) return false;
      continue;
    }
    float t0 = (b.box_lo[a] - o[a]) / d[a], t1 = (b.box_hi[a] - o[a]) / d[a];
    enter = max(enter, min(t0, t1));
    leave = min(leave, max(t0, t1));
  }
  if (leave < enter) return false;
  ivec3 cell, step_by = ivec3(0);
  vec3 next = vec3(1e30), delta = vec3(1e30);
  float inside = enter + 1e-5 * (leave - enter);
  for (int a = 0; a < 3; a++) {
    cell[a] = clamp(int(floor(o[a] + d[a] * inside)), int(b.box_lo[a]),
                    int(b.box_hi[a]) - 1);
    if (abs(d[a]) < 1e-20) continue;
    step_by[a] = d[a] > 0.0 ? 1 : -1;
    delta[a] = abs(1.0 / d[a]);
    next[a] = (float(cell[a] + (d[a] > 0.0 ? 1 : 0)) - o[a]) / d[a];
  }
  float t = enter;
  // A ray crosses at most ten cells of a brick.
  for (int i = 0; i < 12; i++) {
    int bit = cell.x + 4 * cell.y + 16 * cell.z;
    bool filled = bit < 32 ? ((b.lo >> uint(bit)) & 1u) != 0u
                           : ((b.hi >> uint(bit - 32)) & 1u) != 0u;
    if (filled) {
      voxel = BrickVoxel(b, bit);
      if (VoxelCovers(b, voxel, pixel)) {
        hit = o + d * t;
        dist = dot(b.row_w, vec4(hit, 1.0));
        return true;
      }
    }
    int a = next.y < next.x ? 1 : 0;
    if (next.z < next[a]) a = 2;
    if (next[a] > leave) return false;
    t = next[a];
    cell[a] += step_by[a];
    if (cell[a] < int(b.box_lo[a]) || cell[a] >= int(b.box_hi[a])) {
      return false;
    }
    next[a] += delta[a];
  }
  return false;
}

// Draws a brick. False when its box holds more than most pixels.
bool RasterBrickOf(Brick b, float most, uint id) {
  vec2 lo, hi;
  float nearest, farthest;
  if (!BrickBox(b, lo, hi, nearest, farthest)) return true;
  if ((hi.x - lo.x + 1.0) * (hi.y - lo.y + 1.0) > most) return false;
  for (float y = lo.y; y <= hi.y; y += 1.0) {
    for (float x = lo.x; x <= hi.x; x += 1.0) {
      int at = int(y) * int(view.target.x) + int(x);
      if (!MayDraw(at, nearest, farthest)) continue;
      float dist;
      int voxel;
      vec3 hit;
      if (BrickTrace(b, vec2(x + 0.5, y + 0.5), dist, voxel, hit)) {
        DrawPixel(at, dist, id);
      }
    }
  }
  return true;
}

bool RasterBrick(int drawable, int brick, int first_triangle, float most,
                 uint id) {
  return RasterBrickOf(BrickAt(drawable, brick, first_triangle), most, id);
}
