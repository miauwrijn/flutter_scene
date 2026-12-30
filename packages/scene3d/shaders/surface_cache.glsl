// The surface cache stores incoming light in small patches on the scene's
// surfaces, after Unity's Surface Cache GI (R. Nielsen, "Scaling Realtime
// Global Illumination Across Every Device", GPC 2026).
//
// A position and normal map to a virtual patch: a grid cell in a cascade around
// the camera, times one of 16 directions. The lookup buffer maps every virtual
// patch to its slot plus 1 in the much smaller patch buffers, or 0. Those
// buffers form a ring. New patches are allocated at the head, stale ones are
// marked in place, and live ones move from the tail to the head until there are
// no holes.
//
// A kernel defines the buffers it uses (PATCH_LOOKUP, PATCH_RING, ...) before
// including this file, and a _WRITE variant for those it writes. It must use
// every buffer it defines, since backends drop unused bindings. WebGPU
// guarantees eight storage buffers per kernel.

#include <irradiance_field.glsl>

// Settings and camera of the frame, shared by all surface cache kernels.
uniform CacheInfo {
  // x: the finest patch size. y: cells along a cascade's edge. z: cascades.
  // w: slots in the patch ring, a power of two.
  vec4 grid;
  // xyz: the point the cascades center on. w: the frame number.
  vec4 focus;
  // x: rays per patch. y: ray multiplier for new patches. z: how many bounces
  // from the camera may allocate patches. w: 1 when hits read the cache
  // (multiple bounces).
  vec4 sampling;
  // x: temporal smoothing. y: spatial samples. z: spatial radius in patches. w:
  // 1 for the temporal blend after the spatial filter.
  vec4 filtering;
  // x: frames a patch lives without a request, negative to evict all. y: rays a
  // patch still counts after the scene lights changed, 0 when they did not. z:
  // rays a converged patch averages. w: luminance limit per ray, 0 for none.
  vec4 lifetime;
  // xy: the reduced screen size. z: patches read per pixel. w: ray budget per
  // frame.
  vec4 screen;
  // xy: the depth prepass's size. z: the far plane.
  vec4 depth;
  // xyz: the camera's right axis. w: the view's half width at unit depth.
  vec4 camera_right;
  // xyz: the camera's up axis. w: the view's half height at unit depth.
  vec4 camera_up;
  // xyz: the camera's forward axis. w: the debug view.
  vec4 camera_forward;
  // xyz: the camera's position. w: the nodes a ray may visit, or 0 for any
  // number.
  vec4 camera_position;
  // xy: where the view axis lands in normalized device coordinates. z: 1 for
  // an orthographic camera.
  vec4 projection_offset;
}
cache_info;

// The most patches moved from tail to head per frame. Allocation leaves this
// many slots free, so a move always finds room.
const uint kPatchMoves = 256u;

// Words per patch in the ring.
const int kPatchWords = 9;
// The virtual patch index plus 1, 0 for a free slot.
const int kPatchVirtual = 0;
const int kPatchCell = 1;
// The frames of the last request and of the last one by the camera.
const int kPatchRequested = 2;
const int kPatchSeen = 3;
// The rays its light averages.
const int kPatchRays = 4;
// Bounces from the camera, and consecutive frames without a valid ray << 8.
const int kPatchRank = 5;
// The first ray of the frame, and the number of rays: over the hemisphere, to
// light ray hits << 8, and to emissive triangles << 16.
const int kPatchFirstRay = 6;
const int kPatchRayCounts = 7;
// A bit for each of the 3x3x3 cells around it that is not behind a wall, and
// kPatchNoPrior.
const int kPatchOpenNeighbors = 8;
// Set when a patch switched sides. Patches of other cascades may still hold the
// light of the old side.
const uint kPatchNoPrior = 1u << 27u;

#ifdef PATCH_LOOKUP
layout(binding = 0)
#ifndef PATCH_LOOKUP_WRITE
readonly
#endif
buffer PatchLookup {
  uint data[];
}
patch_lookup;
// The patch is being allocated by another invocation.
const uint kPatchPending = 0xFFFFFFFFu;
#endif

#ifdef PATCH_RING
layout(binding = 1)
#ifndef PATCH_RING_WRITE
readonly
#endif
buffer PatchRing {
  // The next slot to allocate and the oldest in use. Both only grow, and are
  // wrapped when used as an index.
  uint head;
  uint tail;
  // One past the last allocated slot. The head can pass it when the ring is
  // full.
  uint used;
  // Written by the eviction: the offset of the oldest live patch from the tail,
  // and the number of live patches.
  uint oldest;
  uint live;
  // Patches to move this frame, and live patches in the last frame.
  uint moving;
  uint live_before;
  // Rays allocated this frame.
  uint rays;
  // Rays requested before the budget, this frame and last frame.
  uint wanted;
  uint wanted_before;
  // kPatchWords per patch, then one word per ray of the frame: the slot, and
  // the index of the ray in its patch << 18.
  uint data[];
}
patch_ring;
#endif

// Two rows per patch. The first is the ray origin of the frame with the packed
// normal. The second is the anchor, which decides the side of a wall the patch
// is on, with how converged its light is: 0 for no light yet up to 1, negated
// while the camera does not see the patch.
#ifdef PATCH_GEOMETRY
layout(binding = 2)
#ifndef PATCH_GEOMETRY_WRITE
readonly
#endif
buffer PatchGeometry {
  vec4 data[];
}
patch_geometry;
#endif

// Three rows per patch, one per color channel: linear spherical harmonics,
// scaled so the irradiance over pi for a normal n is x + dot(yzw, n).
#ifdef PATCH_LIGHT
layout(binding = 3)
#ifndef PATCH_LIGHT_WRITE
readonly
#endif
buffer PatchLight {
  vec4 data[];
}
patch_light;
#endif

// Five rows per patch: the running estimate in the layout of PatchLight, the
// short-term mean with its blend factor, and the variance with the difference
// between the two means. Then two rows per light ray: where it landed with the
// packed normal, and the light leaving there. Then two rows per patch ray: its
// direction with how converged the light it read is (negative to discard the
// ray), and the light it returned.
#ifdef PATCH_ESTIMATES
layout(binding = 4)
#ifndef PATCH_ESTIMATES_WRITE
readonly
#endif
buffer PatchEstimates {
  vec4 data[];
}
patch_estimates;
#endif

uint HashWord(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// A uniform random number in [0, 1), advancing [seed].
float RandomUnit(inout uint seed) {
  seed = HashWord(seed + 0x9E3779B9u);
  return float(seed >> 8u) / 16777216.0;
}

// Packs a unit vector into 24 bits, which a float holds exactly.
float PackNormal(vec3 n) {
  vec2 q = floor(clamp(ProbeOctEncode(n), 0.0, 1.0) * 4095.0 + 0.5);
  return q.x * 4096.0 + q.y;
}

vec3 UnpackNormal(float packed) {
  float x = floor(packed / 4096.0);
  return ProbeOctDecode(vec2(x, packed - x * 4096.0) / 4095.0);
}

void TangentBasis(vec3 n, out vec3 t, out vec3 b) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float c = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = vec3(c, s + n.y * n.y * a, -n.y);
}

// Point [i] of [count] in an even spiral over the unit disk, rotated by [turn]
// in 0..1.
vec2 DiskPoint(int i, int count, float turn) {
  float angle = 6.28318531 * fract(float(i) * 0.61803399 + turn);
  return sqrt((float(i) + 0.5) / float(count)) * vec2(cos(angle), sin(angle));
}

uint CacheFrame() { return uint(cache_info.focus.w); }
int PatchCapacity() { return int(cache_info.grid.w); }
int CascadeCount() { return int(cache_info.grid.z); }
float PatchSize(int cascade) {
  return cache_info.grid.x * float(1 << cascade);
}

// The grid cell of a surface point, offset along the normal. Walls and floors
// often lie exactly on a cell boundary, and would otherwise alternate between
// cells through rounding, or through the relief of a parallax mapped material.
ivec3 PatchCell(vec3 position, vec3 normal, int cascade) {
  return ivec3(floor(position / PatchSize(cascade) + normal * 0.35));
}

// Whether [cell] lies in the cascade's box around the focus.
bool CellInCascade(ivec3 cell, int cascade) {
  ivec3 center = ivec3(floor(cache_info.focus.xyz / PatchSize(cascade)));
  int reach = int(cache_info.grid.y) / 2;
  ivec3 offset = cell - center;
  return all(greaterThanEqual(offset, ivec3(-reach))) &&
         all(lessThan(offset, ivec3(reach)));
}

// The finest cascade that covers a surface point, or -1.
int CascadeOf(vec3 position, vec3 normal) {
  int found = -1;
  for (int c = 0; c < CascadeCount(); c++) {
    if (CellInCascade(PatchCell(position, normal, c), c)) {
      found = c;
      break;
    }
  }
  return found;
}

// How much of the cache's light a point takes, from 1 to 0 at the edge of the
// coarsest cascade, where the environment's light takes over.
float CascadeFade(vec3 position) {
  // The box moves in whole cells, and PatchCell() looks along the normal.
  const float margin = 1.35;
  float reach = 0.5 * cache_info.grid.y;
  vec3 from = abs(position - cache_info.focus.xyz) /
              PatchSize(CascadeCount() - 1);
  float inside = reach - margin - max(from.x, max(from.y, from.z));
  return smoothstep(0.0, 0.2 * reach, inside);
}

// One of 16 directions: a 4x4 grid on the octahedral map. The world axes lie on
// corners of that grid, so the normal is nudged first to keep axis-aligned
// surfaces in one bin.
uint DirectionBin(vec3 n) {
  vec2 oct = ProbeOctEncode(n + vec3(0.031, 0.017, 0.023));
  ivec2 bin = clamp(ivec2(oct * 4.0), ivec2(0), ivec2(3));
  return uint(bin.y * 4 + bin.x);
}

// A cell's place in its cascade, whose edges wrap around so patches that stay
// inside keep their index when it moves. Dividing whole numbers is slow, and
// floats are exact for cells within 2^23 of the origin once the ends are
// corrected.
ivec3 WrapCell(ivec3 cell) {
  int edge = int(cache_info.grid.y);
  ivec3 at = cell - edge * ivec3(floor(vec3(cell) / cache_info.grid.y));
  at += edge * ivec3(lessThan(at, ivec3(0)));
  return at - edge * ivec3(greaterThanEqual(at, ivec3(edge)));
}

// The lookup index of a wrapped cell and direction.
int WrappedPatch(ivec3 at, int cascade, uint bin) {
  int edge = int(cache_info.grid.y);
  return (((cascade * edge + at.z) * edge + at.y) * edge + at.x) * 16 +
         int(bin);
}

int VirtualPatch(ivec3 cell, int cascade, uint bin) {
  return WrappedPatch(WrapCell(cell), cascade, bin);
}

int VirtualCascade(uint virtual_patch) {
  uint edge = uint(cache_info.grid.y);
  return int(virtual_patch / (edge * edge * edge * 16u));
}

// The low ten bits per axis, enough to detect that a patch has left its
// cascade.
uint PackCell(ivec3 cell) {
  uvec3 c = uvec3(cell) & uvec3(1023u);
  return c.x | (c.y << 10u) | (c.z << 20u);
}

// The cell nearest the cascade's center that packs to [packed].
ivec3 UnpackCell(uint packed, int cascade) {
  ivec3 center = ivec3(floor(cache_info.focus.xyz / PatchSize(cascade)));
  ivec3 low = ivec3(int(packed & 1023u), int((packed >> 10u) & 1023u),
                    int((packed >> 20u) & 1023u));
  ivec3 offset = ((low - (center & ivec3(1023))) + ivec3(1536)) & ivec3(1023);
  return center + offset - ivec3(512);
}

#ifdef PATCH_RING
// The number of slots in use, including evicted ones.
uint PatchCount() {
  return min(patch_ring.head - patch_ring.tail, uint(PatchCapacity()));
}

int PatchSlot(uint index) {
  return int((patch_ring.tail + index) & uint(PatchCapacity() - 1));
}

uint PatchWord(int slot, int word) {
  return patch_ring.data[slot * kPatchWords + word];
}

// Whether the camera saw the patch recently. Allocation samples one pixel in
// 16, so a small patch can be missed for some frames.
bool PatchInView(int slot) {
  return CacheFrame() - PatchWord(slot, kPatchSeen) < 30u;
}

// Whether the neighbor [step] cells away, at most one per axis, is not behind a
// wall. Light is shared only between such neighbors.
bool IsNeighborOpen(int slot, ivec3 step) {
  if (any(greaterThan(abs(step), ivec3(1)))) return false;
  int bit = (step.z + 1) * 9 + (step.y + 1) * 3 + step.x + 1;
  uint open = PatchWord(slot, kPatchOpenNeighbors);
  return bit == 13 || (open & (1u << uint(bit))) != 0u;
}
#endif

// The first PatchEstimates row of light ray [i] and patch ray [i].
const int kMaxLightRays = 1024;
int LightRayRow(int i) { return PatchCapacity() * 5 + i * 2; }
int PatchRayRow(int i) { return LightRayRow(kMaxLightRays + i); }

#ifdef PATCH_LOOKUP
// The slot of the patch at a cell and direction, or -1.
int FindPatchAt(ivec3 cell, int cascade, uint bin) {
  if (!CellInCascade(cell, cascade)) return -1;
  uint entry = patch_lookup.data[VirtualPatch(cell, cascade, bin)];
  return entry == kPatchPending ? -1 : int(entry) - 1;
}

// The slot of the patch of [cascade] at a surface point, or -1.
int FindPatchIn(vec3 position, vec3 normal, int cascade) {
  return FindPatchAt(PatchCell(position, normal, cascade), cascade,
                     DirectionBin(normal));
}
#endif

vec3 EvaluatePatchLight(vec4 r, vec4 g, vec4 b, vec3 normal) {
  vec4 q = vec4(1.0, normal);
  return max(vec3(dot(r, q), dot(g, q), dot(b, q)), vec3(0.0));
}

#ifdef PATCH_LIGHT
// The irradiance over pi that a patch holds for [normal].
vec3 PatchIrradiance(int slot, vec3 normal) {
  return EvaluatePatchLight(patch_light.data[slot * 3],
                            patch_light.data[slot * 3 + 1],
                            patch_light.data[slot * 3 + 2], normal);
}
#endif

#if defined(PATCH_LOOKUP) && defined(PATCH_GEOMETRY)
// The slot of the finest patch with light at a surface point, or -1.
int FindLitPatch(vec3 position, vec3 normal) {
  int found = -1;
  for (int c = max(CascadeOf(position, normal), 0); c < CascadeCount(); c++) {
    int slot = FindPatchIn(position, normal, c);
    if (slot >= 0 && patch_geometry.data[slot * 2 + 1].w != 0.0) {
      found = slot;
      break;
    }
  }
  return found;
}
#endif
