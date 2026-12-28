// Walks a tree of bounding nodes, 8 wide. A node is not opened when it is off
// screen, occluded, or when its largest error is within the bound, since
// everything under it would fail the same test.
//
// Include virtual_geometry_common.glsl first, and define VisitItem after.

#include <virtual_geometry_sway.glsl>

// Set to where what is walked is anchored, its reach, and how it sways.
vec4 anchor = vec4(0.0);
SwayOf sway;

void VisitItem(int item, int context, vec4 r0, vec4 r1, vec4 r2, float scale);

#ifdef VIRTUAL_GEOMETRY_NODE_OCCLUSION
bool NodeOccluded(int node, int context, vec4 sphere);
#endif

// A node: bounds, error sphere, (error, first child or item, count, is a
// leaf), (the first item under it, the items under it, the levels, -).
const int kNodeTexels = 4;
const int kQueue = 512;
const int kStack = 32;

shared int queue_a[kQueue];
shared int queue_b[kQueue];
shared uint count_a;
shared uint count_b;

int ItemAt(int i) { return int(ItemTexel(i / 4)[i % 4] + 0.5); }

int TreeItems(int node) {
  return int(NodeTexel(node * kNodeTexels + 3).y + 0.5);
}

int TreeLevels(int node) {
  return int(NodeTexel(node * kNodeTexels + 3).z + 0.5);
}

bool OpenNode(int node, int context, vec4 r0, vec4 r1, vec4 r2, float scale) {
  int o = node * kNodeTexels;
  vec4 bounds = 
      Swayed(SphereThrough(r0, r1, r2, scale, NodeTexel(o)), anchor, sway);
  if (Outside(bounds)) return false;
#ifdef VIRTUAL_GEOMETRY_NODE_OCCLUSION
  if (NodeOccluded(node, context, bounds)) return false;
#endif
  float error = NodeTexel(o + 2).x;
  if (error >= kInfiniteError) return true;
  float pixels = Projected(error * scale,
                           SphereThrough(r0, r1, r2, scale, NodeTexel(o + 1)));
  return pixels > view.rule.x;
}

// Visits everything under a node, for a child that does not fit the queue.
void VisitAll(int node, int context, vec4 r0, vec4 r1, vec4 r2, float scale) {
  vec4 run = NodeTexel(node * kNodeTexels + 3);
  int first = int(run.x + 0.5), count = int(run.y + 0.5);
  for (int j = 0; j < count; j++) {
    VisitItem(ItemAt(first + j), context, r0, r1, r2, scale);
  }
}

// Walks a small tree with one lane.
void DescendLane(int root, int context, vec4 r0, vec4 r1, vec4 r2,
                 float scale) {
  int stack[kStack];
  int depth = 0;
  stack[depth++] = root;
  while (depth > 0) {
    int n = stack[--depth];
    if (!OpenNode(n, context, r0, r1, r2, scale)) continue;
    vec4 h = NodeTexel(n * kNodeTexels + 2);
    int first = int(h.y + 0.5), count = int(h.z + 0.5);
    for (int c = first; c < first + count; c++) {
      if (h.w > 0.5) {
        VisitItem(ItemAt(c), context, r0, r1, r2, scale);
      } else if (depth < kStack) {
        stack[depth++] = c;
      } else {
        VisitAll(c, context, r0, r1, r2, scale);
      }
    }
  }
}

// Walks a tree with the whole workgroup, a level at a time. It always takes as
// many steps as the tree has levels, since WebGPU allows no barrier in a loop
// that the queue's length ends.
void Descend(int root, int context, vec4 r0, vec4 r1, vec4 r2, float scale,
             int lane) {
  if (lane == 0) {
    queue_a[0] = root;
    count_a = 1u;
  }
  barrier();
  int levels = TreeLevels(root);
  for (int level = 0; level < levels; level++) {
    uint count = count_a;
    barrier();
    if (lane == 0) count_b = 0u;
    barrier();
    for (uint i = uint(lane); i < count; i += 64u) {
      int n = queue_a[i];
      if (!OpenNode(n, context, r0, r1, r2, scale)) continue;
      vec4 h = NodeTexel(n * kNodeTexels + 2);
      int first = int(h.y + 0.5), children = int(h.z + 0.5);
      for (int c = first; c < first + children; c++) {
        if (h.w > 0.5) {
          VisitItem(ItemAt(c), context, r0, r1, r2, scale);
          continue;
        }
        uint slot = atomicAdd(count_b, 1u);
        if (slot < uint(kQueue)) {
          queue_b[slot] = c;
        } else {
          VisitAll(c, context, r0, r1, r2, scale);
        }
      }
    }
    barrier();
    uint next = min(count_b, uint(kQueue));
    for (uint i = uint(lane); i < next; i += 64u) queue_a[i] = queue_b[i];
    barrier();
    if (lane == 0) count_a = next;
    barrier();
  }
}
