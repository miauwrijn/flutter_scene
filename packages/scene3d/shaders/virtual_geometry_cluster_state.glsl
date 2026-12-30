// What the depth kernels note of each software cluster: the last frame in which
// it won a pixel, a bit for each of its items that did, and a bit for each item
// that the first occlusion pass held back. The id kernels only draw what won.
// After that come the same bits for each hardware cluster's triangles, and the
// last frame in which each large triangle won a pixel.
layout(binding = 7) buffer ClusterState { uint n[]; } state;

int WonBitsWord(int slot) { return int(view.counts.z) + slot * 4; }
int HeldWord(int slot) { return int(view.counts.z) * 5 + slot * 4; }
int HardwareWonBitsWord(int slot) {
  return int(view.counts.z) * 9 + slot * 4;
}
int BigWonWord(int slot) {
  return int(view.counts.z) * 9 + int(view.counts.w) * 4 + slot;
}

// Lists a triangle that is too large for one lane, by its id. False when the
// list is full, and the lane has to draw it after all.
bool ListLarge(uint id) {
  int slot = int(atomicAdd(counters.n[kCountBig], 1u));
  if (slot >= kBigHalf) return false;
  counters.n[kFirstBig + slot] = id;
  return true;
}

// The entry of a large brick in that list.
int BrickEntry(int i) { return kBigCapacity - 1 - i; }

// The same for a brick.
bool ListLargeBrick(uint id) {
  int i = int(atomicAdd(counters.n[kCountBigBricks], 1u));
  if (i >= kBigHalf) return false;
  counters.n[kFirstBig + BrickEntry(i)] = id;
  return true;
}
