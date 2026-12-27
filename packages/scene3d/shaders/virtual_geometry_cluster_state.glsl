// What the depth kernels note of each software cluster: the last frame in which
// it won a pixel, a bit for each of its items that did, and a bit for each group
// that the first occlusion pass held back. The id kernels only draw what won.
// After that comes the last frame in which each hardware cluster won a pixel,
// and each large triangle.
layout(binding = 7) buffer ClusterState { uint n[]; } state;

int WonBitsWord(int slot) { return int(view.counts.z) + slot * 4; }
int HeldWord(int slot) { return int(view.counts.z) * 5 + slot; }
int HardwareWonWord(int slot) { return int(view.counts.z) * 6 + slot; }
int BigWonWord(int slot) {
  return int(view.counts.z) * 6 + int(view.counts.w) + slot;
}
