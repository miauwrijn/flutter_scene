// Patch requests: a surface point marks its patch as in use, and allocates it
// when there is none. Requires surface_cache.glsl with the lookup, ring, and
// geometry writable.

// The first request of a frame also moves the ray origin of the patch to its
// position, so over time rays start all over the patch. [rank] is the number of
// bounces from the camera, 0 when the camera sees the point itself.
void RequestPatch(vec3 position, vec3 normal, uint rank) {
  int cascade = CascadeOf(position, normal);
  if (cascade < 0) return;
  ivec3 cell = PatchCell(position, normal, cascade);
  int virtual_patch = VirtualPatch(cell, cascade, DirectionBin(normal));
  uint frame = CacheFrame();
  uint entry = patch_lookup.data[virtual_patch];
  if (entry == 0u) {
    entry = atomicCompSwap(patch_lookup.data[virtual_patch], 0u, kPatchPending);
    if (entry != 0u) return;
    uint room = uint(PatchCapacity()) - kPatchMoves;
    uint index = patch_ring.head;
    if (index - patch_ring.tail < room) {
      index = atomicAdd(patch_ring.head, 1u);
    }
    if (index - patch_ring.tail >= room) {
      // The ring is full. Eviction will make room.
      atomicExchange(patch_lookup.data[virtual_patch], 0u);
      return;
    }
    atomicMax(patch_ring.used, index + 1u);
    int slot = int(index & uint(PatchCapacity() - 1));
    int word = slot * kPatchWords;
    patch_ring.data[word + kPatchVirtual] = uint(virtual_patch) + 1u;
    patch_ring.data[word + kPatchCell] = PackCell(cell);
    patch_ring.data[word + kPatchRequested] = frame;
    patch_ring.data[word + kPatchSeen] = rank == 0u ? frame : 0u;
    patch_ring.data[word + kPatchRays] = 0u;
    patch_ring.data[word + kPatchRank] = rank;
    patch_ring.data[word + kPatchOpenNeighbors] = 0u;
    patch_geometry.data[slot * 2] = vec4(position, PackNormal(normal));
    patch_geometry.data[slot * 2 + 1] = vec4(position, 0.0);
    atomicExchange(patch_lookup.data[virtual_patch], uint(slot) + 1u);
    return;
  }
  if (entry == kPatchPending) return;
  int slot = int(entry) - 1;
  int word = slot * kPatchWords;
  uint requested =
      atomicExchange(patch_ring.data[word + kPatchRequested], frame);
  // Points the camera sees take priority as ray origins.
  bool seen = PatchInView(slot);
  if (requested != frame && (rank == 0u || !seen)) {
    patch_geometry.data[slot * 2] = vec4(position, PackNormal(normal));
  }
  if (rank == 0u) {
    patch_ring.data[word + kPatchSeen] = frame;
  } else if (!seen && requested != frame) {
    // The first request sets the rank, so patches the camera left behind stop
    // allocating others.
    patch_ring.data[word + kPatchRank] =
        rank | (patch_ring.data[word + kPatchRank] & ~255u);
  }
}
