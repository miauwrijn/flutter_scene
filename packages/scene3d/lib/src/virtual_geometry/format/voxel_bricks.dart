import 'dart:typed_data';

/// The voxels of a [ClusterMesh] as 4x4x4 bricks, one 64-bit mask each, for a
/// pixel's ray to march through.
///
/// A cluster holds either voxels, all of them in bricks, or triangles. Voxel `i`
/// of a cluster has two triangles there, `2i` and `2i + 1`, whose corners are all
/// its one vertex. It is a brick's [firstVoxel] plus the voxel's rank among the
/// brick's set bits. The bit of a cell is `x + 4y + 16z`.
class VoxelBricks {
  VoxelBricks({
    required this.clusterFirst,
    required this.clusterCount,
    required this.origin,
    required this.mask,
    required this.firstVoxel,
    required this.clusterVoxel,
    required this.halfSize,
  }) : assert(clusterCount.length == clusterFirst.length),
       assert(clusterVoxel.length == clusterFirst.length),
       assert(origin.length == firstVoxel.length * 4),
       assert(mask.length == firstVoxel.length * 2);

  /// Per cluster: its first brick and how many (0: not voxels).
  final Uint32List clusterFirst;
  final Uint32List clusterCount;

  /// Per brick: its cell (0, 0, 0)'s min corner and the cell's side, mesh
  /// space (x, y, z, side).
  final Float32List origin;

  /// Per brick: which of its 64 cells hold a voxel, low word first.
  final Uint32List mask;

  /// Per brick: its first voxel's index within its cluster.
  final Uint8List firstVoxel;

  /// Per cluster: where its voxels start in [halfSize].
  final Uint32List clusterVoxel;

  /// Per voxel: half the side of the square that covers as much as the surface
  /// the voxel stands for.
  final Float32List halfSize;

  int get length => firstVoxel.length;

  /// The bit of cell (x, y, z) of a brick, each 0..3.
  static int bitOf(int x, int y, int z) => x + 4 * y + 16 * z;

  /// Whether brick [b] holds bit [bit].
  bool has(int b, int bit) => (mask[b * 2 + (bit >> 5)] >> (bit & 31)) & 1 == 1;

  /// How many of brick [b]'s bits below [bit] are set: the voxel's rank.
  int rankOf(int b, int bit) {
    var n = 0;
    for (var i = 0; i < bit; i++) {
      if (has(b, i)) n++;
    }
    return n;
  }

  /// The voxels brick [b] holds.
  int voxelsOf(int b) => rankOf(b, 64);

  /// These bricks for the clusters from [firstCluster] on ([trimToLevel]):
  /// the brick arrays are shared, the cluster arrays sliced.
  VoxelBricks fromCluster(int firstCluster) => VoxelBricks(
    clusterFirst: Uint32List.sublistView(clusterFirst, firstCluster),
    clusterCount: Uint32List.sublistView(clusterCount, firstCluster),
    origin: origin,
    mask: mask,
    firstVoxel: firstVoxel,
    clusterVoxel: Uint32List.sublistView(clusterVoxel, firstCluster),
    halfSize: halfSize,
  );
}
