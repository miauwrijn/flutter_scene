import 'dart:typed_data';

/// The cluster table of a [ClusterMesh], one array per field, ordered by level.
///
/// A cluster is drawn when what would replace it is too coarse for the screen
/// and it is itself fine enough:
///
/// ```
/// project(parentError, parentSphere) > pixelError &&
///     project(lodError, lodSphere) <= pixelError
/// ```
///
/// Both tests use the error and sphere of a group, copied to each of its
/// clusters. The clusters of a group therefore always agree, and no crack can
/// open inside one. [bounds] is the cluster's own sphere and only serves
/// culling.
///
/// At level 0 `lodError` is zero, and at the root `parentError` is infinite, so
/// exactly one cluster is chosen for each piece of surface.
class MeshClusters {
  MeshClusters({
    required this.firstIndex,
    required this.indexCount,
    required this.bounds,
    required this.lodSphere,
    required this.lodError,
    required this.parentSphere,
    required this.parentError,
    required this.level,
    required this.sourcePart,
  }) : assert(indexCount.length == firstIndex.length),
       assert(bounds.length == firstIndex.length * 4),
       assert(lodSphere.length == firstIndex.length * 4),
       assert(parentSphere.length == firstIndex.length * 4),
       assert(lodError.length == firstIndex.length),
       assert(parentError.length == firstIndex.length),
       assert(level.length == firstIndex.length),
       assert(sourcePart.length == firstIndex.length);

  /// Where this cluster's triangles start in `ClusterMesh.indices`, and how
  /// many indices they are.
  final Uint32List firstIndex;
  final Uint32List indexCount;

  /// The cluster's own geometric bounding sphere: `cx, cy, cz, r` per cluster.
  /// Culling only.
  final Float32List bounds;

  /// The bounds and error of the group that **produced** this cluster (zero
  /// error at level 0).
  final Float32List lodSphere;
  final Float32List lodError;

  /// The sphere and error of the group that replaces this cluster one level up.
  /// The error is infinite at the root.
  final Float32List parentSphere;
  final Float32List parentError;

  final Uint8List level;

  /// The source part (an import's part index) this cluster's triangles came
  /// from, for picking. Above level 0 it is the part that contributed most of
  /// the cluster; zero when the caller had nothing to say.
  final Uint32List sourcePart;

  int get length => firstIndex.length;

  int triangleCountOf(int cluster) => indexCount[cluster] ~/ 3;

  /// The triangles of every cluster in this table.
  int get triangleCount {
    var total = 0;
    for (var c = 0; c < indexCount.length; c++) {
      total += indexCount[c];
    }
    return total ~/ 3;
  }
}
