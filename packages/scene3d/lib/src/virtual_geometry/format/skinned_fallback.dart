import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart' show Aabb3;

import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';

/// What the simplified mesh of a character needs next to its triangles, and
/// what its clusters need to be culled.
class SkinnedFallback {
  const SkinnedFallback({
    required this.skin,
    required this.influences,
    this.morphs,
    this.poseBounds,
  });

  /// For [fallback], which was cut from [mesh].
  factory SkinnedFallback.of(
    ClusterMesh mesh,
    ClusterSubMesh fallback, {
    Aabb3? poseBounds,
  }) {
    final from = SkinInfluences.nearest(
      fallback.positions,
      fallback.normals,
      sourcePositions: mesh.positions,
      sourceNormals: mesh.normals,
    );
    return SkinnedFallback(
      skin: ClusterSkin.of(mesh),
      influences: SkinInfluences.gather(mesh.influences!, from),
      morphs: mesh.morphs?.gather(from).compacted(),
      poseBounds: poseBounds,
    );
  }

  final ClusterSkin skin;

  /// The joints of the simplified mesh, as [SkinInfluences] packs them.
  final Uint32List influences;

  /// The morphs of the simplified mesh. Their scales are those of the clusters.
  final ClusterMorphs? morphs;

  /// A box around every pose, or null when it is not known.
  final Aabb3? poseBounds;
}
