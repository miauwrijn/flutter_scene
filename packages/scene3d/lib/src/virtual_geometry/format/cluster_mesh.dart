import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/off_heap.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/voxel_bricks.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_clusters.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_groups.dart';

/// A mesh clustered at many levels of detail.
///
/// The arrays hold every level end to end, about twice the original mesh. The
/// finest level comes first (see [levelStart]), so what follows any level is a
/// complete coarser mesh.
class ClusterMesh {
  ClusterMesh({
    required this.positions,
    required this.normals,
    required this.indices,
    required this.clusters,
    required this.groups,
    required this.levelStart,
    required this.levelCount,
    required this.levelError,
    required this.bounds,
    this.contentHash = 0,
    this.uvs,
    this.uvs1,
    this.colors,
    this.tangents,
    this.bricks,
    this.influences,
    this.morphs,
  }) : assert(normals.length == positions.length),
       assert(colors == null || colors.length == positions.length ~/ 3 * 4),
       assert(uvs == null || uvs.length == positions.length ~/ 3 * 2),
       assert(uvs1 == null || uvs1.length == positions.length ~/ 3 * 2),
       assert(tangents == null || tangents.length == positions.length ~/ 3 * 4),
       assert(levelCount.length == levelStart.length),
       assert(levelError.length == levelStart.length);

  /// Three floats per vertex.
  final Float32List positions;
  final Float32List normals;

  /// Two floats per vertex, or null.
  final Float32List? uvs;

  /// The second texture channel, two floats per vertex, or null.
  final Float32List? uvs1;

  /// Four floats per vertex, a unit tangent and the bitangent's sign, or null.
  final Float32List? tangents;

  /// Four floats per vertex, linear RGBA, or null.
  final Float32List? colors;

  /// The joints of each vertex as `SkinInfluences` packs them, or null.
  final Uint32List? influences;

  /// How morph targets move each vertex, or null.
  final ClusterMorphs? morphs;

  /// Global vertex indices. A cluster's triangles are the contiguous run
  /// `[firstIndex, firstIndex + indexCount)`.
  final Uint32List indices;

  final MeshClusters clusters;
  final ClusterGroups groups;

  /// The bricks of the voxel clusters, or null when the mesh has none.
  final VoxelBricks? bricks;

  /// Per level: the first cluster and how many. Level 0 is the source mesh.
  final Uint32List levelStart;
  final Uint32List levelCount;

  /// The largest error, in local units, of any cluster at each level.
  final Float32List levelError;

  /// The local-space extent of level 0.
  final Aabb3 bounds;

  /// The finest level in memory, 0 when all of them are.
  ///
  /// The clusters at this level have nothing finer to be replaced with, so they
  /// are drawn whatever their error.
  int residentLevel = 0;

  /// Whether anything finer could still be loaded.
  bool get isComplete => residentLevel == 0;

  /// The [meshContentHash] of the geometry this was baked from, or zero.
  final int contentHash;

  int get levels => levelStart.length;

  /// [subMesh]'s vertex table, all -1 between calls.
  Int32List? _remap;

  int get vertexCount => positions.length ~/ 3;

  /// This mesh with the joints and the morphs of each vertex.
  ClusterMesh withSkin(Uint32List influences, ClusterMorphs? morphs) =>
      ClusterMesh(
        positions: positions,
        normals: normals,
        indices: indices,
        clusters: clusters,
        groups: groups,
        levelStart: levelStart,
        levelCount: levelCount,
        levelError: levelError,
        bounds: bounds,
        contentHash: contentHash,
        uvs: uvs,
        uvs1: uvs1,
        colors: colors,
        tangents: tangents,
        bricks: bricks,
        influences: influences,
        morphs: morphs,
      )..residentLevel = residentLevel;

  /// This mesh with its large arrays outside the Dart heap, for the isolate that
  /// keeps it.
  ClusterMesh offHeap() => ClusterMesh(
    positions: float32OffHeap(positions),
    normals: float32OffHeap(normals),
    indices: uint32OffHeap(indices),
    clusters: clusters,
    groups: groups,
    levelStart: levelStart,
    levelCount: levelCount,
    levelError: levelError,
    bounds: bounds,
    contentHash: contentHash,
    uvs: _maybe(uvs),
    uvs1: _maybe(uvs1),
    colors: _maybe(colors),
    tangents: _maybe(tangents),
    bricks: bricks,
    influences: switch (influences) {
      final influences? => uint32OffHeap(influences),
      null => null,
    },
    morphs: morphs,
  )..residentLevel = residentLevel;

  static Float32List? _maybe(Float32List? list) =>
      list == null ? null : float32OffHeap(list);

  /// The triangles of the source mesh after welding.
  int get sourceTriangleCount => levelTriangleCount(0);

  int levelTriangleCount(int level) {
    final start = levelStart[level];
    final end = start + levelCount[level];
    var total = 0;
    for (var c = start; c < end; c++) {
      total += clusters.indexCount[c];
    }
    return total ~/ 3;
  }

  /// The indices of one whole level, cluster by cluster.
  Uint32List levelIndices(int level) {
    final start = levelStart[level];
    final end = start + levelCount[level];
    var total = 0;
    for (var c = start; c < end; c++) {
      total += clusters.indexCount[c];
    }
    final out = Uint32List(total);
    var at = 0;
    for (var c = start; c < end; c++) {
      final first = clusters.firstIndex[c];
      final count = clusters.indexCount[c];
      out.setRange(at, at + count, indices, first);
      at += count;
    }
    return out;
  }

  /// One whole level as a mesh of its own: only the vertices it uses, and
  /// indices into those.
  ///
  /// [levelIndices] indexes the asset's arrays, which hold every level end
  /// to end, so a consumer that keeps a level would otherwise carry (and copy
  /// across a thread) every level to use a fraction of it.
  ClusterLevelMesh levelMesh(int level) {
    final start = levelStart[level];
    final m = subMesh([
      for (var c = start; c < start + levelCount[level]; c++) c,
    ]);
    return (
      level: level,
      positions: m.positions,
      normals: m.normals,
      uvs: m.uvs,
      indices: m.indices,
    );
  }

  /// How far a simplified mesh may lie from the full one unless told otherwise:
  /// a thousandth of the diagonal of [bounds].
  double get defaultFallbackError => (bounds.max - bounds.min).length * 0.001;

  /// The whole surface at one [error], as a mesh of its own.
  ClusterSubMesh cut(double error) => subMesh([
    for (var c = 0; c < clusters.length; c++)
      if (clusters.lodError[c] <= error && clusters.parentError[c] > error) c,
  ]);

  /// The triangles of [clusters] as a mesh of their own: only the vertices
  /// they use, and indices into those. Fresh arrays every call, so each is
  /// an object of its own to anything that tells meshes apart by identity.
  ClusterSubMesh subMesh(List<int> clusters) {
    var total = 0;
    for (final c in clusters) {
      total += this.clusters.indexCount[c];
    }
    // Kept between calls and reset only where it was written.
    final remap = _remap ??= Int32List(vertexCount)
      ..fillRange(0, vertexCount, -1);
    final touched = <int>[];
    final out = Int32List(total);
    var at = 0;
    for (final c in clusters) {
      final first = this.clusters.firstIndex[c];
      final end = first + this.clusters.indexCount[c];
      for (var i = first; i < end; i++) {
        final v = indices[i];
        var to = remap[v];
        if (to < 0) {
          to = remap[v] = touched.length;
          touched.add(v);
        }
        out[at++] = to;
      }
    }
    final used = touched.length;
    final outPositions = Float32List(used * 3);
    final outNormals = Float32List(used * 3);
    final sourceUvs = uvs;
    final outUvs = sourceUvs == null ? null : Float32List(used * 2);
    final sourceColors = colors;
    final outColors = sourceColors == null ? null : Float32List(used * 4);
    final outUvs1 = uvs1 == null ? null : Float32List(used * 2);
    final outTangents = tangents == null ? null : Float32List(used * 4);
    for (var to = 0; to < used; to++) {
      final v = touched[to];
      remap[v] = -1;
      outPositions[to * 3] = positions[v * 3];
      outPositions[to * 3 + 1] = positions[v * 3 + 1];
      outPositions[to * 3 + 2] = positions[v * 3 + 2];
      outNormals[to * 3] = normals[v * 3];
      outNormals[to * 3 + 1] = normals[v * 3 + 1];
      outNormals[to * 3 + 2] = normals[v * 3 + 2];
      if (outUvs != null) {
        outUvs[to * 2] = sourceUvs![v * 2];
        outUvs[to * 2 + 1] = sourceUvs[v * 2 + 1];
      }
      outColors?.setRange(to * 4, to * 4 + 4, sourceColors!, v * 4);
      outUvs1?.setRange(to * 2, to * 2 + 2, uvs1!, v * 2);
      outTangents?.setRange(to * 4, to * 4 + 4, tangents!, v * 4);
    }
    return (
      positions: outPositions,
      normals: outNormals,
      uvs: outUvs,
      uvs1: outUvs1,
      colors: outColors,
      tangents: outTangents,
      indices: out,
    );
  }
}

/// One level of a [ClusterMesh] as a self-contained mesh ([ClusterMesh.levelMesh]).
typedef ClusterLevelMesh = ({
  int level,
  Float32List positions,
  Float32List normals,
  Float32List? uvs,
  Int32List indices,
});

/// Some clusters of a [ClusterMesh] as a self-contained mesh
/// ([ClusterMesh.subMesh]).
typedef ClusterSubMesh = ({
  Float32List positions,
  Float32List normals,
  Float32List? uvs,
  Float32List? uvs1,
  Float32List? colors,
  Float32List? tangents,
  Int32List indices,
});

/// The bytes [mesh]'s arrays take: vertices, indices and the cluster table.
int clusterMeshBytes(ClusterMesh mesh) {
  final c = mesh.clusters;
  return mesh.positions.lengthInBytes +
      mesh.normals.lengthInBytes +
      (mesh.uvs?.lengthInBytes ?? 0) +
      (mesh.uvs1?.lengthInBytes ?? 0) +
      (mesh.tangents?.lengthInBytes ?? 0) +
      (mesh.colors?.lengthInBytes ?? 0) +
      (mesh.influences?.lengthInBytes ?? 0) +
      mesh.indices.lengthInBytes +
      c.length * 4 * (2 + 4 + 4 + 1 + 4 + 1 + 1 + 1);
}
