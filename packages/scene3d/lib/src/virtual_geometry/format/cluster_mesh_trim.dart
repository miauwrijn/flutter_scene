import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_clusters.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_groups.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';

/// The coarse levels of [mesh] from [fromLevel] on, as a mesh of their own that
/// covers the whole surface.
ClusterMesh trimToLevel(ClusterMesh mesh, int fromLevel) {
  if (fromLevel <= 0 || fromLevel >= mesh.levels) return mesh;

  final firstCluster = mesh.levelStart[fromLevel];
  final clusterCount = mesh.clusters.length - firstCluster;
  final firstIndex = mesh.clusters.firstIndex[firstCluster];
  final indexCount = mesh.indices.length - firstIndex;

  // The vertices a level uses are its own: emission appends per level, so
  // everything the kept clusters touch starts at the lowest index any of
  // them names.
  var firstVertex = mesh.vertexCount;
  for (var i = firstIndex; i < mesh.indices.length; i++) {
    final v = mesh.indices[i];
    if (v < firstVertex) firstVertex = v;
  }
  final indices = Uint32List(indexCount);
  for (var i = 0; i < indexCount; i++) {
    indices[i] = mesh.indices[firstIndex + i] - firstVertex;
  }

  final clusters = MeshClusters(
    firstIndex: Uint32List(clusterCount),
    indexCount: Uint32List.sublistView(mesh.clusters.indexCount, firstCluster),
    bounds: Float32List.sublistView(mesh.clusters.bounds, firstCluster * 4),
    lodSphere: Float32List.sublistView(
      mesh.clusters.lodSphere,
      firstCluster * 4,
    ),
    lodError: Float32List.sublistView(mesh.clusters.lodError, firstCluster),
    parentSphere: Float32List.sublistView(
      mesh.clusters.parentSphere,
      firstCluster * 4,
    ),
    parentError: Float32List.sublistView(
      mesh.clusters.parentError,
      firstCluster,
    ),
    level: Uint8List.sublistView(mesh.clusters.level, firstCluster),
    sourcePart: Uint32List.sublistView(mesh.clusters.sourcePart, firstCluster),
  );
  for (var c = 0; c < clusterCount; c++) {
    clusters.firstIndex[c] =
        mesh.clusters.firstIndex[firstCluster + c] - firstIndex;
  }

  // The levels below the cut are gone, but a cluster still says which level
  // it is: the selector compares against `residentLevel`, not against zero,
  // so the numbering is left alone.
  final levels = mesh.levels - fromLevel;
  final levelStart = Uint32List(levels);
  final levelCount = Uint32List(levels);
  final levelError = Float32List(levels);
  for (var l = 0; l < levels; l++) {
    levelStart[l] = mesh.levelStart[fromLevel + l] - firstCluster;
    levelCount[l] = mesh.levelCount[fromLevel + l];
    levelError[l] = mesh.levelError[fromLevel + l];
  }

  // Only the groups both of whose sides survive; a group that simplified
  // clusters that are no longer here has nothing to say.
  final keptGroups = <int>[];
  for (var g = 0; g < mesh.groups.length; g++) {
    if (mesh.groups.level[g] >= fromLevel) keptGroups.add(g);
  }
  final groupClusters = <int>[];
  final groupOutputs = <int>[];
  final clusterStart = Uint32List(keptGroups.length);
  final clusterCounts = Uint32List(keptGroups.length);
  final outputStart = Uint32List(keptGroups.length);
  final outputCounts = Uint32List(keptGroups.length);
  final sphere = Float32List(keptGroups.length * 4);
  final error = Float32List(keptGroups.length);
  final level = Uint8List(keptGroups.length);
  for (var i = 0; i < keptGroups.length; i++) {
    final g = keptGroups[i];
    clusterStart[i] = groupClusters.length;
    final start = mesh.groups.clusterStart[g];
    for (var m = 0; m < mesh.groups.clusterCount[g]; m++) {
      groupClusters.add(mesh.groups.clusters[start + m] - firstCluster);
    }
    clusterCounts[i] = mesh.groups.clusterCount[g];
    outputStart[i] = groupOutputs.length;
    final outStart = mesh.groups.outputStart[g];
    for (var m = 0; m < mesh.groups.outputCount[g]; m++) {
      groupOutputs.add(mesh.groups.outputs[outStart + m] - firstCluster);
    }
    outputCounts[i] = mesh.groups.outputCount[g];
    for (var k = 0; k < 4; k++) {
      sphere[i * 4 + k] = mesh.groups.sphere[g * 4 + k];
    }
    error[i] = mesh.groups.error[g];
    level[i] = mesh.groups.level[g];
  }

  final uvs = mesh.uvs;
  return ClusterMesh(
    bricks: mesh.bricks?.fromCluster(firstCluster),
    positions: Float32List.sublistView(mesh.positions, firstVertex * 3),
    normals: Float32List.sublistView(mesh.normals, firstVertex * 3),
    uvs: uvs == null ? null : Float32List.sublistView(uvs, firstVertex * 2),
    colors: mesh.colors == null
        ? null
        : Float32List.sublistView(mesh.colors!, firstVertex * 4),
    uvs1: mesh.uvs1 == null
        ? null
        : Float32List.sublistView(mesh.uvs1!, firstVertex * 2),
    tangents: mesh.tangents == null
        ? null
        : Float32List.sublistView(mesh.tangents!, firstVertex * 4),
    influences: mesh.influences == null
        ? null
        : Uint32List.sublistView(
            mesh.influences!,
            firstVertex * SkinInfluences.words,
          ),
    morphs: mesh.morphs?.withRuns(
      Uint32List.sublistView(mesh.morphs!.runs, firstVertex),
    ),
    indices: indices,
    clusters: clusters,
    groups: ClusterGroups(
      clusterStart: clusterStart,
      clusterCount: clusterCounts,
      clusters: Uint32List.fromList(groupClusters),
      outputStart: outputStart,
      outputCount: outputCounts,
      outputs: Uint32List.fromList(groupOutputs),
      sphere: sphere,
      error: error,
      level: level,
    ),
    levelStart: levelStart,
    levelCount: levelCount,
    levelError: levelError,
    bounds: Aabb3.copy(mesh.bounds),
    contentHash: mesh.contentHash,
  )..residentLevel = fromLevel;
}
