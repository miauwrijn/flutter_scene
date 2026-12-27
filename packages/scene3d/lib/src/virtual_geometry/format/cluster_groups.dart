import 'dart:typed_data';

/// The group table of a [ClusterMesh]: which clusters were simplified together.
///
/// The members of a group are drawn or replaced as a unit. Choosing clusters
/// does not read this, since [MeshClusters] repeats every number it needs.
class ClusterGroups {
  ClusterGroups({
    required this.clusterStart,
    required this.clusterCount,
    required this.clusters,
    required this.outputStart,
    required this.outputCount,
    required this.outputs,
    required this.sphere,
    required this.error,
    required this.level,
  }) : assert(clusterCount.length == clusterStart.length),
       assert(outputStart.length == clusterStart.length),
       assert(outputCount.length == clusterStart.length),
       assert(sphere.length == clusterStart.length * 4),
       assert(error.length == clusterStart.length),
       assert(level.length == clusterStart.length);

  /// Per group: the range in [clusters] holding the cluster ids this group
  /// **replaces** (its members, at [level]).
  final Uint32List clusterStart;
  final Uint32List clusterCount;
  final Uint32List clusters;

  /// Per group: the range in [outputs] holding the cluster ids this group
  /// **produced** by simplifying its members (at `level + 1`).
  final Uint32List outputStart;
  final Uint32List outputCount;
  final Uint32List outputs;

  /// The group's sphere, `x, y, z, radius`. It encloses the spheres of all its
  /// members, so the projected error only grows toward coarser levels.
  final Float32List sphere;

  /// The object-space error of replacing the members with the outputs, at
  /// least the largest error already carried by a member.
  final Float32List error;

  /// The level of the group's members. Its outputs are at `level + 1`.
  final Uint8List level;

  int get length => clusterStart.length;
}
