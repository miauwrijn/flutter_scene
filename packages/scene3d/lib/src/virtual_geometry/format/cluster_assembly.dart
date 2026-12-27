import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';

/// A mesh placed many times, with the mesh that stands for all of it from afar
/// kept elsewhere.
class ClusterAssembly {
  ClusterAssembly({
    required this.part,
    required this.placements,
    required this.shades,
    required this.partGroups,
  }) : assert(placements.length == shades.length * 16),
       assert(partGroups.length == shades.length * 5);

  final ClusterMesh part;

  /// Per placement: its column-major 4x4 matrix.
  final Float32List placements;

  /// Per placement: what its color is multiplied by.
  final Float32List shades;

  /// Per placement: the sphere and error of the group it merges in, which say
  /// when the far mesh takes over.
  final Float32List partGroups;

  int get length => shades.length;
}

/// A [ClusterAssembly] whose part is split into pages.
class StreamedAssembly {
  StreamedAssembly({
    required this.part,
    required this.rootPage,
    required this.placements,
    required this.shades,
    required this.partGroups,
    required this.pageOfPlacement,
  }) : assert(placements.length == shades.length * 16),
       assert(partGroups.length == shades.length * 5),
       assert(pageOfPlacement.length == shades.length);

  final StreamedClusterMesh part;

  /// Page 0 of [part].
  final PackedClusterPage rootPage;

  /// As those of [ClusterAssembly].
  final Float32List placements, shades, partGroups;

  /// Per placement: the page of the far mesh it is drawn with, or 0 when it
  /// always is.
  final Uint32List pageOfPlacement;

  int get length => shades.length;
}
