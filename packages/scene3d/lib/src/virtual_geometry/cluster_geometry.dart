import 'package:scene3d/src/geometry/geometry.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_rays.dart';
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart'
    show VirtualGeometryMask;

/// A geometry that is drawn from clusters where a view can, and as its own
/// simplified mesh elsewhere.
abstract interface class ClusterGeometry implements Geometry {
  /// The clusters as the tables take them, for a mesh that is not streamed.
  PackedClusterMesh get packed;

  /// As [packed], for the part of an [assembly].
  PackedClusterMesh get packedPart;

  /// The part placed many times that [packed] stands for from afar, or null.
  ClusterAssembly? get assembly;

  /// Where the clusters are loaded from, or null when all are in memory.
  VirtualGeometryStream? get stream;

  /// How joints move the clusters, or null when none do.
  ClusterSkin? get skin;

  /// How morph targets move the clusters, or null when none do.
  ClusterMorphs? get morphs;

  /// The height map that moves the clusters while they are drawn, and how many of
  /// its pixels lie along a local unit, or null.
  ({SurfaceDisplacement map, double pixelsPerUnit})? get heightMap;

  /// The clusters for a ray, or null when the simplified mesh is as good.
  ClusterRays? get rays;

  VirtualGeometryMask? get mask;

  /// The clusters of every level together.
  int get clusterCount;
}
