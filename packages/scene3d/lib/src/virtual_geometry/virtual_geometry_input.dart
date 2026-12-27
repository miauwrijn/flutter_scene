import 'package:scene3d/src/virtual_geometry/foliage_options.dart';

/// A mesh for `buildVirtualGeometry` to split into pages.
class VirtualGeometryInput {
  const VirtualGeometryInput({
    required this.name,
    required this.source,
    this.mesh,
    this.fallbackError,
    this.foliage,
    this.leafCoverage = 1.0,
    this.fallbackTriangles = 20000,
    this.pageBytes = 128 << 10,
    this.trianglesPerCluster = 128,
    this.clustersPerGroup = 8,
  });

  /// What `loadVirtualGeometry` finds it by.
  final String name;

  /// The `.glb` file the mesh is in, relative to the package root.
  final String source;

  /// The name of the mesh in that file, which may be left out when it has only
  /// one. Its primitives become one geometry and share a material. The
  /// transforms of nodes are not applied.
  final String? mesh;

  /// How far the simplified mesh may lie from the full one, in local units. By
  /// default a thousandth of the diagonal of the bounds.
  final double? fallbackError;

  /// Set for leaves, needles or grass, which are baked as
  /// `VirtualGeometry.bakeFoliage` does. Its [FoliageOptions.trianglesPerCluster]
  /// and [FoliageOptions.clustersPerGroup] then count, and [fallbackError] does
  /// not.
  final FoliageOptions? foliage;

  /// The share of the triangles of [foliage] that an alpha mask leaves.
  final double leafCoverage;

  /// About the most triangles in the simplified mesh of [foliage].
  final int fallbackTriangles;

  /// About how large a page is. Smaller ones follow the view more closely, and
  /// larger ones make fewer files.
  final int pageBytes;

  /// The most triangles in a cluster, up to 128.
  final int trianglesPerCluster;

  /// How many neighboring clusters are simplified together, 2 to 64.
  final int clustersPerGroup;
}
