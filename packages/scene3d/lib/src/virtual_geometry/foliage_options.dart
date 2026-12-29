import 'package:scene_core/src/base/foundation.dart';

/// How `VirtualGeometry.bakeFoliage` builds the levels of detail.
///
/// Leaves share no edges to collapse, so from afar they merge in pairs that
/// cover as much, and then voxels stand for them.
/// {@category Geometry}
@immutable
class FoliageOptions {
  /// Creates options. The defaults suit leaves up to a few hundred triangles.
  const FoliageOptions({
    this.maxLeafGrowth = 2.0,
    this.voxelFromGrowth = 1.0,
    this.voxelSize,
    this.voxelsPerTriangle = 0.25,
    this.maxVoxelShare = 1 / 3,
    this.minExposure = 0.5,
    this.minVoxelCoverage = 0.0,
    this.partErrorScale = 1.0,
    this.trianglesPerCluster = 128,
    this.clustersPerGroup = 8,
  });

  /// How many times its size a merged leaf may grow. Past it a level only has
  /// fewer leaves.
  final double maxLeafGrowth;

  /// How far leaves have grown when voxels take over. 1 goes from the leaves
  /// straight to voxels, and infinity never makes any.
  final double voxelFromGrowth;

  /// The width of the finest voxels in local units, or null for half a leaf.
  ///
  /// They are made larger where [voxelsPerTriangle] allows no more of them.
  final double? voxelSize;

  /// The most voxels for each triangle that the first of them replace. A leaf
  /// counts as at most four triangles.
  final double voxelsPerTriangle;

  /// The width of the largest voxels, as a share of the radius of the whole.
  final double maxVoxelShare;

  /// The exposure below which leaves become no voxel, from 0 to 1. It only
  /// matters with the `exposureOfTriangle` of the bake.
  final double minExposure;

  /// The share of its face, from 0 to below 1, under which a voxel gives its
  /// leaves to the fullest voxel beside it.
  ///
  /// Thin foliage such as needles leaves many voxels almost empty, and each
  /// still costs time wherever it is on screen. The whole stays as dense, in
  /// fewer and fuller voxels, but looks less feathery up close.
  final double minVoxelCoverage;

  /// How much of the error of merged leaves counts in a part that `placements`
  /// repeats, above 0 and at most 1.
  ///
  /// The error is that of the worst leaf, while the parts of a dense crown
  /// overlap and hide each other's. At a quarter the leaves merge at a quarter
  /// of the distance, which can save a third of the triangles of a forest. When
  /// the whole crown takes over from its parts stays the same.
  final double partErrorScale;

  /// The most triangles in a cluster, up to 128.
  final int trianglesPerCluster;

  /// How many neighboring clusters are simplified together.
  final int clustersPerGroup;

  /// Throws an [ArgumentError] for a value out of range.
  @internal
  void validate() {
    void check(bool isValid, Object? value, String name, String message) {
      if (!isValid) throw ArgumentError.value(value, name, message);
    }

    check(
      maxLeafGrowth >= 1 && maxLeafGrowth.isFinite,
      maxLeafGrowth,
      'maxLeafGrowth',
      'must be at least 1',
    );
    check(
      voxelFromGrowth >= 1 &&
          (voxelFromGrowth <= maxLeafGrowth || voxelFromGrowth.isInfinite),
      voxelFromGrowth,
      'voxelFromGrowth',
      'must lie from 1 to maxLeafGrowth, or be infinite',
    );
    if (voxelSize case final size?) {
      check(size > 0 && size.isFinite, size, 'voxelSize', 'must be positive');
    }
    check(
      voxelsPerTriangle > 0 && voxelsPerTriangle <= 1,
      voxelsPerTriangle,
      'voxelsPerTriangle',
      'must be above 0 and at most 1',
    );
    check(
      maxVoxelShare > 0 && maxVoxelShare <= 1,
      maxVoxelShare,
      'maxVoxelShare',
      'must be above 0 and at most 1',
    );
    check(
      minExposure >= 0 && minExposure <= 1,
      minExposure,
      'minExposure',
      'must lie from 0 to 1',
    );
    check(
      minVoxelCoverage >= 0 && minVoxelCoverage < 1,
      minVoxelCoverage,
      'minVoxelCoverage',
      'must be at least 0 and below 1',
    );
    check(
      partErrorScale > 0 && partErrorScale <= 1,
      partErrorScale,
      'partErrorScale',
      'must be above 0 and at most 1',
    );
    RangeError.checkValueInInterval(
      trianglesPerCluster,
      4,
      128,
      'trianglesPerCluster',
    );
    RangeError.checkValueInInterval(
      clustersPerGroup,
      2,
      64,
      'clustersPerGroup',
    );
  }

  /// Differs for options that bake differently.
  @internal
  String get stamp => [
    maxLeafGrowth,
    voxelFromGrowth,
    voxelSize,
    voxelsPerTriangle,
    maxVoxelShare,
    minExposure,
    minVoxelCoverage,
    partErrorScale,
    trianglesPerCluster,
    clustersPerGroup,
  ].join(',');
}
