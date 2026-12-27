import 'dart:math' as math;

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// The most spot lights with a virtual shadow, and of them with a full map.
const int kVirtualShadowMaxSpots = 256;
const int kVirtualShadowMaxDetailedSpots = 64;

/// The most point and rect area lights with a virtual shadow, and of them with
/// full maps.
const int kVirtualShadowMaxPoints = 64;
const int kVirtualShadowMaxDetailedPoints = 24;

/// The index of the first small map. The full ones count from 1.
const int kVirtualShadowFirstSmallMap = 1024;

/// The finest level of a small map, which has 1024 texels along a side.
const int kVirtualShadowSmallFirstLevel = 4;

/// Where the small maps' blocks start in the page table's first rows, past the
/// most levels a clipmap has.
const int kVirtualShadowSmallTableStart = 2048;

/// The levels of a [VirtualShadowLocalMap], down to a single page.
const int kVirtualShadowLocalLevels = 8;

/// The pages of one spot light's cone or one face of a point light's cube.
///
/// Level 0 has [kVirtualShadowPagesPerSide] pages along each side, 16384
/// texels, and every level after it half as many. A small map, for a light that
/// takes little of the view, starts at [kVirtualShadowSmallFirstLevel].
class VirtualShadowLocalMap extends VirtualShadowSpace {
  VirtualShadowLocalMap(this.index, this.worldToClip)
    : _frustum = Frustum.matrix(worldToClip);

  /// The map's [VirtualShadowPage.map].
  final int index;

  /// World space to the clip space of the whole map.
  final Matrix4 worldToClip;

  final Frustum _frustum;

  /// Whether the map with [index] is a small one.
  static bool isSmall(int index) => index >= kVirtualShadowFirstSmallMap;

  /// The finest level of the map with [index].
  static int firstLevelOf(int index) =>
      isSmall(index) ? kVirtualShadowSmallFirstLevel : 0;

  @override
  int get levelCount => kVirtualShadowLocalLevels;

  /// The pages along a side of [level].
  static int pagesPerSide(int level) => kVirtualShadowPagesPerSide >> level;

  @override
  bool contains(VirtualShadowPage page) =>
      page.level >= firstLevelOf(index) &&
      page.level < levelCount &&
      page.x >= 0 &&
      page.y >= 0 &&
      page.x < pagesPerSide(page.level) &&
      page.y < pagesPerSide(page.level);

  /// The page that covers the whole map.
  VirtualShadowPage get coarsestPage =>
      VirtualShadowPage(levelCount - 1, 0, 0, map: index);

  /// None for a small map, since there may be more of those than fit.
  @override
  Iterable<VirtualShadowPage> get fallbackPages => [
    if (!isSmall(index)) coarsestPage,
  ];

  @override
  Matrix4 pageMatrix(VirtualShadowPage page) {
    final side = pagesPerSide(page.level).toDouble();
    return Matrix4(
          side,
          0.0,
          0.0,
          0.0, //
          0.0,
          side,
          0.0,
          0.0, //
          0.0,
          0.0,
          1.0,
          0.0, //
          side - 2.0 * page.x - 1.0,
          side - 2.0 * page.y - 1.0,
          0.0,
          1.0,
        ) *
        worldToClip;
  }

  @override
  bool Function(VirtualShadowPage page) overlapTest(Aabb3 bounds) {
    if (!_frustum.intersectsWithAabb3(bounds)) return (_) => false;
    var minX = double.infinity;
    var minY = double.infinity;
    var maxX = double.negativeInfinity;
    var maxY = double.negativeInfinity;
    final corner = Vector4.zero();
    for (var i = 0; i < 8; i++) {
      corner.setValues(
        i & 1 == 0 ? bounds.min.x : bounds.max.x,
        i & 2 == 0 ? bounds.min.y : bounds.max.y,
        i & 4 == 0 ? bounds.min.z : bounds.max.z,
        1.0,
      );
      worldToClip.transform(corner);
      // A corner beside or behind the light has no place on the map.
      if (corner.w <= 1e-4) return (_) => true;
      final u = corner.x / corner.w * 0.5 + 0.5;
      final v = corner.y / corner.w * 0.5 + 0.5;
      minX = math.min(minX, u);
      minY = math.min(minY, v);
      maxX = math.max(maxX, u);
      maxY = math.max(maxY, v);
    }
    return (page) {
      final side = pagesPerSide(page.level);
      return page.x <= maxX * side &&
          page.y <= maxY * side &&
          page.x + 1 >= minX * side &&
          page.y + 1 >= minY * side;
    };
  }

  /// Where [level]'s entries start in the block that the map with [index] has
  /// in the page table.
  static (int, int) tableOffset(int index, int level) {
    final first = firstLevelOf(index);
    if (level == first) return (0, 0);
    final side = pagesPerSide(first);
    return (side, side - 2 * pagesPerSide(level));
  }

  /// The width and height of the block that the map with [index] has in the page
  /// table.
  static (int width, int height) tableSize(int index) {
    final side = pagesPerSide(firstLevelOf(index));
    return (side * 3 ~/ 2, side);
  }

  /// The corner of that block in a table as wide as [columns] pages.
  static (int x, int y) tableCorner(int index, int columns) {
    final (width, height) = tableSize(index);
    final small = isSmall(index);
    final left = small ? kVirtualShadowSmallTableStart : 0;
    final place = index - (small ? kVirtualShadowFirstSmallMap : 1);
    final perRow = tablesPerRow(columns, small: small);
    return (
      left + place % perRow * width,
      (small ? 0 : kVirtualShadowPagesPerSide) + place ~/ perRow * height,
    );
  }

  /// The blocks that fit side by side in a table as wide as [columns] pages.
  static int tablesPerRow(int columns, {bool small = false}) {
    final (width, _) = tableSize(small ? kVirtualShadowFirstSmallMap : 1);
    final left = small ? kVirtualShadowSmallTableStart : 0;
    return (columns * kVirtualShadowPageTexels - left) ~/ width;
  }
}
