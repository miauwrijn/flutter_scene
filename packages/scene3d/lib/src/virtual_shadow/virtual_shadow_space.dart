import 'package:vector_math/vector_math.dart';

/// Texels along a page's side.
const int kVirtualShadowPageTexels = 128;

/// Pages along the side of a level's window or of a local map's finest level.
const int kVirtualShadowPagesPerSide = 128;

/// The [VirtualShadowPage.map] of the primary directional light's clipmap.
const int kVirtualShadowClipmapIndex = 0;

/// The most directional lights with a virtual shadow.
const int kVirtualShadowMaxSuns = 4;

/// The [VirtualShadowPage.map] of the first clipmap of the other directional
/// lights.
const int kVirtualShadowFirstSunMap = 4096;

/// Whether [map] is a directional light's clipmap.
bool isVirtualShadowSunMap(int map) =>
    map == kVirtualShadowClipmapIndex || map >= kVirtualShadowFirstSunMap;

/// One page of a [VirtualShadowSpace]. [x] and [y] count pages of [level] from
/// the space's origin.
class VirtualShadowPage {
  const VirtualShadowPage(
    this.level,
    this.x,
    this.y, {
    this.map = kVirtualShadowClipmapIndex,
  });

  /// The space the page is in, by its place in the page table.
  final int map;
  final int level;
  final int x;
  final int y;

  /// The page of the next coarser level that covers this one.
  VirtualShadowPage get parent =>
      VirtualShadowPage(level + 1, (x / 2).floor(), (y / 2).floor(), map: map);

  @override
  bool operator ==(Object other) =>
      other is VirtualShadowPage &&
      other.map == map &&
      other.level == level &&
      other.x == x &&
      other.y == y;

  @override
  int get hashCode => Object.hash(map, level, x, y);

  @override
  String toString() => 'VirtualShadowPage($level, $x, $y, map: $map)';
}

/// How one shadow projection is split into pages.
abstract class VirtualShadowSpace {
  /// The levels, each half as fine as the one before.
  int get levelCount;

  /// Whether [page] can be drawn for this space now.
  bool contains(VirtualShadowPage page);

  /// The pages that stay drawn, so that every pixel has something to fall back
  /// to.
  Iterable<VirtualShadowPage> get fallbackPages;

  /// World space to the clip space that draws [page] over a whole viewport.
  Matrix4 pageMatrix(VirtualShadowPage page);

  /// A test for whether a caster within [bounds] may reach into a page.
  bool Function(VirtualShadowPage page) overlapTest(Aabb3 bounds);
}
