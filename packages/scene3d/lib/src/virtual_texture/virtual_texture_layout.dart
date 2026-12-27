import 'package:scene_core/src/base/foundation.dart';

/// How a runtime virtual texture divides its area into pages, and how many of
/// them it keeps.
///
/// The area is a square covered by a pyramid of pages. Level 0 has the finest
/// texels, and each level after it half the pages a side, up to one page over
/// everything. Pages are baked as pixels ask for them and kept in one atlas, the
/// pool, which every level shares.
/// {@category Rendering}
@immutable
class VirtualTextureLayout {
  /// Covers an area [extent] a side with texels of [finestTexelSize] or a
  /// little finer. Both are in the coordinates materials look the texture up
  /// with: world units, or texture coordinates.
  ///
  /// [pageSize] is the texels a side of a page, and [borderSize] the texels
  /// around it that filtering may reach into. The pool holds [poolColumns] by
  /// [poolRows] pages.
  factory VirtualTextureLayout({
    required double extent,
    double finestTexelSize = 0.005,
    int pageSize = 128,
    int borderSize = 4,
    int poolColumns = 30,
    int poolRows = 30,
  }) {
    if (!(extent > 0 && extent.isFinite)) {
      throw ArgumentError.value(extent, 'extent', 'must be positive');
    }
    if (!(finestTexelSize > 0 && finestTexelSize.isFinite)) {
      throw ArgumentError.value(
        finestTexelSize,
        'finestTexelSize',
        'must be positive',
      );
    }
    if (pageSize < 16) throw RangeError.range(pageSize, 16, null, 'pageSize');
    if (borderSize < 1) {
      throw RangeError.range(borderSize, 1, null, 'borderSize');
    }
    // The page table stores a pool position in a byte per axis.
    RangeError.checkValueInInterval(poolColumns, 1, 256, 'poolColumns');
    RangeError.checkValueInInterval(poolRows, 1, 256, 'poolRows');
    var levelCount = 1;
    while (extent / (pageSize << (levelCount - 1)) > finestTexelSize) {
      if (levelCount == maxLevels) {
        throw ArgumentError.value(
          finestTexelSize,
          'finestTexelSize',
          'too fine for an extent of $extent, at least '
              '${extent / (pageSize << (maxLevels - 1))} with pages of '
              '$pageSize',
        );
      }
      levelCount++;
    }
    return VirtualTextureLayout._(
      extent,
      pageSize,
      borderSize,
      poolColumns,
      poolRows,
      levelCount,
    );
  }

  const VirtualTextureLayout._(
    this.extent,
    this.pageSize,
    this.borderSize,
    this.poolColumns,
    this.poolRows,
    this.levelCount,
  );

  /// The most levels a layout can have, 1024 pages a side at the finest. More
  /// would make the page table too large to redraw as pages come and go.
  static const int maxLevels = 11;

  /// The side of the covered area.
  final double extent;

  final int pageSize;
  final int borderSize;
  final int poolColumns;
  final int poolRows;
  final int levelCount;

  /// How many pages the pool holds.
  int get poolPageCount => poolColumns * poolRows;

  /// The side of a page in the pool, borders included.
  int get paddedPageSize => pageSize + 2 * borderSize;

  /// The size of each layer's atlas in texels.
  int get atlasWidth => poolColumns * paddedPageSize;
  int get atlasHeight => poolRows * paddedPageSize;

  /// How many pages [level] has a side.
  int pagesPerSide(int level) => 1 << (levelCount - 1 - level);

  /// The side of a page of [level].
  double pageExtent(int level) => extent / pagesPerSide(level);

  /// The side of a texel of [level].
  double texelSize(int level) => pageExtent(level) / pageSize;

  @override
  String toString() =>
      'VirtualTextureLayout($extent units, $levelCount levels from '
      '${texelSize(0)}, $poolPageCount pages of $pageSize)';
}

/// One page of a runtime virtual texture. [x] and [y] count pages of [level]
/// from the area's first corner.
/// {@category Rendering}
@immutable
class VirtualTexturePage {
  const VirtualTexturePage(this.level, this.x, this.y);

  final int level;
  final int x;
  final int y;

  /// The page of the next coarser level that covers this one.
  VirtualTexturePage get parent =>
      VirtualTexturePage(level + 1, x >> 1, y >> 1);

  @override
  bool operator ==(Object other) =>
      other is VirtualTexturePage &&
      other.level == level &&
      other.x == x &&
      other.y == y;

  @override
  int get hashCode => Object.hash(level, x, y);

  @override
  String toString() => 'VirtualTexturePage(level $level, $x, $y)';
}
