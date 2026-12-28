import 'dart:math' as math;

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

export 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// The most levels a clipmap has.
const int kVirtualShadowMaxLevels = 16;

/// Where a directional light's virtual pages lie in the world.
///
/// Light space has x and y across the light and z along it, in world units
/// from [origin]. Every level shares one depth range, so depths from different
/// levels compare directly.
class VirtualShadowClipmap extends VirtualShadowSpace {
  VirtualShadowClipmap({
    required this.texelSize,
    required this.maxDistance,
    this.index = kVirtualShadowClipmapIndex,
  }) : levelCount = _levelsFor(texelSize, maxDistance);

  /// The [VirtualShadowPage.map] of its pages.
  final int index;

  /// The side of a level 0 texel, in world units.
  final double texelSize;

  /// How far from the eye shadows are drawn.
  final double maxDistance;

  /// Enough levels for a few pages of the last to cover [maxDistance].
  @override
  final int levelCount;

  static int _levelsFor(double texelSize, double maxDistance) {
    final page = texelSize * kVirtualShadowPageTexels;
    final levels = (math.log(maxDistance / page) / math.ln2).ceil();
    return levels.clamp(1, kVirtualShadowMaxLevels);
  }

  /// The light may turn this far before the pages are laid out again.
  static const double directionTolerance = 1e-4;

  /// The point light space is measured from.
  final Vector3 origin = Vector3.zero();

  /// The light's axes in the world: across, up, and along its travel.
  final Vector3 right = Vector3.zero();
  final Vector3 up = Vector3.zero();
  final Vector3 direction = Vector3.zero();

  /// The eye in light space.
  double eyeX = 0.0;
  double eyeY = 0.0;

  /// Whether [place] has run.
  bool get isPlaced => _isPlaced;
  bool _isPlaced = false;

  /// Toward the light, casters are caught this far from [origin].
  double get casterReach => 4.0 * maxDistance;

  /// The world depth that light-clip z 0 to 1 spans.
  double get depthRange => casterReach + 2.0 * maxDistance;

  /// The side of a page of [level], in world units.
  double pageSize(int level) =>
      level >= 0 && level < levelCount ? _pageSizes[level] : _pageSizeOf(level);

  late final List<double> _pageSizes = List.generate(levelCount, _pageSizeOf);

  double _pageSizeOf(int level) =>
      texelSize * kVirtualShadowPageTexels * math.pow(2.0, level);

  /// Moves the clipmap to [eye] under a light travelling along [direction].
  ///
  /// Returns null while the drawn pages stay valid. When the light turned or
  /// the eye left the depth range, every page has to be drawn again, and the
  /// result maps a page to the one at the same place in the new layout.
  VirtualShadowPage Function(VirtualShadowPage)? place(
    Vector3 eye,
    Vector3 direction,
  ) {
    final along = direction.normalized();
    final toEye = eye - origin;
    if (_isPlaced &&
        along.distanceToSquared(this.direction) <
            directionTolerance * directionTolerance &&
        toEye.dot(this.direction).abs() < 0.5 * maxDistance) {
      eyeX = toEye.dot(right);
      eyeY = toEye.dot(up);
      return null;
    }
    final oldRight = right.clone();
    final oldUp = up.clone();
    final oldEyeX = eyeX;
    final oldEyeY = eyeY;
    final wasPlaced = _isPlaced;
    this.direction.setFrom(along);
    final reference = along.y.abs() > 0.99
        ? Vector3(0.0, 0.0, 1.0)
        : Vector3(0.0, 1.0, 0.0);
    right.setFrom(along.cross(reference)..normalize());
    up.setFrom(right.cross(along)..normalize());
    origin.setFrom(eye);
    eyeX = 0.0;
    eyeY = 0.0;
    _isPlaced = true;
    return (page) {
      if (!wasPlaced) return page;
      // The page's middle at the eye's depth, seen from the new light.
      final size = pageSize(page.level);
      final offset =
          oldRight * ((page.x + 0.5) * size - oldEyeX) +
          oldUp * ((page.y + 0.5) * size - oldEyeY);
      return pageAt(page.level, offset.dot(right), offset.dot(up));
    };
  }

  /// The page of [level] at light-space ([x], [y]).
  VirtualShadowPage pageAt(int level, double x, double y) {
    final size = pageSize(level);
    return VirtualShadowPage(
      level,
      (x / size).floor(),
      (y / size).floor(),
      map: index,
    );
  }

  /// The first page along each axis of [level]'s window.
  (int, int) windowOrigin(int level) {
    final size = pageSize(level);
    const half = kVirtualShadowPagesPerSide ~/ 2;
    return ((eyeX / size).floor() - half, (eyeY / size).floor() - half);
  }

  @override
  bool contains(VirtualShadowPage page) {
    if (page.level < 0 || page.level >= levelCount) return false;
    final (x, y) = windowOrigin(page.level);
    return page.x >= x &&
        page.y >= y &&
        page.x < x + kVirtualShadowPagesPerSide &&
        page.y < y + kVirtualShadowPagesPerSide;
  }

  /// The coarsest level's pages within [maxDistance] of the eye.
  @override
  Iterable<VirtualShadowPage> get fallbackPages sync* {
    final level = levelCount - 1;
    final first = pageAt(level, eyeX - maxDistance, eyeY - maxDistance);
    final last = pageAt(level, eyeX + maxDistance, eyeY + maxDistance);
    for (var y = first.y; y <= last.y; y++) {
      for (var x = first.x; x <= last.x; x++) {
        final page = VirtualShadowPage(level, x, y, map: index);
        if (contains(page)) yield page;
      }
    }
  }

  /// World space to light space, with x and y in world units and z from 0 to 1
  /// over [depthRange].
  Matrix4 get worldToLight {
    final scale = 1.0 / depthRange;
    return Matrix4(
      right.x,
      up.x,
      direction.x * scale,
      0.0, //
      right.y,
      up.y,
      direction.y * scale,
      0.0, //
      right.z,
      up.z,
      direction.z * scale,
      0.0, //
      -origin.dot(right),
      -origin.dot(up),
      (casterReach - origin.dot(direction)) * scale,
      1.0,
    );
  }

  @override
  Matrix4 pageMatrix(VirtualShadowPage page) {
    final size = pageSize(page.level);
    return Matrix4(
          2.0 / size,
          0.0,
          0.0,
          0.0, //
          0.0,
          2.0 / size,
          0.0,
          0.0, //
          0.0,
          0.0,
          1.0,
          0.0, //
          -2.0 * page.x - 1.0,
          -2.0 * page.y - 1.0,
          0.0,
          1.0,
        ) *
        worldToLight;
  }

  @override
  bool Function(VirtualShadowPage page) overlapTest(Aabb3 bounds) {
    final (minX, minY, maxX, maxY) = footprint(bounds);
    return (page) {
      final size = pageSize(page.level);
      return page.x * size <= maxX &&
          page.y * size <= maxY &&
          (page.x + 1) * size >= minX &&
          (page.y + 1) * size >= minY;
    };
  }

  /// The light-space rectangle [bounds] covers, as (min x, min y, max x,
  /// max y).
  (double, double, double, double) footprint(Aabb3 bounds) {
    final center = bounds.center - origin;
    final half = (bounds.max - bounds.min) * 0.5;
    double reach(Vector3 axis) =>
        half.x * axis.x.abs() + half.y * axis.y.abs() + half.z * axis.z.abs();
    final x = center.dot(right);
    final y = center.dot(up);
    final rx = reach(right);
    final ry = reach(up);
    return (x - rx, y - ry, x + rx, y + ry);
  }
}
