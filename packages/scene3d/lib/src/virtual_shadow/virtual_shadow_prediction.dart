import 'dart:math' as math;

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_debug_pass.dart'
    show virtualShadowViewToWorld;
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';

/// The level a local light's pages have in a prediction at bias 0.
const int _localLevel = 4;

/// Finds the pages a view may need from its frustum alone, so they can be drawn
/// before the view's depth is known.
///
/// It covers empty space as well, so it takes more pages than the pixels ask
/// for, and picks them coarse enough that no more than [maxPages] come out.
/// [lodBias] is the least that is added to their level, and [pixelWidth] a
/// pixel's width at a distance of 1, or anywhere for an orthographic view.
/// Small maps are left out without [includesSmallMaps].
List<VirtualShadowPage> predictVirtualShadowPages({
  required VirtualShadowPageCache cache,
  required Camera camera,
  required ProjectionParams projection,
  required double pixelWidth,
  required int maxPages,
  double lodBias = 0.0,
  bool includesSmallMaps = false,
}) {
  final view = _FrustumPlanes(virtualShadowViewToWorld(camera), projection);
  final maps = <(VirtualShadowLocalMap, Matrix4)>[];
  for (final map in cache.localMaps.values) {
    if (!includesSmallMaps && VirtualShadowLocalMap.isSmall(map.index)) {
      continue;
    }
    final clipToWorld = Matrix4.zero();
    if (clipToWorld.copyInverse(map.worldToClip) == 0.0) continue;
    // No page of a map is in view when all of the map is outside it.
    if (!view.mayContain(_coneOf(clipToWorld, 0, 0, 1))) continue;
    maps.add((map, clipToWorld));
  }
  for (var addedLevels = lodBias.round(); ; addedLevels++) {
    final isLast = addedLevels >= kVirtualShadowMaxLevels;
    final width = pixelWidth * math.pow(2.0, addedLevels);
    // One page too many is enough to know that these are too fine.
    final most = isLast ? 1 << 30 : maxPages + 1;
    final pages = <VirtualShadowPage>[];
    for (final clipmap in cache.usedClipmaps) {
      if (pages.length >= most) break;
      _addClipmapPages(pages, most, clipmap, camera, projection, width);
    }
    for (final (map, clipToWorld) in maps) {
      if (pages.length >= most) break;
      _addLocalPages(
        pages,
        most,
        map,
        clipToWorld,
        view,
        _localLevel + addedLevels,
      );
    }
    if (pages.length <= maxPages || isLast) return pages;
  }
}

List<Vector3> _slabCorners(
  Matrix4 viewToWorld,
  ProjectionParams projection,
  double near,
  double far,
) => [
  for (final depth in [near, far])
    for (final y in const [-1.0, 1.0])
      for (final x in const [-1.0, 1.0])
        viewToWorld.transformed3(
          Vector3(
            (x - projection.offsetX) *
                projection.scaleX *
                (projection.orthographic ? 1.0 : depth),
            (y - projection.offsetY) *
                projection.scaleY *
                (projection.orthographic ? 1.0 : depth),
            depth,
          ),
        ),
];

// Adds to [out] until it holds [most].
void _addClipmapPages(
  List<VirtualShadowPage> out,
  int most,
  VirtualShadowClipmap clipmap,
  Camera camera,
  ProjectionParams projection,
  double pixelWidth,
) {
  final viewToWorld = virtualShadowViewToWorld(camera);
  final farthest = math.min(projection.far, clipmap.maxDistance);
  final last = clipmap.levelCount - 1;
  // Where the finest levels' windows end, coarser ones take over (see
  // VirtualShadowLevel in virtual_shadow_level.glsl).
  const windowPages = kVirtualShadowPagesPerSide / 2 - 2;
  // The widest a view reaches from its axis.
  final spread = projection.orthographic
      ? 0.0
      : math.sqrt(
          1.0 +
              projection.scaleX * projection.scaleX +
              projection.scaleY * projection.scaleY,
        );
  // The level an orthographic view reads everywhere.
  final orthographicLevel = math.max(
    0,
    (math.log(pixelWidth / clipmap.texelSize) / math.ln2).floor(),
  );
  var near = projection.near;
  for (var level = 0; level <= last && near < farthest; level++) {
    double end;
    if (level == last) {
      end = farthest;
    } else if (projection.orthographic) {
      if (level < orthographicLevel) continue;
      end = farthest;
    } else {
      final texel = clipmap.pageSize(level) / kVirtualShadowPageTexels;
      end = math.min(
        2.0 * texel / pixelWidth,
        windowPages * clipmap.pageSize(level) / spread,
      );
      if (end <= near) continue;
      end = math.min(end, farthest);
    }
    final hull = _convexHull([
      for (final corner in _slabCorners(viewToWorld, projection, near, end))
        _toLight(clipmap, corner),
    ]);
    _addPagesUnder(out, most, hull, clipmap, level);
    if (out.length >= most) return;
    near = end;
  }
}

Vector2 _toLight(VirtualShadowClipmap clipmap, Vector3 point) {
  final offset = point - clipmap.origin;
  return Vector2(offset.dot(clipmap.right), offset.dot(clipmap.up));
}

double _cross(Vector2 o, Vector2 a, Vector2 b) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

// Counterclockwise, by Andrew's monotone chain.
List<Vector2> _convexHull(List<Vector2> points) {
  final sorted = [...points]
    ..sort((a, b) => a.x != b.x ? a.x.compareTo(b.x) : a.y.compareTo(b.y));
  List<Vector2> half(Iterable<Vector2> from) {
    final chain = <Vector2>[];
    for (final point in from) {
      while (chain.length > 1 &&
          _cross(chain[chain.length - 2], chain.last, point) <= 0.0) {
        chain.removeLast();
      }
      chain.add(point);
    }
    return chain..removeLast();
  }

  return [...half(sorted), ...half(sorted.reversed)];
}

void _addPagesUnder(
  List<VirtualShadowPage> out,
  int most,
  List<Vector2> hull,
  VirtualShadowClipmap clipmap,
  int level,
) {
  final size = clipmap.pageSize(level);
  var minX = double.infinity;
  var minY = double.infinity;
  var maxX = double.negativeInfinity;
  var maxY = double.negativeInfinity;
  for (final point in hull) {
    minX = math.min(minX, point.x);
    minY = math.min(minY, point.y);
    maxX = math.max(maxX, point.x);
    maxY = math.max(maxY, point.y);
  }
  final first = clipmap.pageAt(level, minX, minY);
  final last = clipmap.pageAt(level, maxX, maxY);
  for (var y = first.y; y <= last.y; y++) {
    for (var x = first.x; x <= last.x; x++) {
      final page = VirtualShadowPage(level, x, y, map: clipmap.index);
      if (!clipmap.contains(page)) continue;
      var isOutside = false;
      for (var i = 0; i < hull.length && !isOutside; i++) {
        final a = hull[i];
        final b = hull[(i + 1) % hull.length];
        // The page's corner farthest to the edge's inner side.
        final cornerX = (b.y > a.y ? x : x + 1) * size;
        final cornerY = (b.x > a.x ? y + 1 : y) * size;
        isOutside =
            (b.x - a.x) * (cornerY - a.y) - (b.y - a.y) * (cornerX - a.x) < 0.0;
      }
      if (isOutside) continue;
      out.add(page);
      if (out.length >= most) return;
    }
  }
}

void _addLocalPages(
  List<VirtualShadowPage> out,
  int most,
  VirtualShadowLocalMap map,
  Matrix4 clipToWorld,
  _FrustumPlanes view,
  int wantedLevel,
) {
  final level = wantedLevel.clamp(
    VirtualShadowLocalMap.firstLevelOf(map.index),
    kVirtualShadowLocalLevels - 1,
  );
  final side = VirtualShadowLocalMap.pagesPerSide(level);
  for (var y = 0; y < side; y++) {
    for (var x = 0; x < side; x++) {
      if (view.mayContain(_coneOf(clipToWorld, x, y, side))) {
        out.add(VirtualShadowPage(level, x, y, map: map.index));
        if (out.length >= most) return;
      }
    }
  }
}

// The corners of the cone of page ([x], [y]) of a level with [side] pages along
// each side, from near the light to the end of its reach.
List<Vector3> _coneOf(Matrix4 clipToWorld, int x, int y, int side) => [
  for (final z in const [0.0, 1.0])
    for (final cy in [y, y + 1])
      for (final cx in [x, x + 1])
        clipToWorld.perspectiveTransform(
          Vector3(2.0 * cx / side - 1.0, 2.0 * cy / side - 1.0, z),
        ),
];

// The planes of a view, facing in.
class _FrustumPlanes {
  _FrustumPlanes(Matrix4 viewToWorld, ProjectionParams projection)
    : _worldToView = Matrix4.inverted(viewToWorld),
      _projection = projection;

  final Matrix4 _worldToView;
  final ProjectionParams _projection;

  /// False when all of [corners] lie outside one plane.
  bool mayContain(List<Vector3> corners) {
    final outside = List.filled(6, 0);
    for (final corner in corners) {
      final p = _worldToView.transformed3(corner);
      final depth = _projection.orthographic ? 1.0 : p.z;
      final centerX = -_projection.offsetX * _projection.scaleX * depth;
      final centerY = -_projection.offsetY * _projection.scaleY * depth;
      final reachX = _projection.scaleX * depth;
      final reachY = _projection.scaleY * depth;
      if (p.x < centerX - reachX) outside[0]++;
      if (p.x > centerX + reachX) outside[1]++;
      if (p.y < centerY - reachY) outside[2]++;
      if (p.y > centerY + reachY) outside[3]++;
      if (p.z < _projection.near) outside[4]++;
      if (p.z > _projection.far) outside[5]++;
    }
    return !outside.any((count) => count == corners.length);
  }
}
