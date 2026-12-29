import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/node.dart';
import 'package:scene3d/src/light.dart' show ShadowInvalidation;
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/shadow_encoder.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';

class _Caster {
  final Aabb3 bounds = Aabb3();
  bool isBounded = false;
  int geometry = 0;
  int material = 0;
  int instanceRevision = 0;
  int mode = 0;
  int channels = 0;
  bool hasMorph = false;

  /// The joints and the morph weights its shadow was drawn with last.
  Float32List? joints;
  Float32List? weights;
  final Matrix4 transform = Matrix4.zero();
  bool isDynamic = false;
  int changed = 0;
  int seen = 0;
}

/// Finds the casters that changed since the last frame, and marks the pages
/// they were and are in to be drawn again.
class VirtualShadowCasters {
  /// The frames a caster has to keep still to count as static.
  static const int settleFrames = 60;

  final Map<RenderItem, _Caster> _casters = {};
  final Set<_Caster> _dynamic = {};
  int _frame = 0;

  /// Whether [item] moved or changed lately. Its shadow is drawn over the
  /// pages the static pool holds, and is never in them.
  bool isDynamic(RenderItem item) => _casters[item]?.isDynamic ?? false;

  /// The casters that count as dynamic.
  int get dynamicCount => _dynamic.length;

  /// Whether a dynamic caster may reach into [page] of [space].
  bool hasDynamicIn(VirtualShadowPage page, VirtualShadowSpace space) {
    for (final caster in _dynamic) {
      if (!caster.isBounded) return true;
      if (space.overlapTest(caster.bounds)(page)) return true;
    }
    return false;
  }

  /// Forgets every caster, for when the pages are dropped as well.
  void clear() {
    _casters.clear();
    _dynamic.clear();
  }

  // The most frames between two draws of a shadow that a vertex stage moves.
  static const int _longestInterval = 4;

  // Whether a vertex stage may move [item]'s surface with time, near enough to
  // [eye] for its shadow to follow, and it is time to draw it again. A
  // shadowStatic node promises it does not.
  bool _movesItsSurface(
    RenderItem item,
    Vector3? eye,
    double distance,
    double falloff,
  ) {
    if (item.shadowStatic) return false;
    if (item.material.vertexShaderForGeometry(item.geometry) == null) {
      return false;
    }
    final away = _distanceTo(item, eye);
    return away <= distance && _isDue(item, away, falloff);
  }

  // How far [item] is from [eye], or 0 when that is not known.
  static double _distanceTo(RenderItem item, Vector3? eye) {
    final bounds = item.worldBounds;
    if (eye == null || bounds == null) return 0;
    final nearest = Vector3(
      eye.x.clamp(bounds.min.x, bounds.max.x),
      eye.y.clamp(bounds.min.y, bounds.max.y),
      eye.z.clamp(bounds.min.z, bounds.max.z),
    );
    return nearest.distanceTo(eye);
  }

  // Whether the shadow of a surface that keeps moving is drawn again this
  // frame. Past [falloff] that is only every few frames.
  bool _isDue(RenderItem item, double away, double falloff) {
    final bounds = item.worldBounds;
    if (bounds == null || !(away > falloff)) return true;
    final interval = (away / math.max(falloff, 1e-3)).ceil().clamp(
      1,
      _longestInterval,
    );
    // Those with a pose are few and take one frame together, as a frame that
    // draws no page at all saves more than each page does.
    if (_isPosed(item)) return _frame % interval == 0;
    // Neighbors take the same frame, since they share pages, and other places
    // another one.
    final place =
        (bounds.center.x / 16.0).floor() * 7 +
        (bounds.center.z / 16.0).floor() * 13;
    return (_frame + place) % interval == 0;
  }

  // Whether joints or morph targets shape [item].
  static bool _isPosed(RenderItem item) =>
      item.jointsTexture != null || item.morphWeights != null;

  // Whether [item] has another pose than its shadow was drawn with.
  static bool _hasNewPose(RenderItem item, _Caster caster) =>
      !listEquals(_jointsOf(item), caster.joints) ||
      !listEquals(item.morphWeights, caster.weights) ||
      // Joints place the surface in the world themselves.
      (item.jointsTexture == null && item.worldTransform != caster.transform);

  static Float32List? _jointsOf(RenderItem item) =>
      item.jointsTexture == null ? null : item.skin?.currentJointMatrices;

  static Float32List? _kept(Float32List? now, Float32List? last) {
    if (now == null || last == null || now.length != last.length) {
      return now == null ? null : Float32List.fromList(now);
    }
    return last..setAll(0, now);
  }

  /// Compares [items] with the last call's.
  ///
  /// With [separatesStatic] a caster that changed counts as dynamic until it
  /// has kept still for [settleFrames], unless its node promises
  /// `shadowStatic`. Surfaces that a vertex stage moves count as still past
  /// [vertexAnimationDistance] from [eye], and past [vertexAnimationFalloff]
  /// they count as changed only every few frames. So do those with joints or
  /// morph targets, which follow at any distance.
  void update(
    Iterable<RenderItem> items,
    int casterChannelMask,
    VirtualShadowPageCache cache, {
    bool separatesStatic = true,
    Vector3? eye,
    double vertexAnimationDistance = double.infinity,
    double vertexAnimationFalloff = double.infinity,
  }) {
    _frame++;
    for (final item in items) {
      if (!shadowCasterAccepted(
            item,
            ShadowCasterFilter.all,
            casterChannelMask,
          ) ||
          !materialCastsDepthShadow(item.material)) {
        continue;
      }
      var caster = _casters[item];
      final isNew = caster == null;
      caster ??= _casters[item] = _Caster();
      caster.seen = _frame;
      final bounds = item.worldBounds;
      final behavior = item.shadowInvalidation;
      final isPosed = _isPosed(item);
      final changed =
          isNew ||
          behavior == ShadowInvalidation.always ||
          // A skin counts as moving whether or not its joints do.
          (isPosed
              ? _hasNewPose(item, caster) &&
                    _isDue(item, _distanceTo(item, eye), vertexAnimationFalloff)
              : item.isMoving) ||
          (behavior == ShadowInvalidation.auto &&
              _movesItsSurface(
                item,
                eye,
                vertexAnimationDistance,
                vertexAnimationFalloff,
              )) ||
          caster.hasMorph != (item.morphWeights != null) ||
          caster.geometry != item.geometryIdentity ||
          caster.material != item.materialIdentity ||
          caster.instanceRevision != item.instanceRevision ||
          caster.mode != item.shadowCastingMode.index ||
          caster.channels != item.lightChannelMask ||
          caster.isBounded != (bounds != null) ||
          (bounds != null &&
              !isPosed &&
              (caster.bounds.min != bounds.min ||
                  caster.bounds.max != bounds.max));
      final wasDynamic = caster.isDynamic;
      if (!changed || (!isNew && behavior == ShadowInvalidation.never)) {
        if (wasDynamic &&
            (!separatesStatic || _frame - caster.changed > settleFrames)) {
          caster.isDynamic = false;
          _dynamic.remove(caster);
          cache.invalidate(bounds);
        }
        continue;
      }
      if (!isNew) {
        // The static pool holds a caster where it last stood still.
        cache.invalidate(
          caster.isBounded ? caster.bounds : null,
          keepStatic: wasDynamic,
        );
        caster.isDynamic = separatesStatic && !item.shadowStatic;
        if (caster.isDynamic) {
          _dynamic.add(caster);
        } else {
          _dynamic.remove(caster);
        }
      }
      caster.changed = _frame;
      if (debugFrameTraffic != null) {
        final why = isNew
            ? 'new'
            : caster.geometry != item.geometryIdentity
            ? 'geometry'
            : caster.material != item.materialIdentity
            ? 'material'
            : caster.instanceRevision != item.instanceRevision
            ? 'instances'
            : item.isMoving
            ? 'moving'
            : 'bounds or surface';
        debugCountTraffic('shadow $why of ${debugKindOf(item)}', 1);
      }
      cache.invalidate(bounds, keepStatic: caster.isDynamic);
      caster
        ..isBounded = bounds != null
        ..geometry = item.geometryIdentity
        ..material = item.materialIdentity
        ..instanceRevision = item.instanceRevision
        ..mode = item.shadowCastingMode.index
        ..channels = item.lightChannelMask
        ..hasMorph = item.morphWeights != null
        ..joints = _kept(_jointsOf(item), caster.joints)
        ..weights = _kept(item.morphWeights, caster.weights)
        ..transform.setFrom(item.worldTransform);
      if (bounds != null) caster.bounds.copyFrom(bounds);
    }
    if (debugFrameTraffic != null && _frame % 120 == 0) {
      for (final item in _casters.keys) {
        debugCountTraffic('objects of ${debugKindOf(item)}', 1);
      }
    }
    _casters.removeWhere((item, caster) {
      if (caster.seen == _frame) return false;
      if (debugFrameTraffic != null) {
        debugCountTraffic('shadow gone of ${debugKindOf(item)}', 1);
      }
      cache.invalidate(
        caster.isBounded ? caster.bounds : null,
        keepStatic: caster.isDynamic,
      );
      _dynamic.remove(caster);
      return true;
    });
  }
}

// The name of an item's node up to its first number or separator.
String debugKindOf(RenderItem item) => switch (item.sourceNode) {
  final Node node => node.name.replaceAll(RegExp('[0-9:/#(].*'), ''),
  _ => '?',
};

/// The first page along each axis of a level's window in the clipmap with index
/// `map`, or null for one that is not used.
typedef VirtualShadowWindows = (int, int)? Function(int map, int level);

/// Reads the page requests in [pixels] into [cache]. [reachOf] is how far the
/// shadow filter samples around a pixel, in world units for a clipmap and as a
/// fraction of any other map.
void readVirtualShadowRequests(
  Uint8List pixels,
  VirtualShadowPageCache cache,
  VirtualShadowWindows windowOrigin,
  double Function(int map) reachOf,
) {
  final clipmap = cache.clipmap;
  final seen = <int>{};
  var previous = 0;
  for (var i = 0; i + 3 < pixels.length; i += 4) {
    final first = pixels[i] + pixels[i + 1] * 0x100;
    final second = pixels[i + 2] + pixels[i + 3] * 0x100;
    final name = first % 2048;
    if (name == 0) continue;
    final word = first + second * 0x10000;
    // Neighbors mostly want the same page.
    if (word == previous) continue;
    previous = word;
    if (!seen.add(word)) continue;
    final x = second % 128;
    final y = (second >> 7) % 128;
    final insideX = ((first >> 14) + 0.5) / 4;
    final insideY = ((second >> 14) + 0.5) / 4;
    if (name > 16 && name < 1536) {
      final map = name < 512
          ? name - 16
          : name - 512 + kVirtualShadowFirstSmallMap;
      final level = (first >> 11) % 8;
      final side = VirtualShadowLocalMap.pagesPerSide(level);
      cache.requestLocal(
        map,
        level,
        (x + insideX) / side,
        (y + insideY) / side,
        // The place in the page is known to half a fourth.
        reachOf(map) + 0.125 / side,
      );
      continue;
    }
    final map = name <= 16
        ? kVirtualShadowClipmapIndex
        : kVirtualShadowFirstSunMap + (name - 1536) ~/ 16;
    final level = name <= 16 ? name - 1 : (name - 1536) % 16;
    if (level >= clipmap.levelCount) continue;
    final window = windowOrigin(map, level);
    if (window == null) continue;
    final (firstX, firstY) = window;
    final size = clipmap.pageSize(level);
    const pages = kVirtualShadowPagesPerSide;
    cache.requestAround(
      level,
      (firstX + (x - firstX) % pages + insideX) * size,
      (firstY + (y - firstY) % pages + insideY) * size,
      reachOf(map) + 0.125 * size,
      map: map,
    );
  }
}
