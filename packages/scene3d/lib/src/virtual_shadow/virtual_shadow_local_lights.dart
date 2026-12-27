import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/components/component.dart';
import 'package:scene3d/src/components/directional_light_component.dart';
import 'package:scene3d/src/components/point_light_component.dart';
import 'package:scene3d/src/components/rect_area_light_component.dart';
import 'package:scene3d/src/components/spot_light_component.dart';
import 'package:scene3d/src/light.dart';
import 'package:scene3d/src/render/point_shadow.dart';
import 'package:scene3d/src/render/shadow_caster_selection.dart';
import 'package:scene3d/src/render/spot_shadow.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_uploads.dart';

/// The maps this frame's shadow-casting lights have, besides the primary
/// directional one.
class VirtualShadowLocalMaps {
  VirtualShadowLocalMaps(this.spots, this.points, this.suns);

  /// The map of each spot, in the order of its [SpotShadowFrame].
  final List<int> spots;

  /// The first of the six maps, one per cube face, of each point or rect area
  /// light, in the order of its [PointShadowFrame].
  final List<int> points;

  /// The clipmap of each directional light after the primary one.
  final Map<DirectionalLightComponent, int> suns;
}

/// One local map in use, with what its light asks of the casters.
class VirtualShadowLocalLight {
  VirtualShadowLocalLight(
    this.map, {
    required this.casterFaces,
    required this.casterChannelMask,
    required this.revision,
    this.isOnDemand = false,
  });

  final VirtualShadowLocalMap map;
  final ShadowCasterFaces casterFaces;
  final int casterChannelMask;

  /// Changes when the light asks for its shadow to be drawn again.
  final int revision;

  /// Whether casters that change leave the shadow as it is.
  final bool isOnDemand;

  /// Whether pages drawn for [other] would hold other casters.
  bool differsFrom(VirtualShadowLocalLight other) =>
      casterFaces != other.casterFaces ||
      casterChannelMask != other.casterChannelMask ||
      revision != other.revision;
}

/// Gives spot, point, and rect area lights their maps, the same ones for as
/// long as a light casts a shadow.
class VirtualShadowLocalLights {
  final Map<SpotLightComponent, int> _spots = {};
  final Map<PointLightComponent, int> _points = {};
  final Map<DirectionalLightComponent, int> _suns = {};

  /// The directional lights after the primary one that cast, by their clipmap's
  /// index.
  Map<int, DirectionalLightComponent> get suns => {
    for (final MapEntry(:key, :value) in _suns.entries) value: key,
  };

  /// The maps in use, by index.
  Map<int, VirtualShadowLocalLight> get lights => _lights;
  final Map<int, VirtualShadowLocalLight> _lights = {};

  /// The lights this frame, in slot order.
  SpotShadowFrame? spotFrame;
  PointShadowFrame? pointFrame;
  VirtualShadowLocalMaps maps = VirtualShadowLocalMaps(
    const [],
    const [],
    const {},
  );

  // Gives each of [casters] a map, or a run of [stride] maps, and keeps those of
  // the last frame. The [detailed] largest get full ones, from [firstFull].
  static List<int> _assign<T extends Object>(
    Map<T, int> maps,
    List<T> casters, {
    required int budget,
    required int detailed,
    required int firstFull,
    required int firstSmall,
    required int stride,
    required double Function(T) sizeOf,
  }) {
    var full = casters.toSet();
    final present = full;
    if (casters.length > detailed) {
      double rankOf(T light) {
        final map = maps[light];
        final wasFull = map != null && !VirtualShadowLocalMap.isSmall(map);
        return sizeOf(light) * (wasFull ? kShadowSlotHysteresis : 1.0);
      }

      final ranks = {for (final light in casters) light: rankOf(light)};
      final ranked = [...casters]
        ..sort((a, b) => ranks[b]!.compareTo(ranks[a]!));
      full = ranked.take(detailed).toSet();
    }
    maps.removeWhere((light, map) {
      if (!present.contains(light)) return true;
      final isFull = full.contains(light);
      final place = map - (isFull ? firstFull : firstSmall);
      final count = isFull ? detailed : budget - detailed;
      return VirtualShadowLocalMap.isSmall(map) == isFull ||
          place < 0 ||
          place >= count * stride ||
          place % stride != 0;
    });
    final used = maps.values.toSet();
    int next(int first) {
      var map = first;
      while (!used.add(map)) {
        map += stride;
      }
      return map;
    }

    return [
      for (final light in casters)
        maps[light] ??= next(full.contains(light) ? firstFull : firstSmall),
    ];
  }

  /// Takes this frame's casters. Spots come first in the page table, at the
  /// places [settings] has for them, then the point lights' faces.
  ///
  /// [views] tells which lights are largest on screen and so get the detailed
  /// maps. Without it the first do. [suns] are the directional lights that cast
  /// besides the primary one, strongest first.
  VirtualShadowLocalMaps update(
    VirtualShadowMap settings,
    SpotShadowFrame? spots,
    PointShadowFrame? points, {
    ShadowViewVolumes? views,
    List<DirectionalLightComponent> suns = const [],
  }) {
    final casting = suns.take(settings.maxDirectionalShadows - 1).toSet();
    final lastSun =
        kVirtualShadowFirstSunMap + settings.maxDirectionalShadows - 2;
    _suns.removeWhere((sun, map) => !casting.contains(sun) || map > lastSun);
    for (final sun in casting) {
      _suns[sun] ??= Iterable.generate(
        kVirtualShadowMaxSuns - 1,
        (i) => kVirtualShadowFirstSunMap + i,
      ).firstWhere((map) => !_suns.containsValue(map));
    }
    _rowsTexture = null;
    _uploads.recycle();
    spotFrame = spots;
    pointFrame = points;
    final detailedSpots = _detailedSpots(settings);
    maps = VirtualShadowLocalMaps(
      _assign(
        _spots,
        spots?.casters ?? const <SpotLightComponent>[],
        budget: settings.maxSpotShadows,
        detailed: detailedSpots,
        firstFull: kVirtualShadowClipmapIndex + 1,
        firstSmall: kVirtualShadowFirstSmallMap,
        stride: 1,
        sizeOf: (spot) => views?.apparentSize(spotInfluenceBounds(spot)) ?? 0.0,
      ),
      _assign(
        _points,
        points?.casters ?? const <PointLightComponent>[],
        budget: settings.maxPointShadows,
        detailed: _detailedPoints(settings),
        firstFull: kVirtualShadowClipmapIndex + 1 + detailedSpots,
        firstSmall:
            kVirtualShadowFirstSmallMap +
            settings.maxSpotShadows -
            detailedSpots,
        stride: kPointShadowFaces,
        sizeOf: (point) =>
            views?.apparentSize(
              Sphere.centerRadius(point.worldPosition, point.light.range),
            ) ??
            0.0,
      ),
      _suns,
    );
    _lights.clear();
    _radii.clear();
    for (var i = 0; i < maps.spots.length; i++) {
      final light = spots!.casters[i].light;
      _radii[maps.spots[i]] = filterRadius(light.shadowSoftness);
      _lights[maps.spots[i]] = VirtualShadowLocalLight(
        VirtualShadowLocalMap(maps.spots[i], spots.matrices[i]),
        casterFaces: light.shadowCasterFaces,
        casterChannelMask: light.shadowCasterChannelMask,
        revision: light.shadowRevision,
        isOnDemand: light.shadowRefreshMode == ShadowRefreshMode.onDemand,
      );
    }
    for (var i = 0; i < maps.points.length; i++) {
      final light = points!.casters[i].light;
      for (var face = 0; face < kPointShadowFaces; face++) {
        final index = maps.points[i] + face;
        _radii[index] = filterRadius(light.shadowSoftness);
        _lights[index] = VirtualShadowLocalLight(
          VirtualShadowLocalMap(index, points.faceMatrix(i, face)),
          casterFaces: light.shadowCasterFaces,
          casterChannelMask: light.shadowCasterChannelMask,
          revision: 0,
        );
      }
    }
    return maps;
  }

  /// The radius of a light's shadow filter as a fraction of its map. Matches
  /// SampleSpotShadowScaled and SamplePointShadow.
  static double filterRadius(double softness) =>
      math.max(softness, 0.0) * 0.004;

  /// The filter radius of the light that has [map].
  double radiusOf(int map) => _radii[map] ?? 0.0;
  final Map<int, double> _radii = {};

  /// The lights as the request shaders read them, [lightCount] rows of
  /// [_texelsPerLight] (see virtual_shadow_requests.glsl).
  gpu.Texture get rowsTexture => _rowsTexture ??= _uploadRows();
  gpu.Texture? _rowsTexture;

  final VirtualShadowUploads _uploads = VirtualShadowUploads();
  int _rowCount = 8;

  static const int _texelsPerLight = 5;

  /// The lights with maps, a point light once.
  int get lightCount => maps.spots.length + maps.points.length;

  gpu.Texture _uploadRows() {
    // Always as high as the most lights so far, so the textures are kept.
    final height = _rowCount = math.max(lightCount, _rowCount);
    final rows = Float32List(height * _texelsPerLight * 4);
    var row = 0;
    for (var i = 0; i < maps.spots.length; i++, row += _texelsPerLight * 4) {
      final matrix = spotFrame!.matrices[i];
      final across = Vector3(
        matrix.entry(0, 0),
        matrix.entry(0, 1),
        matrix.entry(0, 2),
      );
      rows
        ..setAll(row, matrix.storage)
        ..[row + 16] = maps.spots[i].toDouble()
        ..[row + 17] = 1.0 / math.max(across.length, 1e-4)
        ..[row + 18] = radiusOf(maps.spots[i]);
    }
    for (var i = 0; i < maps.points.length; i++, row += _texelsPerLight * 4) {
      final component = pointFrame!.casters[i];
      final position = component.worldPosition;
      rows
        ..[row] = position.x
        ..[row + 1] = position.y
        ..[row + 2] = position.z
        ..[row + 3] = component.light.shadowFar
        ..[row + 16] = maps.points[i].toDouble()
        ..[row + 17] = 1.0
        ..[row + 18] = radiusOf(maps.points[i])
        ..[row + 19] = 1.0;
    }
    return _uploads.upload(
      rows,
      _texelsPerLight,
      height,
      gpu.PixelFormat.r32g32b32a32Float,
    );
  }

  /// Releases the textures.
  void dispose() {
    _uploads.dispose();
    _rowsTexture = null;
  }

  /// Writes the maps of [light] as the debug shader reads them, six matrices at
  /// [offset] and four vectors after them. Leaves zeros for a light without
  /// maps.
  void packDebug(Component light, Float32List out, int offset) {
    final spot = spotFrame?.casters.indexWhere((other) => other == light) ?? -1;
    final point =
        pointFrame?.casters.indexWhere(
          (other) =>
              other == light ||
              (other is RectAreaShadowCaster && other.source == light),
        ) ??
        -1;
    final int first;
    final int count;
    // Half the light's own axes, in the world.
    var across = Vector3.zero();
    var up = Vector3.zero();
    final double depthBias;
    final double normalBias;
    if (spot >= 0) {
      first = maps.spots[spot];
      count = 1;
      final settings = spotFrame!.casters[spot].light;
      depthBias = settings.shadowDepthBias;
      normalBias = settings.shadowNormalBias;
    } else if (point >= 0) {
      first = maps.points[point];
      count = kPointShadowFaces;
      final settings = pointFrame!.casters[point].light;
      depthBias = settings.shadowDepthBias;
      normalBias = settings.shadowNormalBias;
      final caster = pointFrame!.casters[point];
      if (caster is RectAreaShadowCaster) {
        final panel = caster.source;
        across = panel.worldRight * (0.5 * panel.light.width);
        up = panel.worldUp * (0.5 * panel.light.height);
      }
    } else {
      return;
    }
    for (var i = 0; i < count; i++) {
      out.setAll(offset + i * 16, _lights[first + i]!.map.worldToClip.storage);
    }
    out
      ..[offset + 96] = first.toDouble()
      ..[offset + 97] = count.toDouble()
      ..[offset + 98] = radiusOf(first)
      ..[offset + 100] = depthBias
      ..[offset + 101] = normalBias
      ..[offset + 102] = spot >= 0
          ? spotFrame!.casters[spot].light.radius
          : pointFrame!.casters[point].light.radius
      ..[offset + 104] = across.x
      ..[offset + 105] = across.y
      ..[offset + 106] = across.z
      ..[offset + 108] = up.x
      ..[offset + 109] = up.y
      ..[offset + 110] = up.z;
  }

  static int _detailedSpots(VirtualShadowMap settings) =>
      math.min(settings.maxSpotShadows, settings.detailedSpotShadows);

  static int _detailedPoints(VirtualShadowMap settings) =>
      math.min(settings.maxPointShadows, settings.detailedPointShadows);

  /// The most full and small maps [settings] can ask for.
  static ({int full, int small}) capacityFor(VirtualShadowMap settings) {
    final spots = _detailedSpots(settings);
    final points = _detailedPoints(settings);
    return (
      full: spots + points * kPointShadowFaces,
      small:
          settings.maxSpotShadows -
          spots +
          (settings.maxPointShadows - points) * kPointShadowFaces,
    );
  }
}
