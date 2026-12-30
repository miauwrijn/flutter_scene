import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/readback_ring.dart';
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/depth_of_field.dart';
import 'package:scene3d/src/light.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show cullTranslucentReceivers, encodeLinearDepth, kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/shadow_atlas_layout.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/render/viewport_camera.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_casters.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_debug_pass.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_frame.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_lights.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_marks.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_groups.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_prediction.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_uploads.dart';

/// Whether neighboring pages are drawn together. Off draws each on its own,
/// with the same result.
@visibleForTesting
bool virtualShadowGroupingEnabled = true;

/// One frame's drawing into a virtual shadow map, for the shadow pass.
class VirtualShadowUpdate {
  VirtualShadowUpdate._({
    required this.atlas,
    required this.depth,
    required this.isNew,
    required this.frame,
    required this.slots,
    required this.pages,
    required this.tables,
    required this.staticAtlas,
    required this.staticDepth,
    required this.isStaticNew,
    required this.poolTile,
    required this.staticSlots,
    required this.layeredSlots,
    required this.isDynamic,
    required this.pageCasters,
    required this.groups,
    required double lodTexels,
  }) : _lodTexels = lodTexels;

  /// The atlas, kept from frame to frame.
  final gpu.Texture atlas;

  /// The depth attachment of [atlas].
  ///
  /// Backends cache a framebuffer per color texture (flutter/flutter#192538),
  /// so a kept texture has to keep the depth it was first drawn with too.
  final gpu.Texture depth;

  /// Whether [atlas] holds nothing yet, so it is cleared instead of kept.
  final bool isNew;

  /// The shaders' view of the map.
  final VirtualShadowFrame frame;

  /// The slots to draw, and how. The pages of [layeredSlots] take their moving
  /// casters, the others all.
  final List<VirtualShadowSlot> slots;
  final List<VirtualShadowPageDraw> pages;

  /// The page tables that changed, and where in [atlas] each goes.
  final List<(gpu.Texture, gpu.Viewport)> tables;

  /// The pool of still casters, laid out like the pages in [atlas], or null
  /// while nothing moved.
  final gpu.Texture? staticAtlas;

  /// The depth attachment of [staticAtlas], kept as [depth] is.
  final gpu.Texture? staticDepth;

  /// Whether [staticAtlas] holds nothing yet.
  final bool isStaticNew;

  /// The square both pools take of their textures.
  final gpu.Viewport poolTile;

  /// The indexes in [slots] whose still casters go into [staticAtlas] first.
  final Set<int> staticSlots;

  /// The indexes in [slots] that start from [staticAtlas] and add the dynamic
  /// casters.
  final Set<int> layeredSlots;

  /// Tells the casters that moved lately.
  final bool Function(RenderItem) isDynamic;

  /// The casters that draw themselves.
  final List<VirtualShadowPageCaster> pageCasters;

  /// The pages to draw together (see [VirtualShadowPageGroup]).
  final List<VirtualShadowPageGroup> groups;

  final double _lodTexels;

  /// Turns a caster's share of the height of a map drawn over [viewport] into
  /// the share of the view's height that so many pixels take, which picks its
  /// level of detail.
  double lodScaleOf(gpu.Viewport viewport) => viewport.height / _lodTexels;

  /// The [items] that no page caster draws itself, or null without any page
  /// caster. A page caster that failed leaves its items, so ask again after
  /// preparing them.
  List<RenderItem>? itemsLeft(Iterable<RenderItem> items) {
    if (pageCasters.isEmpty) return null;
    final casters = pageCasters.toList(growable: false);
    final left = <RenderItem>[];
    items:
    for (final item in items) {
      for (var i = 0; i < casters.length; i++) {
        if (casters[i].draws(item)) continue items;
      }
      left.add(item);
    }
    return left;
  }

  /// Whether [item] is one of [casters].
  bool isIn(VirtualShadowCasterSet casters, RenderItem item) =>
      switch (casters) {
        VirtualShadowCasterSet.all => true,
        VirtualShadowCasterSet.still => !isDynamic(item),
        VirtualShadowCasterSet.moving => isDynamic(item),
      };

  /// The draws that fill the static pool.
  List<VirtualShadowPageDraw> get staticPages => [
    for (final i in staticSlots)
      VirtualShadowPageDraw(
        page: pages[i].page,
        matrix: pages[i].matrix,
        viewport: pages[i].viewport,
        casterFaces: pages[i].casterFaces,
        casterChannelMask: pages[i].casterChannelMask,
        casters: VirtualShadowCasterSet.still,
      ),
  ];

  /// Has the pages drawn again, for when some of their casters were skipped.
  void retry() {
    for (final slot in slots) {
      slot
        ..isStale = true
        ..hasStatic = false;
    }
  }
}

typedef _Sun = ({DirectionalLight light, Vector3 direction});

typedef _CasterSettings = ({
  int revision,
  int channelMask,
  ShadowCasterFaces faces,
});

_CasterSettings _casterSettingsOf(DirectionalLight light) => (
  revision: light.shadowRevision,
  channelMask: light.shadowCasterChannelMask,
  faces: light.shadowCasterFaces,
);

/// Keeps one view's virtual shadow map between frames.
class VirtualShadowRenderer {
  VirtualShadowPageCache? _cache;
  final VirtualShadowCasters _casters = VirtualShadowCasters();
  gpu.Texture? _atlas;
  gpu.Texture? _depth;
  gpu.Texture? _staticAtlas;
  gpu.Texture? _staticDepth;
  // How much of VirtualShadowMap.movingLodBias applies, 0 to 1.
  double _movingShare = 0.0;
  double _poolLodBias = 0.0;
  int _columns = 0;
  int _rows = 0;
  // What each directional light asked of its casters last frame, by its map.
  Map<int, _CasterSettings> _sunCasters = {};
  Map<int, VirtualShadowLocalLight> _localLights = {};
  // Counts the clipmap's layouts, so requests made under an old one are
  // dropped.
  int _layoutRevision = 0;
  int _frame = 0;

  // The page tables and the slots' states.
  final VirtualShadowUploads _uploads = VirtualShadowUploads();

  // The most pages drawn in a frame of a moving view for more detail alone.
  static const int _movingRefinements = 4;
  Matrix4? _lastViewTransform;
  int _viewCount = 1;

  final List<gpu.Texture> _readbackTargets = [];
  int _readbackWidth = 0;
  int _readbackHeight = 0;
  GpuReadbackRing? _readbackRing;
  gpu.Texture? _translucentColor;
  gpu.Texture? _translucentDepth;
  gpu.DeviceBuffer? _pageMarks;
  int _markWords = 0;
  bool _hadCanvasCasters = false;

  /// The marks the compute shader set last frame, a bit for every page (see
  /// [virtualShadowMarkWords]), or null without compute.
  gpu.DeviceBuffer? get pageMarks => _pageMarks;
  bool _isDisposed = false;

  /// The page cache, for tests.
  VirtualShadowPageCache? get cache => _cache;

  /// The pool's columns and rows, and the atlas corner that holds the pages
  /// and, under them, their tables. [maxPages] stands in for
  /// [VirtualShadowMap.maxPages].
  static ({int columns, int rows, int width, int height}) poolOf(
    VirtualShadowMap settings,
    int maxTextureSize, {
    int? maxPages,
  }) {
    final pages = maxPages ?? settings.maxPages;
    const page = kVirtualShadowPageTexels;
    final largest = math.min(maxTextureSize, kShadowAtlasMaxDimension);
    final columns = math.min(pages <= 1024 ? 32 : 64, largest ~/ page);
    final tables =
        _sunTableRow(settings, columns) +
        (settings.maxDirectionalShadows - 1) * kVirtualShadowPagesPerSide;
    final rows = math.min((pages / columns).ceil(), (largest - tables) ~/ page);
    return (
      columns: columns,
      rows: rows,
      width: columns * page,
      height: rows * page + tables,
    );
  }

  // The first row, under the pages, of the tables of the directional lights after
  // the primary one. They come last.
  static int _sunTableRow(VirtualShadowMap settings, int columns) {
    final maps = VirtualShadowLocalLights.capacityFor(settings).full;
    final rows = (maps / VirtualShadowLocalMap.tablesPerRow(columns)).ceil();
    return (1 + rows) * kVirtualShadowPagesPerSide;
  }

  /// Plans this frame's pages in [layout], whose corner is as large as [poolOf]
  /// says for [maxPages]. [light] is null when the primary directional light
  /// casts no shadow. The others are in [localLights].
  ///
  /// With [isCapture] the view is drawn once and reports nothing back, so every
  /// page it may need is drawn now. When [viewCount] views take turns with
  /// the same pages, those lie around [center] instead of around [camera].
  VirtualShadowUpdate update({
    required VirtualShadowMap settings,
    required DirectionalLight? light,
    required Vector3 lightDirection,
    required VirtualShadowLocalLights localLights,
    required Camera camera,
    required ProjectionParams projection,
    required Size2D pixelSize,
    required RenderScene renderScene,
    required ShadowAtlasLayout layout,
    DepthOfField? depthOfField,
    Vector3? center,
    int? maxPages,
    int viewCount = 1,
    bool isCapture = false,
  }) {
    _frame++;
    _viewCount = viewCount;
    _uploads.recycle();
    final pool = poolOf(
      settings,
      gpu.gpuContext.maxTextureSize,
      maxPages: maxPages,
    );
    if (pool.columns != _columns || pool.rows != _rows) {
      _columns = pool.columns;
      _rows = pool.rows;
      _cache = null;
    }
    final suns = <int, _Sun>{
      if (light != null)
        kVirtualShadowClipmapIndex: (light: light, direction: lightDirection),
      for (final MapEntry(:key, :value) in localLights.suns.entries)
        key: (light: value.light, direction: value.worldDirection),
    };
    // One for all, so that they share levels and a depth range.
    final maxDistance = suns.isEmpty
        ? _cache?.clipmap.maxDistance ?? 150.0
        : suns.values
              .map((sun) => sun.light.shadowMaxDistance)
              .reduce(math.max);
    var cache = _cache;
    if (cache == null ||
        cache.clipmap.texelSize != settings.texelSize ||
        cache.clipmap.maxDistance != maxDistance) {
      cache = _cache = VirtualShadowPageCache(
        VirtualShadowClipmap(
          texelSize: settings.texelSize,
          maxDistance: maxDistance,
        ),
        capacity: math.min(maxPages ?? settings.maxPages, _columns * _rows),
      );
      _layoutRevision++;
    }
    var atlas = _atlas;
    final isNew =
        atlas == null ||
        atlas.width != layout.width ||
        atlas.height != layout.height;
    if (isNew) {
      if (atlas != null) {
        gpu.gpuHost.releaseTexture(atlas);
        gpu.gpuHost.releaseTexture(_depth!);
      }
      atlas = _atlas = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        layout.width,
        layout.height,
        format: gpu.PixelFormat.r32Float,
      );
      _depth = _createDepth(layout.width, layout.height);
      cache.clear();
    }
    final clipmap = cache.clipmap;
    cache.usesClipmap = light != null;
    var hasNewMaps = isNew;
    void setOnDemand(int map, bool isOnDemand) {
      if (isOnDemand) {
        cache!.frozenMaps.add(map);
      } else if (cache!.frozenMaps.remove(map)) {
        cache.invalidate(null, map: map);
      }
    }

    cache.sunMaps.removeWhere((map, _) => !suns.containsKey(map));
    var channels = 0;
    var hasTurned = false;
    final sunCasters = <int, _CasterSettings>{};
    for (final MapEntry(key: map, value: sun) in suns.entries) {
      final clipmap = map == kVirtualShadowClipmapIndex
          ? cache.clipmap
          : cache.sunMaps[map] ??= VirtualShadowClipmap(
              texelSize: settings.texelSize,
              maxDistance: maxDistance,
              index: map,
            );
      setOnDemand(
        map,
        sun.light.shadowRefreshMode == ShadowRefreshMode.onDemand,
      );
      final isPlaced = clipmap.isPlaced;
      final moved = clipmap.place(center ?? camera.position, sun.direction);
      if (moved != null) {
        hasTurned |= isPlaced;
        cache.relocate(moved, map: map);
        hasNewMaps = true;
        _layoutRevision++;
      }
      final casters = sunCasters[map] = _casterSettingsOf(sun.light);
      if (casters != _sunCasters[map]) cache.invalidate(null, map: map);
      channels |= casters.channelMask;
    }
    _sunCasters = sunCasters;
    _movingShare = hasTurned ? 1.0 : math.max(_movingShare - 0.125, 0.0);
    final lights = localLights.lights;
    for (final map in cache.localMaps.keys.toList()) {
      if (!lights.containsKey(map)) cache.removeLocalMap(map);
    }
    lights.forEach((index, local) {
      cache!.setLocalMap(local.map);
      setOnDemand(index, local.isOnDemand);
      channels |= local.casterChannelMask;
      final before = _localLights[index];
      hasNewMaps |= before == null;
      if (before != null && local.differsFrom(before)) {
        cache.invalidate(null, map: index);
      }
    });
    _localLights = Map.of(lights);
    _casters.update(
      renderScene.items,
      channels,
      cache,
      separatesStatic: settings.separatesStaticCasters,
      eye: camera.position,
      vertexAnimationDistance: settings.vertexAnimationDistance,
      vertexAnimationFalloff: settings.vertexAnimationFalloff,
    );
    // Canvas layers do not say what changed in them, so while one casts a
    // shadow every page draws them again over the still meshes.
    final hasCanvasCasters = renderScene.canvas.hasShadowCasters;
    if (hasCanvasCasters || _hadCanvasCasters) {
      cache.invalidate(null, keepStatic: true);
    }
    _hadCanvasCasters = hasCanvasCasters;
    final pageCasters = renderScene.virtualShadowPageCasters;
    for (final caster in pageCasters) {
      caster.invalidate(cache);
    }
    // A quarter of the pages go with each step of 1, so it closes in on the
    // pool's size from either side.
    final load = cache.requestCount / cache.capacity;
    _poolLodBias = isCapture
        ? 0.0
        : (_poolLodBias + (load > 0.95 ? 0.05 : (load < 0.7 ? -0.02 : 0.0)))
              .clamp(0.0, math.max(settings.maxPoolLodBias, 0.0));
    final bias = math
        .pow(
          2.0,
          settings.lodBias +
              _poolLodBias +
              settings.movingLodBias * _movingShare,
        )
        .toDouble();
    final pixelWidth = 2.0 * projection.scaleY / pixelSize.height * bias;
    final budget = isCapture
        ? cache.capacity
        : pageCasters.fold(
            settings.pageBudget,
            (budget, caster) => math.min(budget, caster.maxPages),
          );
    final viewTransform = camera.getViewTransform(pixelSize);
    final hasMoved = viewTransform != _lastViewTransform;
    _lastViewTransform = viewTransform;
    if (isCapture || (settings.predictsPages && (hasMoved || hasNewMaps))) {
      // The coarser pages over these take a third as many again at most, and
      // the pages with changed casters may take half of the budget.
      final pages = predictVirtualShadowPages(
        cache: cache,
        camera: camera,
        projection: projection,
        pixelWidth: pixelWidth,
        lodBias: isCapture ? 0.0 : math.max(settings.predictionLodBias, 0.0),
        maxPages: isCapture ? budget * 2 ~/ 3 : budget ~/ 3,
        includesSmallMaps: isCapture,
      );
      pages.forEach(cache.request);
    }
    final slots = cache.update(
      budget: budget,
      refinements: hasMoved && !isCapture ? _movingRefinements : null,
      // Without compute each block of pixels reports for one light at a time.
      lifetime: isCapture
          ? 1
          : (settings.requestLifetime + lights.length + cache.sunMaps.length) *
                viewCount,
    );
    final sunTableRow =
        _rows * kVirtualShadowPageTexels + _sunTableRow(settings, _columns);
    final tables = [
      for (final map in suns.keys)
        if (cache.takeTable(map) case final table?)
          (
            _uploadTable(table, clipmap.levelCount),
            gpu.Viewport(
              y: map == kVirtualShadowClipmapIndex
                  ? _rows * kVirtualShadowPageTexels
                  : sunTableRow +
                        (map - kVirtualShadowFirstSunMap) *
                            kVirtualShadowPagesPerSide,
              width: clipmap.levelCount * kVirtualShadowPagesPerSide,
              height: kVirtualShadowPagesPerSide,
            ),
          ),
      ..._uploadLocalTables(cache.takeLocalTables()),
    ];

    final staticSlots = <int>{};
    final layeredSlots = <int>{};
    bool hasMovingIn(VirtualShadowPage page, VirtualShadowSpace space) =>
        hasCanvasCasters ||
        _casters.hasDynamicIn(page, space) ||
        pageCasters.any((caster) => caster.hasMovingIn(page, space));
    for (var i = 0; i < slots.length; i++) {
      final slot = slots[i];
      if (slot.hasStatic) {
        slot.state = VirtualShadowPageState.staticCached;
        layeredSlots.add(i);
      } else if (settings.separatesStaticCasters &&
          hasMovingIn(slot.page, cache.spaceOf(slot.page.map)!)) {
        slot.hasStatic = true;
        staticSlots.add(i);
        layeredSlots.add(i);
      }
    }
    var staticAtlas = _staticAtlas;
    final poolWidth = _columns * kVirtualShadowPageTexels;
    final poolHeight = _rows * kVirtualShadowPageTexels;
    if (staticAtlas != null &&
        (!settings.separatesStaticCasters ||
            staticAtlas.width != poolWidth ||
            staticAtlas.height != poolHeight)) {
      gpu.gpuHost.releaseTexture(staticAtlas);
      gpu.gpuHost.releaseTexture(_staticDepth!);
      staticAtlas = _staticAtlas = _staticDepth = null;
    }
    final isStaticNew = staticAtlas == null && staticSlots.isNotEmpty;
    if (isStaticNew) {
      staticAtlas = _staticAtlas = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        poolWidth,
        poolHeight,
        format: gpu.PixelFormat.r32Float,
      );
      _staticDepth = _createDepth(poolWidth, poolHeight);
    }
    final statistics = settings.statistics
      ..poolPages = cache.capacity
      ..requestedPages = cache.requestCount
      ..allocatedPages = cache.slots.length
      ..poolLodBias = _poolLodBias
      ..drawnPages = 0
      ..staticCachedPages = 0
      ..invalidatedPages = cache.invalidatedCount
      ..dynamicCasters = _casters.dynamicCount
      ..finestLevel = cache.finestLevel;
    for (final slot in slots) {
      if (slot.state == VirtualShadowPageState.staticCached) {
        statistics.staticCachedPages++;
      } else {
        statistics.drawnPages++;
      }
    }
    statistics.cachedPages = cache.slots.length - slots.length;
    debugCountTraffic('shadow pages invalidated', cache.invalidatedCount);
    debugCountTraffic('shadow pages drawn', statistics.drawnPages);
    debugCountTraffic(
      'shadow pages drawn over their still casters',
      statistics.staticCachedPages,
    );
    debugCountTraffic('shadow pages wanted', cache.requestCount);
    cache.invalidatedCount = 0;

    const page = kVirtualShadowPageTexels;
    // A traced shadow is sharp where casters touch the surface.
    final sharp =
        light == null ||
        light.effectiveShadowFilter == DirectionalShadowFilter.pcss;
    // The lens blurs a point by the aperture's width times its distance from
    // the focus over the focus's own.
    final hasBlur =
        depthOfField != null &&
        depthOfField.enabled &&
        !projection.orthographic;
    final focus = math.max(depthOfField?.focusDistance ?? 1.0, 1e-3);
    final blur = hasBlur
        ? 0.5 *
              settings.depthOfFieldBias *
              depthOfField.blurScale *
              depthOfField.resolveFocalLength(
                2.0 * math.atan(projection.scaleY),
              ) /
              depthOfField.fStop /
              focus
        : 0.0;
    final pages = [
      for (var i = 0; i < slots.length; i++)
        VirtualShadowPageDraw(
          page: slots[i].page,
          matrix: cache.spaceOf(slots[i].page.map)!.pageMatrix(slots[i].page),
          viewport: gpu.Viewport(
            x: slots[i].index % _columns * page,
            y: slots[i].index ~/ _columns * page,
            width: page,
            height: page,
          ),
          casterFaces:
              lights[slots[i].page.map]?.casterFaces ??
              sunCasters[slots[i].page.map]!.faces,
          casterChannelMask:
              lights[slots[i].page.map]?.casterChannelMask ??
              sunCasters[slots[i].page.map]!.channelMask,
          casters: layeredSlots.contains(i)
              ? VirtualShadowCasterSet.moving
              : VirtualShadowCasterSet.all,
        ),
    ];
    final groups = virtualShadowGroupingEnabled
        ? VirtualShadowPageGroup.of(pages)
        : const <VirtualShadowPageGroup>[];
    statistics.groupedPages = groups.fold(
      0,
      (sum, group) => sum + group.pages.length,
    );
    return VirtualShadowUpdate._(
      atlas: atlas,
      depth: _depth!,
      isNew: isNew,
      slots: slots,
      pages: pages,
      groups: groups,
      lodTexels:
          pixelSize.height * math.pow(2.0, settings.casterLodBias).toDouble(),
      tables: tables,
      staticAtlas: staticAtlas,
      staticDepth: _staticDepth,
      isStaticNew: isStaticNew,
      poolTile: gpu.Viewport(width: poolWidth, height: poolHeight),
      staticSlots: staticSlots,
      layeredSlots: layeredSlots,
      isDynamic: _casters.isDynamic,
      pageCasters: pageCasters,
      frame: VirtualShadowFrame(
        hasDirectional: light != null,
        faintestLight: settings.faintestLight,
        suns: Map.of(cache.sunMaps),
        sunTableRow: sunTableRow,
        eyePosition: center ?? camera.position,
        worldToLight: clipmap.worldToLight,
        grid: Vector4(
          clipmap.levelCount.toDouble(),
          clipmap.pageSize(0),
          _columns.toDouble(),
          (_rows * page).toDouble(),
        ),
        atlas: Vector4(
          1.0 / layout.width,
          1.0 / layout.height,
          1.0 / clipmap.depthRange,
          settings.rayCount.toDouble(),
        ),
        pixel: Vector4(
          projection.orthographic ? pixelWidth : 0.0,
          projection.orthographic ? 0.0 : pixelWidth,
          // The filter spreads its taps over eight texels each way.
          sharp ? 0.0 : light.shadowSoftness / 8.0,
          focus,
        ),
        eye: Vector4(
          clipmap.eyeX,
          clipmap.eyeY,
          settings.samplesPerRay.toDouble(),
          blur,
        ),
      ),
    );
  }

  static gpu.Texture _createDepth(
    int width,
    int height, {
    gpu.PixelFormat? format,
  }) => gpu.gpuContext.createTexture(
    gpu.StorageMode.deviceTransient,
    width,
    height,
    format: format ?? gpu.gpuContext.defaultDepthStencilFormat,
    enableShaderReadUsage: false,
  );

  List<(gpu.Texture, gpu.Viewport)> _uploadLocalTables(
    Map<int, Float32List> tables,
  ) {
    if (tables.isEmpty) return const [];
    final uploads = <(gpu.Texture, gpu.Viewport)>[];
    tables.forEach((map, table) {
      final (width, height) = VirtualShadowLocalMap.tableSize(map);
      final (x, y) = VirtualShadowLocalMap.tableCorner(map, _columns);
      uploads.add((
        _uploads.upload(table, width, height, gpu.PixelFormat.r32Float),
        gpu.Viewport(
          x: x,
          y: _rows * kVirtualShadowPageTexels + y,
          width: width,
          height: height,
        ),
      ));
    });
    return uploads;
  }

  // A texel per pool slot with its page's state, for the debug view.
  gpu.Texture _uploadPageStates() {
    final bytes = Uint8List(_columns * _rows * 4);
    for (final slot in _cache!.slots.values) {
      bytes[slot.index * 4] = slot.state.index;
    }
    return _uploads.upload(
      bytes,
      _columns,
      _rows,
      gpu.PixelFormat.r8g8b8a8UNormInt,
    );
  }

  /// The pass that draws [VirtualShadowMap.debugView] over the finished picture
  /// into [output].
  RenderGraphPass debugPass({
    required VirtualShadowMap settings,
    required DirectionalLight light,
    required Vector3 lightDirection,
    required VirtualShadowFrame frame,
    required Camera camera,
    required ProjectionParams projection,
    required Size2D pixelSize,
    required VirtualShadowLocalLights localLights,
    required gpu.Texture output,
  }) {
    final sun = localLights.suns.entries
        .where((entry) => entry.value == settings.debugLight)
        .firstOrNull;
    return VirtualShadowDebugPass(
      settings: settings,
      light: sun?.value.light ?? light,
      lightDirection: sun?.value.worldDirection ?? lightDirection,
      frame: sun == null ? frame : frame.withPrimary(sun.key),
      camera: camera,
      projection: projection,
      pixelSize: pixelSize,
      localLights: localLights,
      uploadPageStates: _uploadPageStates,
      output: output,
    );
  }

  gpu.Texture _uploadTable(Float32List table, int levels) => _uploads.upload(
    table,
    levels * kVirtualShadowPagesPerSide,
    kVirtualShadowPagesPerSide,
    gpu.PixelFormat.r32Float,
  );

  /// The pass that finds which pages the view needs, from its depth prepass.
  RenderGraphPass requestPass({
    required VirtualShadowMap settings,
    required VirtualShadowFrame frame,
    required Camera camera,
    required ProjectionParams projection,
    required Size2D pixelSize,
    required double filterReach,
    required VirtualShadowLocalLights localLights,
    required RenderScene renderScene,
    required Vector3 cameraForward,
    required int layerMask,
    required Frustum frustum,
    List<Plane> cullingPlanes = const [],
    bool primaryView = false,
  }) => _VirtualShadowRequestPass(
    this,
    renderScene: renderScene,
    cameraForward: cameraForward,
    layerMask: layerMask,
    frustum: frustum,
    cullingPlanes: cullingPlanes,
    primaryView: primaryView,
    settings: settings,
    frame: frame,
    camera: camera,
    projection: projection,
    pixelSize: pixelSize,
    filterReach: filterReach,
    localLights: localLights,
  );

  gpu.Texture? _acquireReadbackTarget(int width, int height) {
    if (width != _readbackWidth || height != _readbackHeight) {
      _readbackTargets.forEach(gpu.gpuHost.releaseTexture);
      _readbackTargets.clear();
      _readbackWidth = width;
      _readbackHeight = height;
      _readbackRing?.dispose();
      _readbackRing = null;
    }
    var ring = _readbackRing;
    if (ring == null || ring.maxInFlight != 3 * _viewCount) {
      ring?.dispose();
      ring = _readbackRing = GpuReadbackRing(
        byteLength: width * height * 4,
        maxInFlight: 3 * _viewCount,
      );
    }
    if (ring.inFlightCount >= ring.maxInFlight) return null;
    if (_readbackTargets.isNotEmpty) return _readbackTargets.removeLast();
    return gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      width,
      height,
      format: gpu.PixelFormat.r8g8b8a8UNormInt,
    );
  }

  // Hands the bytes that [read] gives to [apply], with the windows as the
  // shader saw them, unless the pages were laid out again meanwhile. Frees
  // [target].
  void _readBack(
    gpu.Texture? target,
    Future<Uint8List> Function() read,
    void Function(Uint8List bytes, VirtualShadowWindows windowOrigin) apply,
  ) {
    final cache = _cache!;
    final revision = _layoutRevision;
    final windows = {
      for (final clipmap in cache.usedClipmaps)
        clipmap.index: [
          for (var level = 0; level < clipmap.levelCount; level++)
            clipmap.windowOrigin(level),
        ],
    };
    _readbackRing!.requestCustom(() async {
      try {
        final bytes = await read();
        if (!_isDisposed &&
            revision == _layoutRevision &&
            identical(cache, _cache)) {
          apply(bytes, (map, level) => windows[map]?[level]);
        }
        return bytes;
      } finally {
        if (target == null) {
          // The bytes came from a buffer.
        } else if (_isDisposed ||
            target.width != _readbackWidth ||
            target.height != _readbackHeight) {
          gpu.gpuHost.releaseTexture(target);
        } else {
          _readbackTargets.add(target);
        }
      }
    }, frameIndex: _frame);
  }

  // The targets for the depth of translucent surfaces, kept as a pair.
  (gpu.Texture color, gpu.Texture depth) _translucentTargets(
    int width,
    int height,
    gpu.PixelFormat depthFormat,
  ) {
    final color = _translucentColor;
    final depth = _translucentDepth;
    if (color != null &&
        depth != null &&
        color.width == width &&
        color.height == height &&
        depth.format == depthFormat) {
      return (color, depth);
    }
    _releaseTranslucentTargets();
    return (
      _translucentColor = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        width,
        height,
        format: gpu.PixelFormat.r32Float,
      ),
      _translucentDepth = _createDepth(width, height, format: depthFormat),
    );
  }

  void _releaseTranslucentTargets() {
    for (final texture in [_translucentColor, _translucentDepth]) {
      if (texture != null) gpu.gpuHost.releaseTexture(texture);
    }
    _translucentColor = null;
    _translucentDepth = null;
  }

  gpu.DeviceBuffer _marksFor(int words) {
    final marks = _pageMarks;
    if (marks != null && _markWords == words) return marks;
    _markWords = words;
    return _pageMarks = gpu.createStorageDeviceBuffer(
      gpu.StorageMode.devicePrivate,
      words * 4,
    );
  }

  /// Releases the textures.
  void dispose() {
    _isDisposed = true;
    _readbackRing?.dispose();
    _readbackTargets.forEach(gpu.gpuHost.releaseTexture);
    _readbackTargets.clear();
    _uploads.dispose();
    _releaseTranslucentTargets();
    for (final texture in [_atlas, _depth, _staticAtlas, _staticDepth]) {
      if (texture != null) gpu.gpuHost.releaseTexture(texture);
    }
    _atlas = null;
    _depth = null;
    _staticAtlas = null;
    _staticDepth = null;
    _cache = null;
    _pageMarks = null;
    _casters.clear();
  }
}

// TODO(flutter-gpu-fragment-storage): with writable storage buffers in
// fragment shaders the color pass could ask for its pages itself, all layers of
// translucent surfaces included, without the depth prepass this reads.
class _VirtualShadowRequestPass extends RenderGraphPass {
  _VirtualShadowRequestPass(
    this._renderer, {
    required this.settings,
    required this.frame,
    required this.camera,
    required this.projection,
    required this.pixelSize,
    required this.filterReach,
    required this.localLights,
    required this.renderScene,
    required this.cameraForward,
    required this.layerMask,
    required this.frustum,
    required this.cullingPlanes,
    required this.primaryView,
  });

  final VirtualShadowRenderer _renderer;
  final VirtualShadowMap settings;
  final VirtualShadowFrame frame;
  final Camera camera;
  final ProjectionParams projection;
  final Size2D pixelSize;
  final double filterReach;
  final VirtualShadowLocalLights localLights;
  final RenderScene renderScene;
  final Vector3 cameraForward;
  final int layerMask;
  final Frustum frustum;
  final List<Plane> cullingPlanes;
  final bool primaryView;

  static final gpu.Shader _vertexShader =
      baseShaderLibrary['FullscreenVertex']!;
  static final gpu.Shader _fragmentShader =
      baseShaderLibrary['VirtualShadowRequestsFragment']!;

  static final gpu.DeviceBuffer _quad = gpu.gpuContext
      .createDeviceBufferWithCopy(
        ByteData.sublistView(
          Float32List.fromList(<double>[
            -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
            -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
          ]),
        ),
      );

  @override
  String get name => 'VirtualShadowRequests';

  @override
  void execute(RenderGraphContext context) {
    final depth = context.blackboard.get<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    if (depth == null) return;
    final width = math.max((pixelSize.width / settings.pixelSpacing).ceil(), 1);
    final height = math.max(
      (pixelSize.height / settings.pixelSpacing).ceil(),
      1,
    );
    final translucent = _drawTranslucentDepth(context, width, height);
    final marker = VirtualShadowMarker.ready;
    if (marker != null) {
      try {
        _markPages(context, marker, depth, translucent, width, height);
        return;
      } catch (error, stack) {
        VirtualShadowMarker.fail(error, stack);
      }
    }
    _reportPages(context, depth, translucent, width, height);
  }

  // Draws the nearest translucent surface of each block, or returns null
  // without any in view.
  gpu.Texture? _drawTranslucentDepth(
    RenderGraphContext context,
    int width,
    int height,
  ) {
    final items = cullTranslucentReceivers(
      renderScene: renderScene,
      frustum: frustum,
      layerMask: layerMask,
      cullingPlanes: cullingPlanes,
    );
    if (items.isEmpty) return null;
    final raster = depthRasterOf(camera);
    final (color, depth) = _renderer._translucentTargets(
      width,
      height,
      raster.depthStencilFormat,
    );
    final commandBuffer = context.beginCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(
          texture: color,
          clearValue: Vector4(projection.far, 0.0, 0.0, 1.0),
        ),
        depthStencilAttachment: gpu.DepthStencilAttachment(
          texture: depth,
          depthClearValue: raster.clearDepth,
        ),
      ),
    );
    // Moves the spot that the shader samples to the middle of its block.
    final (jitterX, jitterY) = _jitter(width, height);
    encodeLinearDepth(
      pass,
      transientsBuffer: context.transientsBuffer,
      items: items,
      cameraTransform:
          Matrix4.translationValues(-2.0 * jitterX, 2.0 * jitterY, 0.0) *
                  rasterViewTransformOf(camera, pixelSize)
              as Matrix4,
      frustum: frustum,
      raster: raster,
      cameraPosition: camera.position,
      cameraForward: cameraForward,
      layerMask: layerMask,
      cullingPlanes: cullingPlanes,
      primaryView: primaryView,
    );
    context.finishCommandBuffer(commandBuffer);
    return color;
  }

  // How far the filter of the light with [map] reaches around a point.
  double _reachOf(int map) {
    if (map == kVirtualShadowClipmapIndex) return filterReach;
    final light = localLights.suns[map]?.light;
    return light == null
        ? localLights.radiusOf(map)
        : light.shadowSoftness + light.shadowNormalBias.abs();
  }

  // The spot every block samples this frame, in UV from the block's middle.
  (double, double) _jitter(int width, int height) {
    final sample = _renderer._frame % 64 + 1;
    return (
      (_halton(sample, 2) - 0.5) / width,
      (_halton(sample, 3) - 0.5) / height,
    );
  }

  Float32List _packInfo(int width, int height, {required bool translucent}) {
    final viewToWorld = virtualShadowViewToWorld(camera);
    final (jitterX, jitterY) = _jitter(width, height);
    final info = Float32List(112)
      ..setAll(0, (frame.worldToLight * viewToWorld as Matrix4).storage)
      ..setAll(16, viewToWorld.storage)
      ..[32] = projection.scaleX
      ..[33] = projection.scaleY
      ..[34] = jitterX
      ..[35] = jitterY
      ..[36] = projection.offsetX
      ..[37] = projection.offsetY
      ..[38] = projection.orthographic ? 1.0 : 0.0
      ..[39] = projection.far * 0.999
      ..setAll(40, frame.grid.storage)
      ..setAll(44, frame.pixel.storage)
      ..setAll(48, frame.eye.storage)
      ..[52] = localLights.lightCount.toDouble()
      ..[53] = frame.hasDirectional ? 1.0 : 0.0
      ..[54] = filterReach
      ..[55] = _renderer._cache?.clipmap.maxDistance ?? projection.far
      ..[56] = width.toDouble()
      ..[57] = height.toDouble()
      ..[58] = _renderer._frame % 64
      ..[59] = translucent ? 1.0 : 0.0;
    frame.suns.forEach((map, clipmap) {
      final offset = 60 + (map - kVirtualShadowFirstSunMap) * 16;
      info
        ..setAll(
          offset,
          (clipmap.worldToLight * viewToWorld as Matrix4).storage,
        )
        ..[offset + 2] = clipmap.eyeX
        ..[offset + 6] = clipmap.eyeY
        ..[offset + 10] = _reachOf(map)
        ..[offset + 14] = 1.0;
    });
    final maps = VirtualShadowLocalLights.capacityFor(settings);
    info
      ..[108] = maps.full.toDouble()
      ..[109] = maps.small.toDouble();
    return info;
  }

  // Marks the pages of every light in a buffer, with a compute shader.
  void _markPages(
    RenderGraphContext context,
    VirtualShadowMarker marker,
    gpu.Texture depth,
    gpu.Texture? translucent,
    int width,
    int height,
  ) {
    final maps = VirtualShadowLocalLights.capacityFor(settings);
    final words = virtualShadowMarkWords(
      _renderer._cache!.clipmap.levelCount,
      maps.full,
      maps.small,
      settings.maxDirectionalShadows - 1,
    );
    final readsBuffer = gpu.supportsBufferReadback;
    // Only a texture's size changes what the ring hands out.
    final target = _renderer._acquireReadbackTarget(
      VirtualShadowMarker.textureWidth,
      VirtualShadowMarker.textureHeight(words),
    );
    if (target == null) return;
    final marks = _renderer._marksFor(words);
    context.flushCommandBuffer();
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    marker.mark(
      commandBuffer,
      context,
      marks: marks,
      words: words,
      linearDepth: depth,
      translucentDepth: translucent ?? depth,
      localLights: localLights.rowsTexture,
      info: _packInfo(width, height, translucent: translucent != null),
      blocksX: width,
      blocksY: height,
    );
    if (!readsBuffer) marker.copyToTexture(commandBuffer, marks, words, target);
    rendererSubmissions.submit(commandBuffer);
    _renderer._readBack(
      target,
      readsBuffer
          ? () => gpu.readBufferAsync(marks, lengthInBytes: words * 4)
          : () => gpu.readTextureAsync(target),
      (bytes, windowOrigin) => readVirtualShadowMarks(
        Uint8List.sublistView(bytes, 0, words * 4),
        _renderer._cache!,
        windowOrigin,
        maps.full,
        maps.small,
      ),
    );
  }

  // Reports one page for each block of pixels, with a fragment shader.
  void _reportPages(
    RenderGraphContext context,
    gpu.Texture depth,
    gpu.Texture? translucent,
    int width,
    int height,
  ) {
    final target = _renderer._acquireReadbackTarget(width, height);
    if (target == null) return;
    final info = _packInfo(width, height, translucent: translucent != null);

    // The pass runs in the frame's own order, after the depth prepass it
    // reads. Its buffer goes out before the read below.
    context.flushCommandBuffer();
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(texture: target, clearValue: Vector4.zero()),
      ),
    );
    pass.bindPipeline(resolvePipeline(_vertexShader, _fragmentShader));
    pass.setColorBlendEnable(false);
    pass.setCullMode(gpu.CullMode.none);
    pass.setPrimitiveType(gpu.PrimitiveType.triangle);
    bindVertexBufferCompat(
      pass,
      gpu.BufferView(_quad, offsetInBytes: 0, lengthInBytes: 48),
      6,
    );
    pass.bindUniform(
      _fragmentShader.cachedUniformSlot('VirtualShadowRequestInfo'),
      context.transientsBuffer.emplace(ByteData.sublistView(info)),
    );
    pass.bindTexture(_fragmentShader.cachedUniformSlot('linear_depth'), depth);
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot('translucent_depth'),
      translucent ?? depth,
    );
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot('local_lights'),
      localLights.rowsTexture,
    );
    drawCompat(pass, 6);
    rendererSubmissions.submit(commandBuffer);
    _renderer._readBack(
      target,
      () => gpu.readTextureAsync(target),
      (pixels, windowOrigin) => readVirtualShadowRequests(
        pixels,
        _renderer._cache!,
        windowOrigin,
        _reachOf,
      ),
    );
  }

  static double _halton(int index, int base) {
    var result = 0.0;
    var fraction = 1.0;
    for (var i = index; i > 0; i ~/= base) {
      fraction /= base;
      result += fraction * (i % base);
    }
    return result;
  }
}
