import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/shadow_encoder.dart'
    show materialCastsDepthShadow;
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_gpu.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_shadow_gpu.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/cluster_geometry.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry_settings.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_casters.dart'
    show debugKindOf;
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_copy.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// Draws virtual geometry into virtual shadow maps from its clusters, each page
/// at the detail its texels can show.
class VirtualGeometryShadows implements VirtualShadowPageCaster {
  VirtualGeometryShadows(
    gpu.ShaderLibrary library,
    VirtualGeometryBuffers buffers, {
    required this.onError,
    required this.onNews,
  }) : _passes = VirtualGeometryShadowGpu(library, buffers);

  /// Called when the kernels threw. The simplified meshes cast from then on.
  final void Function(Object error, StackTrace stack) onError;

  /// Called when another frame would show more.
  final void Function() onNews;

  final VirtualGeometryShadowGpu _passes;
  Map<RenderItem, _Caster> _items = Map.identity();
  // The flags of every row of the instance table.
  Uint32List _flags = Uint32List(0);
  bool _hasNewFlags = false;
  (double, double)? _detail;

  // What the pages drawn last counted.
  int _triangles = 0, _dropped = 0;

  // The pages that something was left out of.
  final Set<VirtualShadowPage> _incomplete = {};
  int _maxPages = _allPages;
  static const int _allPages = 1 << 12;
  // Fewer would have shadows trail too far behind a view that moves.
  static const int _leastPages = 8;
  int _maxTriangles = 1 << 26;

  /// Takes over the shadows of [items], which have [count] rows from [first] on
  /// in an instance table of [rows].
  void place(
    Iterable<({RenderItem item, int first, int count})> items, {
    required int rows,
  }) {
    final placing = ++_placing;
    var total = 0;
    for (final (:item, :first, :count) in items) {
      total++;
      final heightMap = (item.geometry as ClusterGeometry).heightMap;
      final last = _items[item];
      if (last?.heightMap != heightMap) _reshaped.add(item);
      final caster = last != null && last.first == first && last.count == count
          ? last
          : _items[item] = _Caster(first, count);
      caster
        ..heightMap = heightMap
        ..placing = placing;
    }
    if (_items.length != total) {
      _items.removeWhere((_, caster) => caster.placing != placing);
    }
    if (rows > _flags.length) {
      _flags = Uint32List(rows + rows ~/ 4)..setAll(0, _flags);
      _hasNewFlags = true;
    }
  }

  // How often the items were placed, and those that got another height map.
  int _placing = 0;
  final Set<RenderItem> _reshaped = Set.identity();

  // The streamed meshes whose shadows were drawn too coarse.
  final Set<VirtualGeometryStream> _refined = Set.identity();

  // The least frames between two draws of the shadows for more detail. A mesh
  // gets it a page at a time, and every place it stands in is drawn again.
  static const int _refineEvery = 30;
  int _sinceRefined = _refineEvery;

  /// Draws the shadows of [streams] again, which have more detail now.
  /// They wait for a while when there [isMore] to come.
  void refine(Set<VirtualGeometryStream> streams, {required bool isMore}) {
    _refined.addAll(streams);
    _isMoreToCome = isMore;
  }

  bool _isMoreToCome = false;

  /// Takes over [settings] for the frame.
  void configure(VirtualGeometrySettings settings) {
    _passes
      ..texelError = settings.shadowTexelError
      ..maxDrawables = settings.maxShadowInstances
      ..maxClusters = settings.maxShadowClusters
      ..displacementTexels = settings.displacementPixels
      ..maxPieces = settings.maxDisplacedPieces;
    _maxTriangles = settings.maxShadowTriangles;
  }

  /// Reads the last pages' work into [into].
  void readStatistics(VirtualGeometryStatistics into) {
    into
      ..shadowTriangles = _triangles
      ..shadowDropped = _dropped;
  }

  /// As many pages as the lists had room for lately.
  @override
  int get maxPages => _maxPages;

  // A page is drawn once and then kept, so what did not fit would be missing for
  // as long as it is in view. Pages it happened to are drawn again, fewer at a
  // time.
  Future<void> _check(
    VirtualGeometryShadowWork work,
    List<VirtualShadowPage> pages,
  ) async {
    final VirtualGeometryCounters counters;
    try {
      counters = await work.read();
    } catch (_) {
      // Without counters there is nothing to go by.
      return;
    }
    _triangles = counters.triangles;
    _dropped = work.droppedOf(counters);
    final load = work.loadOf(counters);
    if (_dropped == 0) {
      // A page of trees takes a hundred times the work of one of lawn, so the
      // next frame takes as many as this work would have allowed.
      final work = counters.triangles / _maxTriangles;
      if (work > 1.0) {
        _maxPages = math.min(
          _maxPages,
          math.max(_leastPages, (pages.length / work).floor()),
        );
      } else if (_maxPages < _allPages &&
          load < 0.5 &&
          work < 0.5 &&
          pages.length * 2 > _maxPages) {
        _maxPages = math.min(_maxPages * 2, _allPages);
      }
      return;
    }
    // What does not fit on its own never will.
    if (pages.length == 1) return;
    _maxPages = math.max(
      1,
      math.min(pages.length ~/ 2, (pages.length * 0.8 / load).floor()),
    );
    _incomplete.addAll(pages);
    onNews();
  }

  @override
  bool draws(RenderItem item) => _items.containsKey(item);

  // The items are tracked with the other meshes, so only what the clusters
  // themselves change is left to report.
  @override
  void invalidate(VirtualShadowPageCache cache) {
    cache.redraw(_incomplete);
    _incomplete.clear();
    _sinceRefined++;
    if (cache.hasCoarsePages) onNews();
    if (_refined.isNotEmpty && _isMoreToCome && _sinceRefined < _refineEvery) {
      onNews();
    } else if (_refined.isNotEmpty) {
      _sinceRefined = 0;
      for (final item in _items.keys) {
        final stream = (item.geometry as ClusterGeometry).stream;
        if (!_refined.contains(stream) && !_refined.contains(stream?.part)) {
          continue;
        }
        debugCountTraffic('shadow streamed of ${debugKindOf(item)}', 1);
        if (item.worldBounds case final bounds?) {
          cache.invalidate(bounds, isRefinement: true);
        }
      }
      _refined.clear();
    }
    for (final item in _reshaped) {
      if (item.worldBounds case final bounds?) cache.invalidate(bounds);
    }
    _reshaped.clear();
    final detail = (_passes.texelError, _passes.displacementTexels);
    if (_detail == detail) return;
    _detail = detail;
    cache.invalidate(null);
  }

  @override
  bool hasMovingIn(VirtualShadowPage page, VirtualShadowSpace space) => false;

  @override
  void prepare(
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
    bool Function(RenderItem) isMoving,
  ) {
    if (_items.isEmpty) return;
    final commandBuffer = context.beginCommandBuffer();
    try {
      _updateFlags(isMoving);
      final work = _passes.encode(commandBuffer, uniformTransients, pages);
      final drawn = [for (final page in pages) page.page];
      // Once the frame has been recorded.
      scheduleMicrotask(() => _check(work, drawn));
    } catch (error, stack) {
      _items = Map.identity();
      onError(error, stack);
    } finally {
      context.finishCommandBuffer(commandBuffer);
    }
  }

  // The flags take a word per instance and there can be many, so they are only
  // written when those of an item changed.
  void _updateFlags(bool Function(RenderItem) isMoving) {
    // (Not by its entries, which are an object each.)
    _items.forEach((item, caster) {
      final geometry = item.geometry as ClusterGeometry;
      final word = VirtualGeometryShadowGpu.flagsOf(
        lightChannels: item.lightChannelMask,
        castsShadow:
            item.castsShadows &&
            item.visible &&
            materialCastsDepthShadow(item.material),
        isMoving: isMoving(item),
        isDoubleSided:
            item.shadowDoubleSided ||
            item.material.renderCullMode == gpu.CullMode.none,
        isMasked: geometry.mask != null,
      );
      if (caster.flags == word) return;
      caster.flags = word;
      _flags.fillRange(caster.first, caster.first + caster.count, word);
      _hasNewFlags = true;
    });
    if (!_hasNewFlags) return;
    _hasNewFlags = false;
    _passes.setInstanceFlags(_flags);
  }

  @override
  void draw(
    gpu.RenderPass pass,
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
  ) {
    final source = _passes.texture;
    if (_items.isEmpty || source == null) return;
    VirtualShadowPageCopy.encode(pass, source, [
      for (var i = 0; i < pages.length; i++)
        (pages[i].viewport, VirtualGeometryShadowGpu.cornerOf(i)),
    ]);
  }

  void dispose() => _passes.dispose();
}

/// Where the instances of an item are in the table.
class _Caster {
  _Caster(this.first, this.count);

  Object? heightMap;
  int placing = 0;

  final int first, count;

  /// The flags its rows have, or null before the first.
  int? flags;
}
