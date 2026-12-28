import 'dart:math' as math;
import 'dart:typed_data';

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
  }) : _passes = VirtualGeometryShadowGpu(library, buffers);

  /// Called when the kernels threw. The simplified meshes cast from then on.
  final void Function(Object error, StackTrace stack) onError;

  final VirtualGeometryShadowGpu _passes;
  Map<RenderItem, _Caster> _items = Map.identity();
  // The flags of every row of the instance table.
  Uint32List _flags = Uint32List(0);
  bool _hasNewFlags = false;
  (double, double)? _detail;
  bool _isReading = false;

  /// Takes over the shadows of [items], which have [count] rows from [first] on
  /// in an instance table of [rows].
  void place(
    Iterable<({RenderItem item, int first, int count})> items, {
    required int rows,
  }) {
    final before = _items;
    _items = Map.identity();
    for (final (:item, :first, :count) in items) {
      final last = before[item];
      _items[item] = last != null && last.first == first && last.count == count
          ? last
          : _Caster(first, count);
    }
    if (rows > _flags.length) {
      _flags = Uint32List(rows + rows ~/ 4)..setAll(0, _flags);
      _hasNewFlags = true;
    }
    for (final item in _items.keys) {
      final heightMap = (item.geometry as ClusterGeometry).heightMap;
      if (_heightMaps[item] != heightMap) _reshaped.add(item);
      _heightMaps[item] = heightMap;
    }
    _heightMaps.removeWhere((item, _) => !_items.containsKey(item));
  }

  // The height map of each item, and the items that got another one.
  final Map<RenderItem, Object?> _heightMaps = Map.identity();
  final Set<RenderItem> _reshaped = Set.identity();

  // The streamed meshes whose shadows were drawn too coarse.
  final Set<VirtualGeometryStream> _refined = Set.identity();

  /// Draws the shadows of [streams] again, which have more detail now.
  void refine(Set<VirtualGeometryStream> streams) => _refined.addAll(streams);

  /// Takes over [settings] for the frame.
  void configure(VirtualGeometrySettings settings) {
    _passes
      ..texelError = settings.shadowTexelError
      ..maxDrawables = settings.maxShadowInstances
      ..maxClusters = settings.maxShadowClusters
      ..displacementTexels = settings.displacementPixels
      ..maxPieces = settings.maxDisplacedPieces;
  }

  /// Reads the last pages' work into [into].
  void readStatistics(VirtualGeometryStatistics into) {
    if (_isReading) return;
    final reading = _passes.readCounters();
    if (reading == null) return;
    _isReading = true;
    reading
        .then((counters) {
          into
            ..shadowTriangles = counters.triangles
            ..shadowDropped =
                counters.dropped +
                math.max(0, counters.pieces - _passes.maxPieces);
        }, onError: (Object _) {})
        .whenComplete(() => _isReading = false);
  }

  @override
  bool draws(RenderItem item) => _items.containsKey(item);

  // The items are tracked with the other meshes, so only what the clusters
  // themselves change is left to report.
  @override
  void invalidate(VirtualShadowPageCache cache) {
    if (_refined.isNotEmpty) {
      for (final item in _items.keys) {
        final stream = (item.geometry as ClusterGeometry).stream;
        if (!_refined.contains(stream) && !_refined.contains(stream?.part)) {
          continue;
        }
        if (item.worldBounds case final bounds?) cache.invalidate(bounds);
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
      _passes.encode(commandBuffer, uniformTransients, pages);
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
    for (final MapEntry(key: item, value: caster) in _items.entries) {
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
      if (caster.flags == word) continue;
      caster.flags = word;
      _flags.fillRange(caster.first, caster.first + caster.count, word);
      _hasNewFlags = true;
    }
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

  final int first, count;

  /// The flags its rows have, or null before the first.
  int? flags;
}
