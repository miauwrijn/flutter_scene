import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/storage_buffer.dart';
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/light.dart' show ShadowCasterFaces;
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_gpu.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_kernels.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// Culls and rasterizes [VirtualGeometryBuffers] for pages of a virtual shadow
/// map, all of them in one compute pass.
class VirtualGeometryShadowGpu {
  VirtualGeometryShadowGpu(gpu.ShaderLibrary library, this._shared)
    : _kernels = VirtualGeometryKernels(library);

  /// How far a caster may lie from the full detail one, in texels.
  double texelError = 1.0;

  /// The most instances and assembly parts drawn, counted once for each page.
  int maxDrawables = 1 << 18;

  /// The most clusters drawn, counted once for each page.
  int maxClusters = 1 << 19;

  /// How many texels a triangle of a displaced surface is wide.
  double displacementTexels = 3;

  /// The most pieces of displaced triangles drawn, counted once for each page.
  int maxPieces = 1 << 18;

  /// The pages in a row of [texture].
  static const int pagesAcross = 16;

  static const int _pageTexels = 12;
  static const int _listWorkgroups = 2048;
  static const int _laneTreeItems = 256;

  final VirtualGeometryKernels _kernels;
  final VirtualGeometryBuffers _shared;
  StorageBuffer? _instanceFlags, _pages;

  /// The depths of the pages drawn last, as in a shadow map.
  gpu.Texture? get texture => _texture;
  gpu.Texture? _texture;

  /// Where page [index] starts in [texture].
  static (int, int) cornerOf(int index) => (
    index % pagesAcross * kVirtualShadowPageTexels,
    index ~/ pagesAcross * kVirtualShadowPageTexels,
  );

  /// The word the instances kernel reads for an instance.
  static int flagsOf({
    required int lightChannels,
    required bool castsShadow,
    required bool isMoving,
    required bool isDoubleSided,
    required bool isMasked,
  }) =>
      (lightChannels & 0xFF) |
      (castsShadow ? 1 << 8 : 0) |
      (isMoving ? 1 << 9 : 0) |
      (isDoubleSided ? 1 << 10 : 0) |
      (isMasked ? 1 << 11 : 0);

  /// Sets [flagsOf] every row of the instance table.
  void setInstanceFlags(Uint32List flags) {
    _instanceFlags?.dispose();
    _instanceFlags = StorageBuffer.fromData(
      flags.isEmpty ? Uint32List(1) : flags,
    );
  }

  /// Draws [pages] into [texture]. Returns the counters of these pages, which
  /// the caller disposes of, and what there was room for.
  VirtualGeometryShadowWork encode(
    gpu.CommandBuffer commandBuffer,
    TransientWriter transients,
    List<VirtualShadowPageDraw> pages,
  ) {
    final tables = _shared.tables!;
    const width = pagesAcross * kVirtualShadowPageTexels;
    final height =
        (pages.length + pagesAcross - 1) ~/
        pagesAcross *
        kVirtualShadowPageTexels;
    int room(int count, int most) =>
        math.min(math.max(count * pages.length, 1024), most);
    final drawableRoom = room(tables.drawableCount, maxDrawables);
    final clusterRoom = room(_shared.instancedClusters, maxClusters);

    _pages?.dispose();
    final pageTable = _pages = StorageBuffer.fromData(
      _packPages(pages),
      elementStride: 16,
    );
    final counters = _kernels.buffer(
      'counters',
      VirtualGeometryGpu.counterWords * 4,
    );
    final drawables = _kernels.buffer(
      'drawables',
      drawableRoom * VirtualGeometryGpu.drawableBytes,
    );
    final jobs = _kernels.buffer('jobs', drawableRoom * 16);
    final clusters = _kernels.buffer('clusters', clusterRoom * 16);
    final depth = _kernels.buffer('depth', width * height * 4);
    final counts = _kernels.buffer(
      'counts',
      VirtualGeometryGpu.counterWords * 4,
    );
    final uniforms = <String, TypedData>{
      'GeometryTables': _shared.tableInfo(),
      'GeometryViewInfo': Float32List(VirtualGeometryGpu.viewFloats)
        ..setAll(44, [
          texelError, 0.01, 0, 0, //
          tables.instanceCount.toDouble(), drawableRoom.toDouble(), //
          clusterRoom.toDouble(), 0, //
          pages.length.toDouble(), 0, 0, _shared.seconds,
        ]),
    };
    final selection = {
      'Tables': _shared.tableBuffer,
      'Drawables': drawables,
      'Counters': counters,
      'ShadowPages': pageTable,
    };
    final pass = VirtualGeometryPass(_kernels, commandBuffer, transients);
    void copyCounts() => pass.dispatch(
      'Counts',
      1,
      buffers: {'Counters': counters, 'ListCounts': counts},
      uniforms: {'GeometryCounts': Uint32List(4)},
    );
    pass
      ..fill(counters)
      // The bits of 1.0, which is the far plane.
      ..fill(depth, value: 0x3F800000, count: width * height)
      ..dispatch(
        'PageInstances',
        (math.max(1, tables.instanceCount) + 63) ~/ 64,
        buffers: {
          ...selection,
          'Instances': _shared.instances,
          'AssemblyJobs': jobs,
          'InstanceShadows': _instanceFlags!,
        },
        uniforms: uniforms,
      );
    if (tables.assemblyCount > 0) {
      copyCounts();
      pass.dispatch(
        'PagePlacements',
        _listWorkgroups,
        buffers: {
          ...selection,
          'Instances': _shared.instances,
          'AssemblyJobs': jobs,
          'ListCounts': counts,
          'PageRequests': _shared.pageRequests(isForShadows: true),
        },
        uniforms: uniforms,
      );
    }
    copyCounts();
    pass
      ..dispatch(
        'PageClusters',
        _listWorkgroups,
        buffers: {
          ...selection,
          'ClusterLists': clusters,
          'ListCounts': counts,
          'PageRequests': _shared.pageRequests(isForShadows: true),
        },
        uniforms: {
          ...uniforms,
          'GeometryClusterPass': Float32List.fromList([
            0,
            _laneTreeItems.toDouble(),
            0,
            0,
          ]),
        },
      )
      ..dispatch(
        'RasterPages',
        _listWorkgroups,
        buffers: {
          ...selection,
          'Geometry': _shared.geometry,
          'ClusterLists': clusters,
          'Screen': depth,
        },
        uniforms: uniforms,
      );
    if (_shared.isDisplaced) {
      final pieces = _kernels.buffer('pieces', maxPieces * 8);
      final info = Float32List.fromList([
        displacementTexels,
        maxPieces.toDouble(),
        0,
        0,
      ]);
      copyCounts();
      pass.dispatch(
        'PageSplit',
        _listWorkgroups,
        buffers: {
          ...selection,
          'Geometry': _shared.geometry,
          'ClusterLists': clusters,
          'ListCounts': counts,
          'Pieces': pieces,
        },
        uniforms: {...uniforms, 'GeometrySplit': info},
      );
      copyCounts();
      pass.dispatch(
        'RasterPagePieces',
        _listWorkgroups,
        buffers: {
          'Tables': _shared.tableBuffer,
          'Drawables': drawables,
          'ShadowPages': pageTable,
          'Geometry': _shared.geometry,
          'ClusterLists': clusters,
          'Screen': depth,
          'ListCounts': counts,
          'Pieces': pieces,
        },
        uniforms: {...uniforms, 'GeometryPieces': info},
      );
    }
    // The next pages count from 0 again, maybe before these are read.
    final kept = StorageBuffer.allocate(
      byteLength: VirtualGeometryGpu.counterWords * 4,
      hostVisible: false,
    );
    pass
      ..copy(
        counters,
        kept,
        first: 0,
        at: 0,
        count: VirtualGeometryGpu.counterWords,
      )
      ..end();

    var texture = _texture;
    if (texture == null || texture.height < height) {
      texture = _texture = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        width,
        height,
        format: gpu.PixelFormat.r32Float,
      );
    }
    commandBuffer.copyBufferToTexture(
      depth.asBufferView(lengthInBytes: width * height * 4),
      gpu.TextureRegion(texture, width: width, height: height),
    );
    return VirtualGeometryShadowWork(
      kept,
      drawableRoom: drawableRoom,
      clusterRoom: clusterRoom,
      pieceRoom: maxPieces,
    );
  }

  static Float32List _packPages(List<VirtualShadowPageDraw> pages) {
    final out = Float32List(pages.length * _pageTexels * 4);
    for (var i = 0; i < pages.length; i++) {
      final page = pages[i];
      final o = i * _pageTexels * 4;
      final m = page.matrix.storage;
      out.setAll(o, m);
      Vector4 row(int r) => Vector4(m[r], m[4 + r], m[8 + r], m[12 + r]);
      final x = row(0), y = row(1), z = row(2), w = row(3);
      final planes = [w + x, w - x, w + y, w - y, z, w - z];
      for (var k = 0; k < 6; k++) {
        final plane = planes[k];
        final length = plane.xyz.length;
        out.setAll(o + 16 + k * 4, (plane / length).storage);
      }
      final along = w.xyz.length;
      final isDirectional = along < 1e-9;
      // The part of the row across the light's axis, since a page off center
      // also has a part along it.
      final across = isDirectional
          ? x.xyz
          : x.xyz - w.xyz * (x.xyz.dot(w.xyz) / (along * along));
      final eye = isDirectional ? -z.xyz.normalized() : _meetingPoint(x, y, w);
      out
        ..setAll(o + 40, [
          eye.x, eye.y, eye.z, //
          across.length *
              kVirtualShadowPageTexels /
              2 /
              (isDirectional ? 1 : along),
        ])
        ..setAll(o + 44, [
          isDirectional ? 1 : 0,
          switch (page.casterFaces) {
            ShadowCasterFaces.both => 0,
            ShadowCasterFaces.front => 1,
            ShadowCasterFaces.back => 2,
          },
          (page.casterChannelMask & 0xFF).toDouble(),
          page.casters.index.toDouble(),
        ]);
    }
    return out;
  }

  // Where three planes meet, which for the rows of a perspective matrix is the
  // light.
  static Vector3 _meetingPoint(Vector4 a, Vector4 b, Vector4 c) {
    final bc = b.xyz.cross(c.xyz);
    final ca = c.xyz.cross(a.xyz);
    final ab = a.xyz.cross(b.xyz);
    return (bc * a.w + ca * b.w + ab * c.w) * (-1.0 / a.xyz.dot(bc));
  }

  void dispose() {
    _kernels.dispose();
    _instanceFlags?.dispose();
    _pages?.dispose();
    _instanceFlags = _pages = null;
    _texture = null;
  }
}

/// What the GPU will have counted for some pages, against what there was room
/// for.
class VirtualGeometryShadowWork {
  VirtualGeometryShadowWork(
    this._buffer, {
    required this.drawableRoom,
    required this.clusterRoom,
    required this.pieceRoom,
  });

  final StorageBuffer _buffer;
  final int drawableRoom, clusterRoom, pieceRoom;

  /// Reads the counters, once the frame has been submitted.
  Future<VirtualGeometryCounters> read() async {
    try {
      return await VirtualGeometryCounters.read(_buffer);
    } finally {
      _buffer.dispose();
    }
  }

  /// How full the fullest list was. Above 1 something was left out.
  double loadOf(VirtualGeometryCounters counters) => [
    counters.drawables / drawableRoom,
    counters.assemblies / drawableRoom,
    counters.softwareClusters / clusterRoom,
    counters.pieces / pieceRoom,
  ].reduce(math.max);

  /// What did not fit, and so casts no shadow.
  int droppedOf(VirtualGeometryCounters counters) =>
      counters.dropped + math.max(0, counters.pieces - pieceRoom);
}
