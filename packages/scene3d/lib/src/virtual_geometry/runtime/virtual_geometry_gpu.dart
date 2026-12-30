import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/storage_buffer.dart';
import 'package:vector_math/vector_math.dart' show Matrix4;

import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_kernels.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// Counters of one frame of [VirtualGeometryGpu].
class VirtualGeometryCounters {
  VirtualGeometryCounters(this.words);

  /// Reads [buffer] once the GPU has finished with it.
  static Future<VirtualGeometryCounters> read(StorageBuffer buffer) async =>
      VirtualGeometryCounters(
        Uint32List.sublistView(
          Uint8List.fromList(
            await VirtualGeometryGpu._read(
              buffer,
              VirtualGeometryGpu.counterWords * 4,
            ),
          ),
        ),
      );

  final Uint32List words;

  /// Instances and assembly parts that passed culling.
  int get drawables => words[0];

  /// Assemblies whose parts were looked at.
  int get assemblies => words[1];

  int get softwareClusters => words[2];
  int get hardwareClusters => words[3];

  /// Triangles of the clusters that were rasterized.
  int get triangles => words[10];

  /// The pieces that displaced triangles were split into, drawn or not.
  int get pieces => words[18];

  /// What did not fit in a list, and so was not drawn.
  int get dropped => words[7] + words[8] + words[9];
}

/// The [VirtualGeometryTables] on the GPU, shared by every view.
class VirtualGeometryBuffers {
  // A stage may bind only eight storage buffers on WebGPU, so the tables lie one
  // after another in as few as their use allows.
  StorageBuffer? _tableBuffer, _geometry, _instances;
  final Uint32List _firstTexels = Uint32List(12);

  /// What was uploaded.
  VirtualGeometryTables? get tables => _tables;
  VirtualGeometryTables? _tables;

  /// The clusters of every level that the instances have together.
  int instancedClusters = 0;

  /// Every table but the vertices, triangles and instances.
  StorageBuffer get tableBuffer => _tableBuffer!;

  /// The vertices, the triangles, and then the joints of the frame.
  StorageBuffer get geometry => _geometry!;

  /// The instances, and then where they were in the last frame once one of them
  /// has moved.
  StorageBuffer get instances => _instances!;

  /// The GeometryTables block, for a view whose depth starts at word
  /// [firstDepth] of its buffer.
  Uint32List tableInfo({int firstDepth = 0}) =>
      Uint32List.fromList(_firstTexels)
        ..[8] = firstDepth
        ..[9] = hasMotion ? _instanceRoom ~/ 4 : 0
        ..[10] = _pageRequests == null ? 0 : _firstPageTexel
        ..[11] = _room[_tableCount] + _room[_tableCount + 1];

  // The words each table takes in its buffer, and how many are written: the
  // tables of [tableBuffer], the vertices, the triangles, and the joints.
  static const int _tableCount = 9;
  final List<int> _room = List.filled(_tableCount + 3, 0);
  final List<int> _written = List.filled(_tableCount + 3, 0);
  Float32List _writtenMeshes = Float32List(0);
  int _epoch = 0, _maskVersion = 0;

  int _firstPageTexel = 0;

  static StorageBuffer _joined(
    List<TypedData> parts, {
    List<int>? room,
    List<int>? reserved,
  }) {
    int roomOf(int i) => room?[i] ?? parts[i].lengthInBytes ~/ 4;
    var words = 0;
    for (var i = 0; i < parts.length; i++) {
      words += roomOf(i);
    }
    final buffer = StorageBuffer.allocate(
      byteLength: math.max(words * 4, 16),
      elementStride: 16,
    );
    var at = 0;
    for (var i = 0; i < parts.length; i++) {
      if (parts[i].lengthInBytes > 0) {
        buffer.writeBytes(
          parts[i],
          offsetInBytes: (at + (reserved?[i] ?? 0)) * 4,
        );
      }
      at += roomOf(i);
    }
    return buffer;
  }

  /// Uploads what [tables] gained since the last upload, or all of them when
  /// they changed otherwise or outgrew their buffers.
  ///
  /// [moved] is as for [uploadInstances].
  void upload(
    VirtualGeometryTables tables, [
    List<MovedInstances> moved = const [],
  ]) {
    final isNew = !identical(tables, _tables) || tables.geometryEpoch != _epoch;
    // A frame in flight may still read the rows that changed, so those go to a
    // new buffer. What is added is read by later frames only.
    final keepsRows =
        !isNew &&
        tables.maskVersion == _maskVersion &&
        _startsWith(tables.meshes, _writtenMeshes);
    final oldTables = _tableBuffer;
    _tableBuffer = _extended(_tableBuffer, 0, [
      tables.meshes,
      tables.clusters,
      tables.nodes,
      tables.items,
      tables.assemblies,
      tables.placements,
      tables.materialTable,
      tables.maskTable,
      tables.clusterPages,
    ], canAppend: keepsRows);
    if (!identical(oldTables, _tableBuffer)) oldTables?.dispose();
    _uploadGeometry(tables, canAppend: !isNew);
    var texels = 0;
    for (var i = 0; i < _tableCount - 1; i++) {
      texels += _room[i] ~/ 4;
      if (i < 7) _firstTexels[i] = texels;
    }
    _firstPageTexel = texels;
    _firstTexels[7] = _room[_tableCount];
    _tables = tables;
    _epoch = tables.geometryEpoch;
    _maskVersion = tables.maskVersion;
    _writtenMeshes = Float32List.fromList(tables.meshes);
    _updateSways(tables);
    uploadInstances(tables, moved);
  }

  void _uploadGeometry(
    VirtualGeometryTables tables, {
    required bool canAppend,
  }) {
    final old = _geometry, oldFirstTriangle = _room[_tableCount];
    final reserved = [
      tables.reservedVertices * VirtualGeometryTables.vertexWords,
      tables.reservedTriangles * VirtualGeometryTables.triangleWords,
    ];
    final geometry = _geometry = _extended(
      old,
      _tableCount,
      [tables.vertices, tables.triangles, Float32List(_jointRoom)],
      canAppend: canAppend,
      reserved: [...reserved, 0],
    );
    final keepsPages = reserved[0] > 0 && listEquals(reserved, _reserved);
    _reserved = reserved;
    if (identical(old, geometry)) return;
    _hasNewJoints = _joints.isNotEmpty;
    if (old == null) return;
    _retired.add(old);
    if (keepsPages) {
      // The pages of streamed meshes are only on the GPU.
      _copies
        ..add(_Copy(old, geometry, 0, 0, reserved[0]))
        ..add(
          _Copy(
            old,
            geometry,
            oldFirstTriangle,
            _room[_tableCount],
            reserved[1],
          ),
        );
    } else {
      _copies.clear();
    }
  }

  // Each joint as two matrices of three rows, now and in the last frame.
  Float32List _joints = Float32List(0);
  int _jointRoom = 0;
  bool _hasNewJoints = false;

  /// Takes over the [joints] of the frame, for [stream] to put on the GPU.
  void setJoints(Float32List joints) {
    _joints = joints;
    _hasNewJoints = joints.isNotEmpty;
    if (joints.length <= _jointRoom) return;
    _jointRoom = joints.length + joints.length ~/ 2;
    if (_tables case final tables?) _uploadGeometry(tables, canAppend: true);
  }

  List<int> _reserved = const [0, 0];
  final List<_Copy> _copies = [];
  final List<StorageBuffer> _retired = [];

  // Adds the new ends of [parts], which are the tables from [first] on, to
  // [buffer], or returns a new one with all of them. The first [reserved] words
  // of each are left alone.
  StorageBuffer _extended(
    StorageBuffer? buffer,
    int first,
    List<TypedData> parts, {
    required bool canAppend,
    List<int>? reserved,
  }) {
    int wordsOf(int i) => (reserved?[i] ?? 0) + parts[i].lengthInBytes ~/ 4;
    var fits = buffer != null && canAppend;
    for (var i = 0; i < parts.length; i++) {
      fits =
          fits &&
          wordsOf(i) >= _written[first + i] &&
          wordsOf(i) <= _room[first + i];
    }
    if (fits) {
      var at = 0;
      for (var i = 0; i < parts.length; i++) {
        final from = _written[first + i], to = wordsOf(i);
        final skipped = reserved?[i] ?? 0;
        if (to > from) {
          buffer!.writeBytes(
            Uint32List.sublistView(parts[i], from - skipped, to - skipped),
            offsetInBytes: (at + from) * 4,
          );
          _written[first + i] = to;
        }
        at += _room[first + i];
      }
      return buffer!;
    }
    // Half as much again once a table has grown, in whole texels.
    for (var i = 0; i < parts.length; i++) {
      final words = wordsOf(i);
      final hasGrown = canAppend && words > _room[first + i];
      if (hasGrown) {
        _room[first + i] =
            (words + (words - (reserved?[i] ?? 0)) ~/ 2 + 3) & ~3;
      } else if (!canAppend) {
        _room[first + i] = (words + 3) & ~3;
      }
      _written[first + i] = words;
    }
    return _joined(
      parts,
      room: _room.sublist(first, first + parts.length),
      reserved: reserved,
    );
  }

  /// For each page of a streamed mesh what the views, and the pages of virtual
  /// shadow maps, asked for. Null while no mesh is streamed.
  StorageBuffer? _pageRequests, _shadowPageRequests;

  // Takes the shadows' requests while the others are read. A view asks again
  // the next frame, but a page of a shadow map is drawn once and then kept.
  StorageBuffer? _spareShadowRequests;
  bool _hasSwapped = false;

  /// The buffer the selection notes pages in.
  StorageBuffer pageRequests({required bool isForShadows}) =>
      (isForShadows ? _shadowPageRequests : _pageRequests) ??
      (_noRequests ??= StorageBuffer.allocate(
        byteLength: 16,
        hostVisible: false,
      ));
  StorageBuffer? _noRequests;

  /// Brings the GPU up to what [streaming] placed and tells it what the frames
  /// before asked for. Called after [upload], before the frame's first pass.
  void stream(
    VirtualGeometryKernels kernels,
    TransientWriter transients,
    VirtualGeometryStreaming? streaming,
  ) {
    final writes = streaming?.takeWrites() ?? const [];
    final texels = _takeChangedTexels(_tables!);
    final isStreaming = streaming != null && !streaming.isEmpty;
    if (!isStreaming) {
      _pageRequests?.dispose();
      _shadowPageRequests?.dispose();
      _spareShadowRequests?.dispose();
      _pageRequests = _shadowPageRequests = _spareShadowRequests = null;
      _hasSwapped = false;
    }
    final fills = <StorageBuffer>[];
    if (isStreaming) {
      final bytes = math.max(16, streaming.pageLimit * 4);
      StorageBuffer sized(StorageBuffer? current, {bool isKept = false}) {
        if (current != null && current.byteLength >= bytes) return current;
        final buffer = StorageBuffer.allocate(
          byteLength: bytes + bytes ~/ 2 + 3 & ~3,
          hostVisible: false,
        );
        fills.add(buffer);
        if (current != null && isKept) {
          _copies.add(_Copy(current, buffer, 0, 0, current.byteLength ~/ 4));
          _retired.add(current);
        } else {
          current?.dispose();
        }
        return buffer;
      }

      _pageRequests = sized(_pageRequests);
      if (_isReadingRequests) {
        _hasUnread = true;
        if (!_hasSwapped) {
          _hasSwapped = true;
          final spare = sized(_spareShadowRequests);
          if (!fills.contains(spare)) fills.add(spare);
          _spareShadowRequests = _shadowPageRequests;
          _shadowPageRequests = spare;
        } else {
          _shadowPageRequests = sized(_shadowPageRequests, isKept: true);
        }
      } else {
        _shadowPageRequests = sized(_shadowPageRequests, isKept: _hasSwapped);
        for (final buffer in [
          _pageRequests!,
          if (!_hasSwapped) _shadowPageRequests!,
        ]) {
          if (!fills.contains(buffer)) fills.add(buffer);
        }
        _hasSwapped = false;
        _isReadingRequests = true;
        // Once the frame has been recorded.
        scheduleMicrotask(() => _readRequests(streaming));
      }
    }
    if (_copies.isEmpty &&
        writes.isEmpty &&
        texels.isEmpty &&
        fills.isEmpty &&
        _instanceWrites.isEmpty &&
        !_hasNewJoints) {
      _retire();
      return;
    }
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final pass = VirtualGeometryPass(kernels, commandBuffer, transients);
    fills.forEach(pass.fill);
    for (final copy in _copies) {
      pass.copy(
        copy.from,
        copy.to,
        first: copy.first,
        at: copy.at,
        count: copy.count,
      );
    }
    final staging = <StorageBuffer>[];
    // Written by the GPU, since the frames in flight still read the last ones.
    if (_hasNewJoints) {
      _hasNewJoints = false;
      final source = StorageBuffer.fromData(_joints);
      staging.add(source);
      pass.copy(
        source,
        geometry,
        first: 0,
        at: _room[_tableCount] + _room[_tableCount + 1],
        count: _joints.length,
      );
    }
    if (_instanceWrites.isNotEmpty) {
      final source = _joined([for (final (_, rows) in _instanceWrites) rows]);
      staging.add(source);
      var first = 0;
      for (final (at, rows) in _instanceWrites) {
        pass.copy(source, instances, first: first, at: at, count: rows.length);
        first += rows.length;
      }
      _instanceWrites.clear();
    }
    if (writes.isNotEmpty) {
      final parts = <TypedData>[];
      final targets = <(int, int)>[];
      final firstTriangleWord = _room[_tableCount];
      for (final (:firstVertex, :firstTriangle, :page) in writes) {
        final (
          :vertices,
          :triangles,
          :bricks,
          :secondUvs,
          :influences,
          :morphs,
        ) = page;
        const triangleWords = VirtualGeometryTables.triangleWords;
        final firstBrick = firstTriangle + triangles.length ~/ triangleWords;
        final moved = Uint32List.fromList(triangles);
        // A triangle's first word is a vertex.
        for (var i = 0; i < moved.length; i += 2) {
          moved[i] += firstVertex;
        }
        void add(Uint32List words, int at) {
          if (words.isEmpty) return;
          parts.add(words);
          targets.add((at, words.length));
        }

        add(vertices, firstVertex * VirtualGeometryTables.vertexWords);
        add(moved, firstTriangleWord + firstTriangle * triangleWords);
        add(bricks, firstTriangleWord + firstBrick * triangleWords);
        add(
          secondUvs,
          firstTriangleWord + _tables!.firstStreamedUv + firstVertex,
        );
        if (influences.isEmpty) continue;
        final firstInfluence = _tables!.firstStreamedInfluence;
        final firstMorph = firstBrick + bricks.length ~/ triangleWords;
        final placed = Uint32List.fromList(influences);
        for (
          var i = influenceWords - 1;
          i < placed.length;
          i += influenceWords
        ) {
          if (placed[i] == ClusterMorphs.noRun) continue;
          placed[i] += firstMorph - firstInfluence ~/ triangleWords;
        }
        add(
          placed,
          firstTriangleWord + firstInfluence + firstVertex * influenceWords,
        );
        add(morphs, firstTriangleWord + firstMorph * triangleWords);
      }
      final source = _joined(parts);
      staging.add(source);
      var first = 0;
      for (final (at, count) in targets) {
        pass.copy(source, geometry, first: first, at: at, count: count);
        first += count;
      }
    }
    if (texels.isNotEmpty) {
      final patch = Uint32List(texels.length * 5);
      for (final (i, (:first, :rows, :texel)) in texels.indexed) {
        patch
          ..[i * 5] = first + texel
          ..setRange(i * 5 + 1, i * 5 + 5, rows, texel * 4);
      }
      final source = StorageBuffer.fromData(patch);
      staging.add(source);
      pass.dispatch(
        'Patch',
        (texels.length + 63) ~/ 64,
        buffers: {'Source': source, 'Target': tableBuffer},
        uniforms: {
          'GeometryPatch': Uint32List.fromList([texels.length, 0, 0, 0]),
        },
      );
    }
    pass.end();
    rendererSubmissions.submit(commandBuffer);
    for (final buffer in staging) {
      buffer.dispose();
    }
    _retire();
  }

  // What the pages that came and went changed in the tables: a texel of [rows],
  // whose table starts at texel [first] of the buffer.
  List<({int first, Uint32List rows, int texel})> _takeChangedTexels(
    VirtualGeometryTables tables,
  ) {
    const clusterTexels = VirtualGeometryTables.clusterTexels;
    const placementTexels = VirtualGeometryTables.placementTexels;
    final clusters = tables.clusters;
    final clusterRows = Uint32List.sublistView(clusters);
    final placementRows = Uint32List.sublistView(tables.placements);
    return [
      for (final c in tables.takeChangedClusters()) ...[
        (
          first: _firstTexels[0],
          rows: clusterRows,
          texel: c * clusterTexels + 3,
        ),
        if (VirtualGeometryTables.hasBricks(clusters, c))
          (
            first: _firstTexels[0],
            rows: clusterRows,
            texel: c * clusterTexels + 4,
          ),
      ],
      for (final p in tables.takeChangedPlacements())
        (
          first: _firstTexels[4],
          rows: placementRows,
          texel: p * placementTexels + 5,
        ),
    ];
  }

  void _retire() {
    _copies.clear();
    for (final buffer in _retired) {
      buffer.dispose();
    }
    _retired.clear();
  }

  // Whether requests are on their way, and whether frames were drawn since.
  bool _isReadingRequests = false, _hasUnread = false;

  Future<void> _readRequests(VirtualGeometryStreaming streaming) async {
    try {
      final reading = [
        for (final buffer in [?_pageRequests, ?_shadowPageRequests])
          VirtualGeometryGpu._read(
            buffer,
            math.min(streaming.pageLimit * 4, buffer.byteLength),
          ),
      ];
      for (final (i, words) in (await Future.wait(reading)).indexed) {
        streaming.takeRequests(
          Uint32List.sublistView(Uint8List.fromList(words)),
          isForShadows: i == 1,
        );
      }
    } catch (_) {
      // The next frame asks again.
    } finally {
      _isReadingRequests = false;
      if (_hasUnread) streaming.onNews();
      _hasUnread = false;
    }
  }

  static bool _startsWith(Float32List list, Float32List start) {
    if (list.length < start.length) return false;
    for (var i = 0; i < start.length; i++) {
      if (list[i] != start[i]) return false;
    }
    return true;
  }

  /// Uploads only the materials of [tables], of which there are as many as
  /// before.
  void uploadMaterials(VirtualGeometryTables tables) {
    tableBuffer.writeBytes(
      tables.materialTable,
      offsetInBytes: _firstTexels[5] * 16,
    );
    _updateSways(tables);
  }

  void _updateSways(VirtualGeometryTables tables) {
    sways = tables.materials.any((material) => material.sway != null);
    isDisplaced = tables.materials.any((material) => material.heightMap >= 0);
  }

  /// Whether a height map moves any surface.
  bool isDisplaced = false;

  /// Whether a material moves its surfaces.
  bool sways = false;

  /// The time surfaces sway by, now and in the last frame.
  double seconds = 0.0, previousSeconds = 0.0;

  /// Takes over the rows of [tables] that were written since the last call, for
  /// [stream] to put on the GPU. A first table, one that started over and one
  /// that outgrew its buffer are uploaded here.
  ///
  /// [moved] holds the rows that instances had in the last frame, for those
  /// that are somewhere else now.
  void uploadInstances(
    VirtualGeometryTables tables, [
    List<MovedInstances> moved = const [],
  ]) {
    const floats = VirtualGeometryTables.instanceTexels * 4;
    hasMotion = moved.isNotEmpty;
    final rows = tables.instances;
    final writes = tables.takeInstanceWrites();
    if (_instances == null ||
        tables.instanceEpoch != _instanceEpoch ||
        rows.length > _instanceRoom ||
        (hasMotion && !_hasLastInstances)) {
      _instanceEpoch = tables.instanceEpoch;
      _hasLastInstances = _hasLastInstances || hasMotion;
      if (rows.length > _instanceRoom || _instances == null) {
        _instanceRoom = rows.length + rows.length ~/ (4 * floats) * floats;
      }
      _instances?.dispose();
      final buffer = _instances = StorageBuffer.allocate(
        byteLength: math.max(_instanceRoom * (_hasLastInstances ? 8 : 4), 16),
        elementStride: 16,
      );
      _instanceWrites.clear();
      _lastMoved = const [];
      if (rows.isEmpty) return;
      buffer.writeBytes(rows);
      if (!_hasLastInstances) return;
      buffer.writeBytes(rows, offsetInBytes: _instanceRoom * 4);
      for (final (:first, rows: last) in moved) {
        buffer.writeBytes(
          last,
          offsetInBytes: (_instanceRoom + first * floats) * 4,
        );
      }
      _lastMoved = moved;
      return;
    }
    Float32List rowsOf(int first, int count) =>
        Float32List.sublistView(rows, first * floats, (first + count) * floats);
    for (final (:first, :count) in writes) {
      _instanceWrites.add((first * floats, rowsOf(first, count)));
    }
    if (!_hasLastInstances) return;
    // What moved before stands still now, unless it moved again.
    for (final (:first, rows: last) in _lastMoved) {
      _instanceWrites.add((
        _instanceRoom + first * floats,
        rowsOf(first, last.length ~/ floats),
      ));
    }
    for (final (:first, :count) in writes) {
      _instanceWrites.add((
        _instanceRoom + first * floats,
        rowsOf(first, count),
      ));
    }
    for (final (:first, rows: last) in moved) {
      _instanceWrites.add((_instanceRoom + first * floats, last));
    }
    _lastMoved = moved;
  }

  // The floats there is room for, and which table they are of.
  int _instanceRoom = 0, _instanceEpoch = -1;

  // Whether the rows of the last frame follow. They take as much room again, so
  // only once an instance has moved.
  bool _hasLastInstances = false;
  List<MovedInstances> _lastMoved = const [];

  // The rows for [stream] to write, and the float each run starts at.
  final List<(int, Float32List)> _instanceWrites = [];

  /// Whether any instance moved since the last frame.
  bool hasMotion = false;

  void dispose() {
    _tableBuffer?.dispose();
    _geometry?.dispose();
    _instances?.dispose();
    _pageRequests?.dispose();
    _shadowPageRequests?.dispose();
    _spareShadowRequests?.dispose();
    _noRequests?.dispose();
    _retire();
    _tableBuffer = _geometry = _instances = null;
    _pageRequests = _shadowPageRequests = null;
    _spareShadowRequests = _noRequests = null;
    _tables = null;
  }
}

/// The rows that instances had in the last frame, and the first one's id.
typedef MovedInstances = ({int first, Float32List rows});

/// A range of words to copy between buffers.
class _Copy {
  _Copy(this.from, this.to, this.first, this.at, this.count);

  final StorageBuffer from, to;
  final int first, at, count;
}

/// Culls and rasterizes [VirtualGeometryBuffers] for one view, in compute
/// passes.
///
/// Each step selects what [VirtualGeometryReference] selects. The result is
/// [surfaceA] and [surfaceB], which hold the visible surface of every pixel.
class VirtualGeometryGpu {
  VirtualGeometryGpu(
    gpu.ShaderLibrary library,
    this._shared, {
    this.maxDrawables = 1 << 20,
    this.maxSoftwareClusters = 1 << 20,
    this.usesOcclusion = true,
  }) : _kernels = VirtualGeometryKernels(library);

  /// The most instances and assembly parts drawn in a frame.
  int maxDrawables;

  /// The most small-triangle clusters drawn in a frame, up to 2^22.
  int maxSoftwareClusters;

  /// How many pixels a triangle of a displaced surface is wide.
  double displacementPixels = 3;

  /// The most pieces of displaced triangles drawn in a frame.
  int maxPieces = 1 << 18;

  /// Whether clusters behind what the last frame drew are held back, and
  /// tested again against this frame.
  bool usesOcclusion;

  /// The raster kernels index their slots with these.
  static const int maxHardwareClusters = 1 << 20;
  static const int _bigTriangles = 1 << 21;
  static const int _bigTiles = 1 << 18;
  static const int _occludedNodes = 1 << 20;
  static const int _heldBranches = 1 << 18;

  /// Workgroups of the kernels that loop over a list until it is empty.
  static const int _listWorkgroups = 2048;

  /// Trees of clusters up to this size are walked by a single lane.
  static const int _laneTreeItems = 256;

  /// The words of the Counters buffer.
  static const int counterWords = 32;

  /// The words after them, for the large triangles and their tiles.
  static const int _entryWords = _bigTriangles + 4 * _bigTiles;

  /// The room for held nodes, and the largest tree that one lane walks.
  static final Float32List _clusterPassInfo = Float32List.fromList([
    _occludedNodes.toDouble(),
    _laneTreeItems.toDouble(),
    0,
    0,
  ]);

  /// The bytes of a row in the Drawables buffer.
  static const int drawableBytes = 96;

  /// The floats of the GeometryViewInfo block.
  static const int viewFloats = 56;

  /// The pixels a tile of [tileMask] is wide and high.
  static const int tileSize = 32;

  final VirtualGeometryKernels _kernels;
  final VirtualGeometryBuffers _shared;

  StorageBuffer? _counters, _drawables, _lists, _screen;
  int _firstDepth = 0;
  Float64List? _lastViewProjection;
  int _lastWidth = 0, _lastHeight = 0;
  int _frame = 0;
  int _stamp = 0;
  // The buffer that stamps are compared in, which starts out with garbage.
  StorageBuffer? _filledState;

  /// The depth, 0 where nothing was drawn, the packed normal and material, and
  /// the texture coordinates.
  gpu.Texture? get surfaceA => _surfaceA;
  gpu.Texture? _surfaceA;

  /// The vertex color, and the high bits of the material in alpha.
  gpu.Texture? get surfaceB => _surfaceB;
  gpu.Texture? _surfaceB;

  /// How far each pixel's surface moved since the last frame, or null when
  /// [encode] was not asked for it.
  gpu.Texture? get motion => _hasMotion ? _motion : null;
  gpu.Texture? _motion;
  bool _hasMotion = false;

  /// Which materials each 32 pixel tile of the screen holds.
  gpu.Texture? get tileMask => _tileMask;
  gpu.Texture? _tileMask;

  int get tilesX => _tilesX;
  int _tilesX = 0;
  int get tilesY => _tilesY;
  int _tilesY = 0;

  /// Draws [view] into the surface textures.
  ///
  /// With [previousViewProjection] it fills [motion] as well, unless no instance
  /// moved.
  ///
  /// Voxels are dithered differently in each frame when temporal antialiasing
  /// [isAveraged] over them.
  void encode(
    gpu.CommandBuffer commandBuffer,
    TransientWriter transients,
    VirtualGeometryView view, {
    int debugMode = 0,
    Matrix4? previousViewProjection,
    bool isAveraged = false,
  }) {
    final scene = _shared.tables;
    if (scene == null) throw StateError('Call upload before encode');
    final width = view.width, height = view.height;
    final pixels = width * height;
    final drawableRoom = math.min(
      maxDrawables,
      math.max(1, scene.drawableCount),
    );
    final tables = _shared.tableBuffer, instances = _shared.instances;
    StorageBuffer buffer(String name, int bytes) =>
        _kernels.buffer(name, bytes);

    _tilesX = (width + tileSize - 1) ~/ tileSize;
    _tilesY = (height + tileSize - 1) ~/ tileSize;
    final tiles = _tilesX * _tilesY;
    final counters = _counters = buffer(
      'counters',
      (counterWords + _entryWords + tiles * 2) * 4,
    );
    final counts = buffer('counts', counterWords * 4);
    final drawables = _drawables = buffer(
      'drawables',
      drawableRoom * drawableBytes,
    );
    final lists = _lists = buffer(
      'lists',
      (2 * maxSoftwareClusters + maxHardwareClusters) * 16,
    );
    // What is held back, and then the jobs (virtual_geometry_counters.glsl).
    final held = buffer(
      'held',
      _occludedNodes * 8 +
          (_heldBranches + math.max<int>(1, scene.instanceCount)) * 16,
    );
    final state = buffer(
      'state',
      (9 * maxSoftwareClusters + 4 * maxHardwareClusters + _bigTriangles) * 4,
    );

    final info = Float32List(viewFloats)
      ..setAll(0, view.viewProjection)
      ..setAll(16, view.planes)
      ..setAll(40, [
        view.eyeX, view.eyeY, view.eyeZ, view.projectionScale, //
        view.pixelError, view.nearClamp, view.near, view.softwarePixels, //
        scene.instanceCount.toDouble(), drawableRoom.toDouble(), //
        maxSoftwareClusters.toDouble(), maxHardwareClusters.toDouble(), //
        width.toDouble(),
        height.toDouble(),
        isAveraged ? (_frame++ % 64).toDouble() : -1, //
        _shared.seconds,
      ]);
    // The depth pyramid, from tiles of 8 by 8 pixels up to a single value.
    final levels = <(int, int, int)>[];
    var pyramidWords = 0;
    var levelWidth = (width + 7) ~/ 8, levelHeight = (height + 7) ~/ 8;
    final firstWidth = levelWidth, firstHeight = levelHeight;
    while (true) {
      levels.add((pyramidWords, levelWidth, levelHeight));
      pyramidWords += levelWidth * levelHeight;
      if (levelWidth == 1 && levelHeight == 1) break;
      levelWidth = (levelWidth + 1) ~/ 2;
      levelHeight = (levelHeight + 1) ~/ 2;
    }
    final firstDepth = _firstDepth = pyramidWords;
    final screen = _screen = buffer('screen', (pyramidWords + pixels * 2) * 4);
    final viewInfo = <String, TypedData>{
      'GeometryViewInfo': info,
      'GeometryTables': _shared.tableInfo(firstDepth: firstDepth),
    };
    Float32List occlusionInfo(Float64List? viewProjection) {
      final f = Float32List(24);
      if (viewProjection != null) f.setAll(0, viewProjection);
      return f..setAll(16, [
        viewProjection == null ? 0 : 1,
        firstWidth.toDouble(), firstHeight.toDouble(), 0.05, //
        levels.length.toDouble(),
        width.toDouble(),
        height.toDouble(),
        0,
      ]);
    }

    final hasLast = _lastWidth == width && _lastHeight == height;
    final before = occlusionInfo(
      usesOcclusion && hasLast ? _lastViewProjection : null,
    );
    final noOcclusion = occlusionInfo(null);
    final now = occlusionInfo(usesOcclusion ? view.viewProjection : null);
    Float32List vec4(double x, [double y = 0, double z = 0, double w = 0]) =>
        Float32List.fromList([x, y, z, w]);

    final pass = VirtualGeometryPass(_kernels, commandBuffer, transients);
    if (_stamp == 0 || !identical(state, _filledState)) {
      pass.fill(state);
      _filledState = state;
    }
    _stamp = _stamp % 16000000 + 1;
    final stamp = _stamp.toDouble();
    // [isFirstPass] once the first occlusion pass has filled the lists, and
    // [hasFirstPieces] once it has split the displaced triangles in them.
    // [drawsLarge] before the large triangles that were listed since are drawn,
    // and [drawsTiles] before their tiles are.
    void copyCounts({
      bool isFirstPass = false,
      bool hasFirstPieces = false,
      bool drawsLarge = false,
      bool drawsTiles = false,
    }) => pass.dispatch(
      'Counts',
      1,
      buffers: {'Counters': counters, 'ListCounts': counts},
      uniforms: {
        'GeometryCounts': Uint32List.fromList([
          isFirstPass
              ? 1
              : drawsLarge
              ? 2
              : drawsTiles
              ? 3
              : 0,
          maxSoftwareClusters,
          maxHardwareClusters,
          hasFirstPieces ? 1 : 0,
        ]),
      },
    );
    pass
      ..fill(counters, count: counterWords)
      ..fill(counters, first: counterWords + _entryWords, count: tiles * 2)
      ..fill(screen, value: 0xFFFFFFFF, first: firstDepth, count: pixels * 2)
      ..dispatch(
        'Instances',
        (math.max(1, scene.instanceCount) + 63) ~/ 64,
        buffers: {
          'Tables': tables,
          'Instances': instances,
          'Drawables': drawables,
          'AssemblyJobs': held,
          'Counters': counters,
        },
        uniforms: viewInfo,
      );
    void selectParts(String kernel, Float32List occlusion) {
      if (scene.assemblyCount == 0) return;
      copyCounts();
      pass.dispatch(
        kernel,
        _listWorkgroups,
        buffers: {
          'Tables': tables,
          'Instances': instances,
          'AssemblyJobs': held,
          'Drawables': drawables,
          'Screen': screen,
          'Counters': counters,
          'ListCounts': counts,
          'PageRequests': _shared.pageRequests(isForShadows: false),
        },
        uniforms: {...viewInfo, 'ClusterOcclusion': occlusion},
      );
    }

    void selectClusters(String kernel, Float32List occlusion) {
      copyCounts();
      pass.dispatch(
        kernel,
        _listWorkgroups,
        buffers: {
          'Tables': tables,
          'Drawables': drawables,
          'ClusterLists': lists,
          'Screen': screen,
          'Counters': counters,
          'ListCounts': counts,
          'OccludedNodes': held,
          'PageRequests': _shared.pageRequests(isForShadows: false),
        },
        uniforms: {
          ...viewInfo,
          'ClusterOcclusion': occlusion,
          'GeometryClusterPass': _clusterPassInfo,
        },
      );
    }

    void buildPyramid() {
      for (var i = 0; i < levels.length; i++) {
        final (first, w, h) = levels[i];
        final (from, fromWidth, fromHeight) = i == 0
            ? (0, 0, 0)
            : levels[i - 1];
        pass.dispatch(
          'DepthPyramid',
          (w * h + 63) ~/ 64,
          buffers: {'Screen': screen},
          uniforms: {
            'GeometryOcclusionBuild': Float32List.fromList([
              for (final v in [
                i, width, height, firstWidth, //
                first, w, h, from, //
                fromWidth, fromHeight, firstDepth, 0,
              ])
                v.toDouble(),
            ]),
          },
        );
      }
    }

    final raster = {
      'Tables': tables,
      'Geometry': _shared.geometry,
      'Drawables': drawables,
      'ClusterLists': lists,
      'Screen': screen,
      'Counters': counters,
    };
    void rasterDepth(int round, Float32List occlusion) => pass.dispatch(
      'RasterDepth',
      _listWorkgroups,
      label: 'RasterDepth$round',
      buffers: {...raster, 'ListCounts': counts, 'ClusterState': state},
      uniforms: {
        ...viewInfo,
        'GeometryRasterRange': vec4(round.toDouble(), stamp),
        'ClusterOcclusion': occlusion,
      },
    );
    void rasterIds(
      int mode, [
      String kernel = 'RasterIds',
      Float32List? occlusion,
    ]) => pass.dispatch(
      kernel,
      _listWorkgroups,
      label: '$kernel$mode',
      buffers: {...raster, 'ListCounts': counts, 'ClusterState': state},
      uniforms: {
        ...viewInfo,
        'GeometryRasterIds': vec4(mode.toDouble(), stamp),
        'ClusterOcclusion': ?occlusion,
      },
    );

    // Draws the depth of what was listed as too large for a lane since the last
    // time.
    // [occlusion] is of depth that this frame drew.
    void drawLarge([Float32List? occlusion]) {
      copyCounts(drawsLarge: true);
      rasterIds(7, 'RasterLarge');
      rasterIds(7, 'RasterLargeBricks', occlusion ?? noOcclusion);
      copyCounts(drawsTiles: true);
      rasterIds(3, 'RasterLarge');
    }

    final pieces = _shared.isDisplaced ? buffer('pieces', maxPieces * 8) : null;
    void rasterPieces(int mode) => pass.dispatch(
      'RasterPieces',
      _listWorkgroups,
      buffers: {
        'Tables': tables,
        'Geometry': _shared.geometry,
        'Drawables': drawables,
        'ClusterLists': lists,
        'Screen': screen,
        'ListCounts': counts,
        'Pieces': pieces!,
      },
      uniforms: {
        ...viewInfo,
        'GeometryPieces': vec4(
          displacementPixels,
          maxPieces.toDouble(),
          mode.toDouble(),
        ),
      },
    );
    // Splits the displaced triangles of an occlusion pass and draws their depth.
    void drawPieces(int round, Float32List occlusion) {
      if (pieces == null) return;
      pass.dispatch(
        'Split',
        _listWorkgroups,
        buffers: {...raster, 'ListCounts': counts, 'Pieces': pieces},
        uniforms: {
          ...viewInfo,
          'ClusterOcclusion': occlusion,
          'GeometrySplit': vec4(
            displacementPixels,
            maxPieces.toDouble(),
            round.toDouble(),
          ),
        },
      );
      copyCounts(hasFirstPieces: round == 0);
      rasterPieces(round);
    }

    // What the last frame did not hide, and then what this frame's depth so
    // far does not hide either.
    selectParts('Placements', before);
    selectClusters('Clusters', before);
    copyCounts(isFirstPass: true);
    rasterIds(5);
    drawLarge();
    rasterDepth(0, before);
    drawPieces(0, before);
    if (usesOcclusion) {
      // What this found too large for a lane also hides what is behind it, and
      // the depth so far hides much of that in turn.
      buildPyramid();
      drawLarge(now);
      buildPyramid();
      pass.dispatch(
        'Retest',
        _listWorkgroups,
        buffers: {
          'Tables': tables,
          'Drawables': drawables,
          'ClusterLists': lists,
          'Screen': screen,
          'Counters': counters,
        },
        uniforms: {...viewInfo, 'ClusterOcclusion': now},
      );
      selectParts('HeldPlacements', now);
      selectClusters('HeldClusters', now);
      copyCounts();
      rasterDepth(1, now);
      drawPieces(1, now);
    }
    // All depth comes before the first id, which goes to the triangle at it:
    // the large triangles and their tiles, then the ids of the small ones,
    // the large ones, and the tiles. The last mode clears which triangles won.
    copyCounts();
    rasterIds(0);
    drawLarge(now);
    rasterIds(1);
    rasterIds(2);
    rasterIds(8, 'RasterLarge');
    rasterIds(8, 'RasterLargeBricks', noOcclusion);
    rasterIds(4, 'RasterLarge');
    rasterIds(6);

    final hasDetail = scene.hasSurfaceDetail;
    final sways = _shared.sways && _shared.seconds != _shared.previousSeconds;
    _hasMotion = previousViewProjection != null && (_shared.hasMotion || sways);
    // The surface textures one after another: A and the motion in texels, and B
    // from a byte on.
    final firstMotion = hasDetail ? pixels * 2 : pixels;
    final firstB = (firstMotion + (_hasMotion ? pixels : 0)) * 16;
    final surface = buffer('surface', firstB + pixels * 4);
    final tileTexels = buffer('tileTexels', tiles * 16);
    pass
      ..dispatch(
        'Resolve',
        (width + 7) ~/ 8,
        workgroupsY: (height + 7) ~/ 8,
        buffers: {...raster, 'Instances': instances, 'Surface': surface},
        uniforms: {
          ...viewInfo,
          'GeometryResolve': Float32List(40)
            ..setAll(
              0,
              VirtualGeometryView.eyeRelativeInverse(
                view.viewProjection,
                view.eyeX,
                view.eyeY,
                view.eyeZ,
              ),
            )
            ..setAll(16, (previousViewProjection ?? Matrix4.zero()).storage)
            ..[32] = debugMode.toDouble()
            ..[33] = _hasMotion ? 1 : 0
            ..[34] = _shared.previousSeconds
            ..[35] = hasDetail ? 1 : 0
            ..[36] = displacementPixels,
        },
      )
      ..dispatch(
        'Tiles',
        (tiles + 63) ~/ 64,
        buffers: {'Counters': counters, 'TileTexels': tileTexels},
        uniforms: {'GeometryTiles': vec4(tiles.toDouble())},
      );
    if (usesOcclusion) buildPyramid();
    pass.end();
    _lastViewProjection = Float64List.fromList(view.viewProjection);
    _lastWidth = width;
    _lastHeight = height;

    _surfaceA = _copied(
      commandBuffer,
      surface,
      _surfaceA,
      width,
      firstMotion ~/ width,
    );
    _surfaceB = _copied(
      commandBuffer,
      surface,
      _surfaceB,
      width,
      height,
      offset: firstB,
      format: gpu.PixelFormat.r8g8b8a8UNormInt,
    );
    if (_hasMotion) {
      _motion = _copied(
        commandBuffer,
        surface,
        _motion,
        width,
        height,
        offset: firstMotion * 16,
      );
    }
    _tileMask = _copied(commandBuffer, tileTexels, _tileMask, _tilesX, _tilesY);
  }

  static gpu.Texture _copied(
    gpu.CommandBuffer commandBuffer,
    StorageBuffer source,
    gpu.Texture? current,
    int width,
    int height, {
    int offset = 0,
    gpu.PixelFormat format = gpu.PixelFormat.r32g32b32a32Float,
  }) {
    final fits = current?.width == width && current?.height == height;
    final texture = fits
        ? current!
        : gpu.gpuContext.createTexture(
            gpu.StorageMode.devicePrivate,
            width,
            height,
            format: format,
            enableRenderTargetUsage: true,
          );
    final texel = format == gpu.PixelFormat.r8g8b8a8UNormInt ? 4 : 16;
    final repeats = debugVirtualGeometryRepeats['SurfaceCopy'] ?? 1;
    for (var i = 0; i < repeats; i++) {
      commandBuffer.copyBufferToTexture(
        source.asBufferView(
          offsetInBytes: offset,
          lengthInBytes: width * height * texel,
        ),
        gpu.TextureRegion(texture),
      );
    }
    return texture;
  }

  static const int _readWidth = 4096;

  // One word to a texel, in full rows and then what is left of the last.
  // TODO(flutter-gpu-buffer-readback): read the buffer itself once every
  // backend can.
  static Future<Uint8List> _read(
    StorageBuffer buffer,
    int bytes, {
    int offset = 0,
  }) async {
    final words = bytes ~/ 4;
    final rows = words ~/ _readWidth, rest = words % _readWidth;
    final texture = gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      rows == 0 ? rest : _readWidth,
      rows + (rest == 0 ? 0 : 1),
      format: gpu.PixelFormat.r8g8b8a8UNormInt,
      enableRenderTargetUsage: true,
    );
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    if (rows > 0) {
      commandBuffer.copyBufferToTexture(
        buffer.asBufferView(
          offsetInBytes: offset,
          lengthInBytes: rows * _readWidth * 4,
        ),
        gpu.TextureRegion(texture, width: _readWidth, height: rows),
      );
    }
    if (rest > 0) {
      commandBuffer.copyBufferToTexture(
        buffer.asBufferView(
          offsetInBytes: offset + rows * _readWidth * 4,
          lengthInBytes: rest * 4,
        ),
        gpu.TextureRegion(texture, y: rows, width: rest, height: 1),
      );
    }
    rendererSubmissions.submit(commandBuffer);
    final data = await gpu.readTextureAsync(texture);
    return Uint8List.sublistView(data, 0, bytes);
  }

  /// The counters of the last frame, once the GPU has finished it.
  Future<VirtualGeometryCounters> readCounters() =>
      VirtualGeometryCounters.read(_counters!);

  /// The lists of the last frame, for tests.
  Future<
    ({
      VirtualGeometryCounters counters,
      Float32List drawables,
      Float32List software,
      Float32List hardware,
      Float32List depth,
      Uint32List ids,
    })
  >
  debugRead() async {
    final counters = await readCounters();
    Future<Uint8List> read(
      StorageBuffer buffer,
      int bytes, {
      int offset = 0,
    }) async => bytes == 0
        ? Uint8List(0)
        : Uint8List.fromList(await _read(buffer, bytes, offset: offset));
    final pixels = _lastWidth * _lastHeight * 4;
    return (
      counters: counters,
      drawables: Float32List.sublistView(
        await read(_drawables!, counters.drawables * drawableBytes),
      ),
      software: Float32List.sublistView(
        await read(_lists!, counters.softwareClusters * 16),
      ),
      hardware: Float32List.sublistView(
        await read(
          _lists!,
          counters.hardwareClusters * 16,
          offset: maxSoftwareClusters * 16,
        ),
      ),
      depth: Float32List.sublistView(
        await read(_screen!, pixels, offset: _firstDepth * 4),
      ),
      ids: Uint32List.sublistView(
        await read(_screen!, pixels, offset: _firstDepth * 4 + pixels),
      ),
    );
  }

  void dispose() => _kernels.dispose();
}
