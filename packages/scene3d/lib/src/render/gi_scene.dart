import 'dart:async';
import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene3d/src/geometry/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/global_illumination.dart';
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/material/physically_based_material.dart';
import 'package:scene3d/src/material/unlit_material.dart';
import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:scene3d/src/render/gi_piece_tree.dart';
import 'package:scene3d/src/render/gi_tree_codec.dart';
import 'package:scene3d/src/render/punctual_lights.dart';
import 'package:scene3d/src/render/range_buffer.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';
import 'package:vector_math/vector_math.dart';

/// Floats per instance record: the world-to-object rows, then the bottom
/// level's first node and triangle, the material, and one more than the node of
/// that level to start at, negative when mirrored.
const int kGiInstanceStride = 16;

/// Floats per material record: albedo with 1 in w when double-sided,
/// emission, then the albedo and emission tiles (-1 for none).
const int kGiMaterialStride = 12;

/// Floats per light record, the lit shader's first four parameter texels.
const int kGiLightStride = 16;

/// Whether traced global illumination builds bottom levels on another isolate. Tests
/// that need the scene on the first frame turn it off.
@visibleForTesting
bool giBuildOnIsolate = true;

/// Frames an item stands still before its mesh is cut into pieces.
@visibleForTesting
int giSettleFrames = 60;

/// The size of those pieces, in world units.
@visibleForTesting
double giPieceSize = 12.0;

/// The scene as traced global illumination sees it: packed bottom levels, and
/// per-frame instances, materials, and lights.
///
/// Each distinct mesh gets one bottom level in object space, built on another
/// isolate, shared by every instance of it. Skinned meshes get a copy each,
/// which [GiSkinnedRegion] rebuilds from their compute-skinned vertices and
/// refits every frame.
class GiScene {
  final Map<Geometry, _BlasEntry> _blases = Map.identity();

  final RangeBuffer _nodes = RangeBuffer(kGiBvhNodeStride * 4);
  final RangeBuffer _triangles = RangeBuffer(kGiTriangleStride * 4);
  final RangeBuffer _corners = RangeBuffer(4);
  final RangeBuffer _refitOrder = RangeBuffer(4);

  /// The packed bottom levels.
  gpu.DeviceBuffer get blasNodes => _nodes.buffer;
  gpu.DeviceBuffer get blasTriangles => _triangles.buffer;
  gpu.DeviceBuffer get corners => _corners.buffer;
  gpu.DeviceBuffer get refitOrder => _refitOrder.buffer;

  // Meshes that wait for a turn to be built, and how many are being built.
  static const int _buildsAtOnce = 4;
  final Queue<(Geometry, _BlasEntry)> _waiting = Queue();
  TracedMeshStore? _store;
  int _building = 0;
  int _frame = 0;

  // Built, but not in the scene yet. Every mesh that enters has the top level
  // joined again, so while more are built they enter together.
  final List<(Geometry, _BlasEntry, GiBlas)> _built = [];
  final Stopwatch _sinceEntered = Stopwatch()..start();
  static const Duration _enterEvery = Duration(milliseconds: 500);

  /// Whether a mesh of the scene still waits for its bottom level.
  bool get isBuilding => _blases.values.any((entry) => entry.blas == null);

  final Map<RenderItem, GiSkinnedRegion> _skinnedRegions = Map.identity();
  final Map<RenderItem, _InstanceGroup> _groups = Map.identity();
  _JoinedGroups? _joined;
  List<Material> _materials = const [];

  // Items that stood still for a while share one tree over their meshes' pieces.
  // Sorting it takes a while, so it waits until no more items come or go.
  _SettledGroups? _settled;
  int _settledFrame = 0;
  // A sorted tree that waits to replace it, and whether one is being sorted.
  ({List<_InstanceGroup> groups, GiBvhNodes tree})? _sorted;
  bool _isSorting = false;
  List<(RenderItem, _BlasEntry)> _lastStatics = const [];
  List<_InstanceGroup> _lastGroups = const [];

  // What the joined groups are written to.
  final GiFloatRoom _nodeRoom = GiFloatRoom(), _instanceRoom = GiFloatRoom();
  int _lastChange = 0;
  static const int _settleAtMost = 600;

  /// Material texture tiles, keyed by texture.
  final GiMaterialAtlas atlas = GiMaterialAtlas();

  /// The most recent build, for tests.
  @visibleForTesting
  static Duration debugLastBuild = Duration.zero;

  /// What the most recent frame traced, for tests.
  @visibleForTesting
  static ({int bounded, int skinned, int materials, int textures})?
  debugLastFrame;

  /// Gathers this frame's instances, building bottom levels for meshes seen
  /// for the first time and uploading those that got ready.
  ///
  /// [store] keeps their trees for a later run.
  GiSceneFrame prepare(
    RenderScene scene, {
    double emissiveBoost = 1.0,
    TracedMeshStore? store,
  }) {
    atlas.reset();
    _frame++;
    _store = store;
    _enterBuilt();
    final statics = <(RenderItem, _BlasEntry)>[];
    final skinned = <(RenderItem, _BlasEntry)>[];
    for (final item in scene.items) {
      final geometry = item.geometry;
      if (!item.visible ||
          !item.primitiveVisible ||
          !item.contributesToGlobalIllumination ||
          !geometry.isReadable ||
          geometry.primitiveType != gpu.PrimitiveType.triangle ||
          item.material.drawsNothing) {
        continue;
      }
      // TODO(gi-trace-dynamic): morph targets are left out. Rebuild their
      // triangles from a compute-morphed stream as skinned meshes do.
      if (item.morphWeights != null) continue;
      final isSkinned = item.jointsTexture != null;
      // A skinned mesh is traced only from its compute-skinned vertices.
      // TODO(gi-trace-dynamic): skin on the CPU where compute skinning is off.
      if (isSkinned &&
          (item.preSkinnedVertices == null ||
              !identical(item.preSkinnedSource, geometry))) {
        continue;
      }
      // Most stand where they did, and there are thousands.
      final last = !isSkinned && statics.length < _lastStatics.length
          ? _lastStatics[statics.length]
          : null;
      final entry = _entryFor(geometry, last?.$2);
      if (entry == null) continue;
      (isSkinned ? skinned : statics).add(
        last != null && identical(last.$1, item) && identical(last.$2, entry)
            ? last
            : (item, entry),
      );
    }
    _lastStatics = statics;
    _place(statics, skinned);

    final materials = _GiMaterialTable(atlas, emissiveBoost);
    // Those of the last frame keep their order, so the records that name them
    // do not change when an item comes or goes.
    final used = Set<Material>.identity();
    for (var i = 0; i < statics.length; i++) {
      used.add(statics[i].$1.material);
    }
    for (var i = 0; i < skinned.length; i++) {
      used.add(skinned[i].$1.material);
    }
    for (final material in _materials) {
      if (used.contains(material)) materials.indexOf(material);
    }
    final groups = <_InstanceGroup>[];
    for (final (item, entry) in statics) {
      if (item.instanceTransforms?.isEmpty ?? false) continue;
      final material = materials.indexOf(item.material);
      final last = groups.length < _lastGroups.length
          ? _lastGroups[groups.length]
          : null;
      groups.add(_groupFor(item, entry, material, last));
    }
    _lastGroups = groups;
    _dropUnusedGroups(statics);
    final bounded = _joinGroups(groups);

    final skinnedRegions = [
      for (final (item, _) in skinned) _skinnedRegions[item]!,
    ];
    final instanceCount = bounded.count + skinned.length;
    var instances = bounded.instances;
    if (skinned.isNotEmpty) {
      instances = Float32List(instanceCount * kGiInstanceStride)
        ..setRange(0, bounded.count * kGiInstanceStride, bounded.instances);
    }
    for (var i = 0; i < skinned.length; i++) {
      final region = skinnedRegions[i];
      // Skinned vertices are already in world space.
      _writeInstance(
        instances,
        bounded.count + i,
        worldToObject: Matrix4.identity(),
        nodeBase: region.nodeBase,
        triangleBase: region.triangleBase,
        material: materials.indexOf(skinned[i].$1.material),
        mirror: 1.0,
      );
    }

    // Every instance with an emissive material, for kernels that aim at
    // their triangles.
    final emissive = <double>[];
    var emissiveTriangles = 0;
    void addEmissive(
      int Function(int) instanceAt,
      int material,
      int triangles,
      int count,
    ) {
      if (triangles == 0 || !materials.isEmissive(material)) return;
      for (var i = 0; i < count; i++) {
        emissive.addAll([
          instanceAt(i).toDouble(),
          emissiveTriangles.toDouble(),
          triangles.toDouble(),
          0,
        ]);
        emissiveTriangles += triangles;
      }
    }

    // Apart, since the loop below makes a closure for each.
    final lit = [
      for (final group in groups)
        if (materials.isEmissive(group.material)) group,
    ];
    for (final group in lit) {
      addEmissive(
        (i) => bounded.recordOf(group, i),
        group.material,
        group.entry.blas!.triangleCount,
        group.count,
      );
    }
    for (var i = 0; i < skinned.length; i++) {
      addEmissive(
        (_) => bounded.count + i,
        materials.indexOf(skinned[i].$1.material),
        skinnedRegions[i].triangleCount,
        1,
      );
    }

    _materials = materials.all;
    debugLastFrame = (
      bounded: bounded.count,
      skinned: skinned.length,
      materials: materials.count,
      textures: atlas.textureCount,
    );
    return GiSceneFrame(
      tlasNodes: bounded.count == 0
          ? Float32List(kGiBvhNodeStride)
          : bounded.nodes,
      tlasNodeCount: bounded.nodes.length ~/ kGiBvhNodeStride,
      instances: instances,
      boundedCount: bounded.count,
      instanceCount: instanceCount,
      materials: materials.finish(),
      emissive: Float32List.fromList(emissive),
      emissiveTriangles: emissiveTriangles,
      skinned: [
        for (var i = 0; i < skinned.length; i++)
          (skinned[i].$1.preSkinnedVertices!, skinnedRegions[i]),
      ],
    );
  }

  // The item's instances, kept from the last frame while they stand still.
  _InstanceGroup _groupFor(
    RenderItem item,
    _BlasEntry entry,
    int material,
    _InstanceGroup? last,
  ) {
    var group = last != null && identical(last.item, item)
        ? last
        : _groups[item];
    if (group == null || !group.holds(item, entry)) {
      group = _groups[item] = _InstanceGroup(item, entry, _frame);
    }
    if (group.address(entry.nodeBase!, entry.triangleBase!, material)) {
      if (group.settledAt != null) _settled!.address(group);
      _joined = null;
    }
    group.lastFrame = _frame;
    return group;
  }

  void _dropUnusedGroups(List<(RenderItem, _BlasEntry)> statics) {
    if (_groups.length <= statics.length) return;
    final live = Set<RenderItem>.identity()
      ..addAll([for (final (item, _) in statics) item]);
    _groups.removeWhere((item, _) => !live.contains(item));
  }

  // Sorts [groups] under one tree, which the scene traces from the frame after
  // it is done. Those that leave until then are taken out of it.
  void _settle(List<_InstanceGroup> groups) {
    final boxes = GiPieceTree.boxesOf([
      for (final group in groups) ...group.pieces,
    ]);
    if (!giBuildOnIsolate) {
      _joined = null;
      _settled = _SettledGroups(groups, GiPieceTree.sort(boxes));
      return;
    }
    unawaited(_sort(groups, boxes));
  }

  Future<void> _sort(List<_InstanceGroup> groups, Float32List boxes) async {
    _isSorting = true;
    try {
      final tree = await compute(
        GiPieceTree.sort,
        boxes,
        debugLabel: 'gi settled tree',
      );
      _sorted = (groups: groups, tree: tree);
    } catch (error, stack) {
      // The tree there was still holds, with the groups that came since loose.
      reportEngineError(
        error,
        stack,
        context: 'while sorting the traced scene',
      );
    } finally {
      _isSorting = false;
    }
  }

  // One tree and one instance list over every group.
  _JoinedGroups _joinGroups(List<_InstanceGroup> groups) {
    if (_sorted case final sorted?) {
      _sorted = null;
      _joined = null;
      _settled = _SettledGroups(sorted.groups, sorted.tree);
    }
    if (_settled?.dropMissing(_frame) ?? false) {
      _lastChange = _frame;
      _joined = null;
    }
    var canSettle = _settled?.hasGaps ?? false;
    final loose = <_InstanceGroup>[];
    for (final group in groups) {
      if (group.settledAt != null) continue;
      loose.add(group);
      if (group.count > _InstanceGroup.mostToSettle) continue;
      canSettle = true;
      _lastChange = math.max(_lastChange, group.firstFrame);
    }
    if (canSettle &&
        !_isSorting &&
        (_frame - _lastChange >= giSettleFrames ||
            _frame - _settledFrame >= _settleAtMost)) {
      _settledFrame = _frame;
      _settle([
        for (final group in groups)
          if (group.count <= _InstanceGroup.mostToSettle &&
              _frame - group.firstFrame >= giSettleFrames)
            group,
      ]);
      loose.removeWhere((group) => group.settledAt != null);
    }

    // Items change places in the scene's list, which changes nothing here.
    final last = _joined;
    if (last != null &&
        last.looseCount == loose.length &&
        loose.every((group) => identical(group.joined, last))) {
      return last;
    }
    final settled = _settled;
    final hasSettled = settled != null && settled.tree.length > 0;
    final tree = joinGiBvhs([
      if (hasSettled) settled.tree.tree,
      for (final group in loose) group.tree,
    ], room: _nodeRoom);
    var count = hasSettled ? settled.tree.length : 0;
    for (final group in loose) {
      count += group.count;
    }
    final length = math.max(1, count) * kGiInstanceStride;
    final instances = _instanceRoom.atLeast(length);
    if (count == 0) instances.fillRange(0, length, 0.0);
    var next = 0;
    var settledBase = 0;
    if (hasSettled) {
      settledBase = tree.primitiveBases[next++];
      instances.setAll(settledBase * kGiInstanceStride, settled.records);
    }
    final joined = _joined = _JoinedGroups(
      tree.nodes,
      Float32List.sublistView(instances, 0, length),
      count,
      settled,
      settledBase,
      loose.length,
    );
    for (final group in loose) {
      group
        ..joined = joined
        ..base = tree.primitiveBases[next++];
      instances.setAll(group.base * kGiInstanceStride, group.instances);
    }
    return joined;
  }

  /// Packs the scene's punctual lights other than [primary] as the lit
  /// shader does, keeping each light's first four texels.
  static (Float32List, int) packLights(RenderScene scene) {
    final (params, count) = PunctualLightBuffer.packLights(
      directionals: scene.directionalLights,
      primaryDirectional: scene.primaryDirectionalLight,
      points: scene.pointLights,
      spots: scene.spotLights,
    );
    final lights = Float32List(math.max(1, count) * kGiLightStride);
    for (var i = 0; i < count; i++) {
      lights.setRange(
        i * kGiLightStride,
        (i + 1) * kGiLightStride,
        params,
        i * (params.length ~/ count),
      );
    }
    return (lights, count);
  }

  // [last] is what the last frame had in its place, which mostly is the same
  // and spares a lookup.
  _BlasEntry? _entryFor(Geometry geometry, _BlasEntry? last) {
    final version = geometry.localBoundsVersion;
    var entry = last != null && identical(last.geometry, geometry)
        ? last
        : _blases[geometry];
    final error = geometry is VirtualGeometry ? geometry.tracedError : null;
    if (entry == null ||
        entry.version != version ||
        entry.tracedError != error) {
      if (entry != null) _unplace(entry);
      entry = _blases[geometry] = _BlasEntry(geometry, version, error);
      if (giBuildOnIsolate) {
        _waiting.add((geometry, entry));
        _buildNext();
      } else {
        final watch = Stopwatch()..start();
        entry.blas = buildGiBlas(_inputOf(geometry));
        debugLastBuild = watch.elapsed;
      }
    }
    entry.lastFrame = _frame;
    return entry.blas == null ? null : entry;
  }

  static GiBlasInput _inputOf(Geometry geometry) {
    final mesh = geometry is VirtualGeometry
        ? geometry.extractTracedMeshData()
        : geometry.extractMeshData();
    final indices = mesh.indices;
    return GiBlasInput(
      positions: mesh.positions,
      uvs: mesh.texCoords,
      indices: indices == null
          ? null
          : (indices is Int32List ? indices : Int32List.fromList(indices)),
    );
  }

  void _enterBuilt() {
    if (_built.isEmpty) return;
    if (_building > 0 && _sinceEntered.elapsed < _enterEvery) return;
    for (final (geometry, entry, blas) in _built) {
      if (identical(_blases[geometry], entry)) entry.blas = blas;
    }
    _built.clear();
    _sinceEntered.reset();
  }

  void _buildNext() {
    while (_building < _buildsAtOnce && _waiting.isNotEmpty) {
      final (geometry, entry) = _waiting.removeFirst();
      if (!identical(_blases[geometry], entry)) continue;
      _building++;
      unawaited(_build(geometry, entry));
    }
  }

  Future<void> _build(Geometry geometry, _BlasEntry entry) async {
    try {
      final watch = Stopwatch()..start();
      final blas = await compute(buildStoredGiBlas, (
        _inputOf(geometry),
        _store,
      ), debugLabel: 'gi bottom level');
      debugLastBuild = watch.elapsed;
      _built.add((geometry, entry, blas));
    } catch (error, stack) {
      reportEngineError(
        error,
        stack,
        context: 'while building a traced GI mesh',
      );
    } finally {
      _building--;
      _buildNext();
    }
  }

  // Uploads the bottom levels that got ready, with a copy per skinned item, and
  // drops those of meshes that left the scene.
  void _place(
    List<(RenderItem, _BlasEntry)> statics,
    List<(RenderItem, _BlasEntry)> skinned,
  ) {
    for (final buffer in [_nodes, _triangles, _corners, _refitOrder]) {
      buffer.beginFrame();
    }
    _blases.removeWhere((_, entry) {
      if (entry.lastFrame == _frame) return false;
      _unplace(entry);
      return true;
    });
    if (_skinnedRegions.isNotEmpty) {
      final live = Map<RenderItem, _BlasEntry>.identity()
        ..addEntries([
          for (final (item, entry) in skinned) MapEntry(item, entry),
        ]);
      _skinnedRegions.removeWhere((item, region) {
        if (identical(live[item]?.blas, region.blas)) return false;
        _nodes.remove(region.nodeBase);
        _triangles.remove(region.triangleBase);
        _corners.remove(region.cornerBase);
        _refitOrder.remove(region.orderBase);
        return true;
      });
    }
    for (final (_, entry) in statics) {
      if (entry.nodeBase != null) continue;
      entry
        ..nodeBase = _nodes.add(entry.blas!.nodes)
        ..triangleBase = _triangles.add(entry.blas!.triangles);
    }
    for (final (item, entry) in skinned) {
      _skinnedRegions.putIfAbsent(item, () {
        final blas = entry.blas!;
        return GiSkinnedRegion(
          blas: blas,
          nodeBase: _nodes.add(blas.nodes),
          triangleBase: _triangles.add(blas.triangles),
          cornerBase: _corners.add(blas.corners),
          orderBase: _refitOrder.add(blas.refitOrder),
        );
      });
    }
  }

  void _unplace(_BlasEntry entry) {
    final nodeBase = entry.nodeBase, triangleBase = entry.triangleBase;
    if (nodeBase == null || triangleBase == null) return;
    _nodes.remove(nodeBase);
    _triangles.remove(triangleBase);
    entry
      ..nodeBase = null
      ..triangleBase = null;
  }
}

/// One skinned item's copy of its bottom level in the packed buffers.
class GiSkinnedRegion {
  GiSkinnedRegion({
    required this.blas,
    required this.nodeBase,
    required this.triangleBase,
    required this.cornerBase,
    required this.orderBase,
  });

  /// What it is a copy of.
  final GiBlas blas;
  final int nodeBase;
  final int triangleBase;
  final int cornerBase;
  final int orderBase;

  int get triangleCount => blas.triangleCount;

  /// Where each depth group starts in the refit order, deepest first.
  Int32List get levelStarts => blas.levelStarts;
}

/// One frame of the traced scene, ready to upload.
class GiSceneFrame {
  GiSceneFrame({
    required this.tlasNodes,
    required this.tlasNodeCount,
    required this.instances,
    required this.boundedCount,
    required this.instanceCount,
    required this.materials,
    required this.emissive,
    required this.emissiveTriangles,
    required this.skinned,
  });

  final Float32List tlasNodes;
  final int tlasNodeCount;

  /// Bounded instances in top-level leaf order, then skinned ones.
  final Float32List instances;
  final int boundedCount;
  final int instanceCount;
  final Float32List materials;

  /// A row per instance with an emissive material: the instance, the emissive
  /// triangles before it, and its own.
  final Float32List emissive;
  final int emissiveTriangles;

  /// Each skinned instance's skinned vertices and packed region.
  final List<(gpu.BufferView, GiSkinnedRegion)> skinned;
}

class _BlasEntry {
  _BlasEntry(this.geometry, this.version, this.tracedError);
  final Geometry geometry;
  final int version;
  final double? tracedError;

  GiBlas? get blas => _blas;
  GiBlas? _blas;
  set blas(GiBlas? value) => _blas = value?.offHeap();

  /// The last frame whose scene had the mesh.
  int lastFrame = 0;

  /// Where [blas] is in the packed buffers, once it is.
  int? nodeBase;
  int? triangleBase;
}

// Every instance of one static item: a tree over their world-space boxes, and
// their records in its leaf order.
class _InstanceGroup {
  factory _InstanceGroup(RenderItem item, _BlasEntry entry, int frame) {
    final transforms = item.instanceTransforms;
    final worlds = transforms == null
        ? [item.worldTransform]
        : [
            for (final local in transforms)
              item.worldTransform.multiplied(local),
          ];
    // The mesh's box, carried to world space by its eight corners.
    final root = entry.blas!.nodes;
    final low = Vector3(root[0], root[1], root[2]);
    final high = Vector3(root[4], root[5], root[6]);
    final boxes = Float32List(worlds.length * 6);
    for (var i = 0; i < worlds.length; i++) {
      final box = Aabb3.minMax(low, high)..transform(worlds[i]);
      boxes
        ..setAll(i * 6, box.min.storage)
        ..setAll(i * 6 + 3, box.max.storage);
    }
    final tree = GiBvhNodes.build(boxes, maxLeaf: 2);
    final instances = Float32List(worlds.length * kGiInstanceStride);
    for (var i = 0; i < worlds.length; i++) {
      final world = worlds[tree.order[i]];
      _writeInstance(
        instances,
        i,
        worldToObject: Matrix4.inverted(world),
        nodeBase: 0,
        triangleBase: 0,
        material: 0,
        mirror: world.determinant() < 0 ? -1.0 : 1.0,
      );
    }
    return _InstanceGroup._(
      item,
      entry,
      item.worldTransform.clone(),
      transforms,
      item.instanceRevision,
      tree,
      instances,
      worlds,
      frame,
    );
  }

  _InstanceGroup._(
    this.item,
    this.entry,
    this._world,
    this._transforms,
    this._revision,
    this.tree,
    this.instances,
    this._worlds,
    this.firstFrame,
  ) : _transformRevision = item.transformRevision;

  int _transformRevision;

  /// The most instances that are worth cutting into pieces. Many copies of one
  /// mesh are small and spread out already.
  static const int mostToSettle = 4;

  final RenderItem item;
  final _BlasEntry entry;
  final Matrix4 _world;
  final List<Matrix4>? _transforms;
  final int _revision;
  final GiBvhNodes tree;
  final Float32List instances;
  int _nodeBase = 0;
  int _triangleBase = 0;
  int material = 0;

  final List<Matrix4> _worlds;

  /// The frame it came to stand here, and the last that had it.
  final int firstFrame;
  int lastFrame = 0;

  /// Its place among the settled groups, or null.
  int? settledAt;

  /// Its first record in [joined], unless it is settled.
  _JoinedGroups? joined;
  int base = 0;

  int get count => tree.order.length;

  /// The pieces of each instance, in the order of [instances].
  late final List<GiPieces> pieces = [
    for (final at in tree.order)
      GiPieces.cut(entry.blas!.nodes, _worlds[at], size: giPieceSize),
  ];

  // Whether [item] still stands where this was built.
  bool holds(RenderItem item, _BlasEntry entry) =>
      identical(entry, this.entry) &&
      identical(item.instanceTransforms, _transforms) &&
      item.instanceRevision == _revision &&
      (item.instanceTransforms?.length ?? 1) == count &&
      _stands(item);

  // Written again is not moved.
  bool _stands(RenderItem item) {
    if (item.transformRevision == _transformRevision) return true;
    if (item.worldTransform != _world) return false;
    _transformRevision = item.transformRevision;
    return true;
  }

  // Points the records at the packed mesh and the material, and returns
  // whether that changed them.
  bool address(int nodeBase, int triangleBase, int material) {
    if (nodeBase == _nodeBase &&
        triangleBase == _triangleBase &&
        material == this.material) {
      return false;
    }
    _nodeBase = nodeBase;
    _triangleBase = triangleBase;
    this.material = material;
    for (var at = 0; at < instances.length; at += kGiInstanceStride) {
      instances
        ..[at + 12] = nodeBase.toDouble()
        ..[at + 13] = triangleBase.toDouble()
        ..[at + 14] = material.toDouble();
    }
    return true;
  }
}

// The groups that stand still, under one tree over the pieces of their meshes,
// with a record for every piece.
class _SettledGroups {
  _SettledGroups(List<_InstanceGroup> groups, GiBvhNodes sorted)
    : _groups = List.of(groups),
      tree = GiPieceTree.sorted([
        for (final group in groups) ...group.pieces,
      ], sorted) {
    var mesh = 0;
    for (final (i, group) in groups.indexed) {
      group
        ..settledAt = i
        ..joined = null;
      _firstMeshes.add(mesh);
      mesh += group.count;
      address(group);
    }
  }

  final List<_InstanceGroup?> _groups;
  final GiPieceTree tree;
  final List<int> _firstMeshes = [];
  late final Float32List records = Float32List(tree.length * kGiInstanceStride);

  /// Whether a group left since the tree was sorted.
  bool hasGaps = false;

  /// The record of the first piece of instance [i] of [group].
  int recordOf(_InstanceGroup group, int i) =>
      tree.slotOf(_firstMeshes[group.settledAt!] + i, 0);

  /// Writes the records of [group].
  void address(_InstanceGroup group) {
    final first = _firstMeshes[group.settledAt!];
    for (final (i, pieces) in group.pieces.indexed) {
      final from = i * kGiInstanceStride;
      final mirror = group.instances[from + 15];
      for (var p = 0; p < pieces.length; p++) {
        final to = tree.slotOf(first + i, p) * kGiInstanceStride;
        records
          ..setRange(to, to + kGiInstanceStride, group.instances, from)
          ..[to + 15] = mirror * (1 + pieces.roots[p]);
      }
    }
  }

  /// Takes out the groups that [frame] did not have. Returns whether any.
  bool dropMissing(int frame) {
    var dropped = false;
    for (final (i, group) in _groups.indexed) {
      if (group == null || group.lastFrame == frame) continue;
      for (var k = 0; k < group.count; k++) {
        tree.remove(_firstMeshes[i] + k);
      }
      group.settledAt = null;
      _groups[i] = null;
      dropped = true;
    }
    hasGaps = hasGaps || dropped;
    return dropped;
  }
}

// Every group under one tree.
class _JoinedGroups {
  _JoinedGroups(
    this.nodes,
    this.instances,
    this.count,
    this._settled,
    this._settledBase,
    this.looseCount,
  );

  final Float32List nodes;
  final Float32List instances;
  final int count;
  final _SettledGroups? _settled;
  final int _settledBase;

  /// How many groups are not settled.
  final int looseCount;

  /// A record that places instance [i] of [group].
  int recordOf(_InstanceGroup group, int i) => group.settledAt == null
      ? group.base + i
      : _settledBase + _settled!.recordOf(group, i);
}

void _writeInstance(
  Float32List out,
  int index, {
  required Matrix4 worldToObject,
  required int nodeBase,
  required int triangleBase,
  required int material,
  required double mirror,
}) {
  final offset = index * kGiInstanceStride;
  final m = worldToObject.storage;
  for (var row = 0; row < 3; row++) {
    out
      ..[offset + row * 4] = m[row]
      ..[offset + row * 4 + 1] = m[4 + row]
      ..[offset + row * 4 + 2] = m[8 + row]
      ..[offset + row * 4 + 3] = m[12 + row];
  }
  out
    ..[offset + 12] = nodeBase.toDouble()
    ..[offset + 13] = triangleBase.toDouble()
    ..[offset + 14] = material.toDouble()
    ..[offset + 15] = mirror;
}

// This frame's materials, deduplicated by instance.
class _GiMaterialTable {
  _GiMaterialTable(this.atlas, this.emissiveBoost);

  final GiMaterialAtlas atlas;
  final double emissiveBoost;
  final Map<Material, int> _indices = Map.identity();
  final List<double> _data = [];

  int indexOf(Material material) => _indices[material] ?? _add(material);

  int _add(Material material) {
    _data.addAll(_entry(material));
    return _indices[material] = _indices.length;
  }

  int get count => _indices.length;

  List<Material> get all => _indices.keys.toList();

  bool isEmissive(int index) {
    final row = index * kGiMaterialStride + 4;
    return _data[row] > 0 || _data[row + 1] > 0 || _data[row + 2] > 0;
  }

  Float32List finish() => _data.isEmpty
      ? Float32List(kGiMaterialStride)
      : Float32List.fromList(_data);

  List<double> _entry(Material material) {
    final entry = _ownEntry(material);
    final color = material.globalIlluminationColor;
    if (color != null) {
      final (x, y) = atlas.tileFor(
        material.globalIlluminationTexture?.sampledTexture,
      );
      entry
        ..setRange(0, 3, [color.x, color.y, color.z])
        ..setRange(8, 10, [x, y]);
    }
    return entry;
  }

  List<double> _ownEntry(Material material) {
    final sides = material.doubleSided ? 1.0 : 0.0;
    switch (material) {
      case PhysicallyBasedMaterial m:
        final metalness = m.metallicFactor.clamp(0.0, 1.0);
        // A metalness texture scales the factor, which glTF leaves at 1 when
        // there is one, so its tile holds the diffuse color.
        final metalnessTexture = metalness > 0.0
            ? m.metallicRoughnessTexture?.sampledTexture
            : null;
        final diffuse = metalnessTexture == null ? 1.0 - metalness : 1.0;
        final base = m.baseColorFactor;
        final emissive = m.emissiveFactor;
        final (ax, ay) = atlas.tileFor(
          m.baseColorTexture?.sampledTexture,
          metalness: metalnessTexture,
          metallicFactor: metalness,
        );
        final (ex, ey) = atlas.tileFor(m.emissiveTexture?.sampledTexture);
        return [
          base.x * diffuse, base.y * diffuse, base.z * diffuse, sides, //
          emissive.x * m.emissiveStrength * emissiveBoost,
          emissive.y * m.emissiveStrength * emissiveBoost,
          emissive.z * m.emissiveStrength * emissiveBoost,
          0,
          ax, ay, ex, ey,
        ];
      case UnlitMaterial m:
        // An unlit surface shows its color whatever lights it, so to the
        // field it is an emitter.
        final base = m.baseColorFactor;
        final (ex, ey) = atlas.tileFor(m.baseColorTexture?.sampledTexture);
        return [
          0, 0, 0, sides, //
          base.x * emissiveBoost, base.y * emissiveBoost,
          base.z * emissiveBoost, 0,
          -1, -1, ex, ey,
        ];
      default:
        return [0.5, 0.5, 0.5, sides, 0, 0, 0, 0, -1, -1, -1, -1];
    }
  }
}

/// What a tile of the [GiMaterialAtlas] is drawn from: a color texture, white
/// when null, less the part a metalness texture's blue channel times a factor
/// makes metal.
typedef GiTileSource = ({
  gpu.Texture? color,
  gpu.Texture? metalness,
  double metallicFactor,
});

/// The traced feed's material texture atlas: each base color or emissive
/// texture filtered into a small tile, which the trace samples at a hit's
/// interpolated texture coordinate.
class GiMaterialAtlas {
  /// Tile edge in texels.
  static const int tileEdge = 32;

  /// Tiles per atlas row.
  static const int tilesPerRow = 16;

  /// The most tiles the atlas holds. Textures past it read as white.
  static const int maxTiles = 1024;

  final Map<GiTileSource, int> _tiles = {};
  final List<GiTileSource> _order = [];
  List<GiTileSource> _rendered = const [];
  gpu.Texture? texture;

  /// The tile [color] lands in, less what [metalness] makes metal, as its
  /// first texel, or (-1, -1) with neither texture.
  (double, double) tileFor(
    gpu.Texture? color, {
    gpu.Texture? metalness,
    double metallicFactor = 1.0,
  }) {
    if (color == null && metalness == null) return (-1, -1);
    final source = (
      color: color,
      metalness: metalness,
      // Without the texture the factor is not the tile's to apply.
      metallicFactor: metalness == null ? 0.0 : metallicFactor,
    );
    final tile = _tiles.putIfAbsent(source, () {
      _order.add(source);
      return _order.length - 1;
    });
    if (tile >= maxTiles) return (-1, -1);
    return (
      ((tile % tilesPerRow) * tileEdge).toDouble(),
      ((tile ~/ tilesPerRow) * tileEdge).toDouble(),
    );
  }

  /// The sources whose tiles changed since the last render, or null when
  /// none did. Clears textures no material used this frame.
  List<GiTileSource>? takeChanged() {
    final current = _order.take(maxTiles).toList();
    if (listEquals(current, _rendered) && texture != null) return null;
    _rendered = current;
    return current;
  }

  /// Forgets tile assignments, so the next frame's materials claim tiles
  /// from the start and textures no longer used fall out.
  void reset() {
    _tiles.clear();
    _order.clear();
  }

  int get textureCount => math.min(_order.length, maxTiles);

  int get width => tilesPerRow * tileEdge;
  int heightFor(int tiles) =>
      math.max(1, (tiles + tilesPerRow - 1) ~/ tilesPerRow) * tileEdge;
}
