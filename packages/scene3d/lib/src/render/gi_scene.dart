import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene3d/src/geometry/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/material/physically_based_material.dart';
import 'package:scene3d/src/material/unlit_material.dart';
import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:scene3d/src/render/punctual_lights.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';
import 'package:vector_math/vector_math.dart';

/// Floats per instance record: the world-to-object rows, then the bottom
/// level's first node and triangle, the material, and the mirror sign.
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

/// The scene as traced global illumination sees it: packed bottom levels, rebuilt when
/// the set of meshes changes, and per-frame instances, materials, and lights.
///
/// Each distinct mesh gets one bottom level in object space, built on another
/// isolate, shared by every instance of it. Skinned meshes get a copy each,
/// which [GiSkinnedRegion] rebuilds from their compute-skinned vertices and
/// refits every frame.
class GiScene {
  final Map<Geometry, _BlasEntry> _blases = Map.identity();

  /// Packed bottom levels, reuploaded when [_layoutKey] changes.
  gpu.DeviceBuffer? blasNodes;
  gpu.DeviceBuffer? blasTriangles;
  gpu.DeviceBuffer? corners;
  gpu.DeviceBuffer? refitOrder;
  List<Object> _layoutKey = const [];

  /// Whether a mesh of the scene still waits for its bottom level.
  bool get isBuilding => _blases.values.any((entry) => entry.blas == null);

  final Map<_BlasEntry, (int, int)> _staticOffsets = Map.identity();
  final Map<RenderItem, GiSkinnedRegion> _skinnedRegions = Map.identity();
  final Map<RenderItem, _InstanceGroup> _groups = Map.identity();
  _JoinedGroups? _joined;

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
  /// for the first time and repacking when the set of ready ones changed.
  GiSceneFrame prepare(RenderScene scene, {double emissiveBoost = 1.0}) {
    atlas.reset();
    final statics = <(RenderItem, _BlasEntry)>[];
    final skinned = <(RenderItem, _BlasEntry)>[];
    for (final item in scene.items) {
      final geometry = item.geometry;
      if (!item.visible ||
          !item.primitiveVisible ||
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
      final entry = _entryFor(geometry);
      if (entry == null) continue;
      (isSkinned ? skinned : statics).add((item, entry));
    }
    _repack(statics, skinned);

    final materials = _GiMaterialTable(atlas, emissiveBoost);
    final groups = [
      for (final (item, entry) in statics)
        if (item.instanceTransforms?.isNotEmpty ?? true)
          _groupFor(item, entry, materials.indexOf(item.material)),
    ];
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
    void addEmissive(int instance, int material, int triangles, int count) {
      if (triangles == 0 || !materials.isEmissive(material)) return;
      for (var i = 0; i < count; i++) {
        emissive.addAll([
          (instance + i).toDouble(),
          emissiveTriangles.toDouble(),
          triangles.toDouble(),
          0,
        ]);
        emissiveTriangles += triangles;
      }
    }

    for (var i = 0; i < groups.length; i++) {
      final group = groups[i];
      addEmissive(
        bounded.bases[i],
        group.material,
        group.entry.blas!.triangleCount,
        group.count,
      );
    }
    for (var i = 0; i < skinned.length; i++) {
      addEmissive(
        bounded.count + i,
        materials.indexOf(skinned[i].$1.material),
        skinnedRegions[i].triangleCount,
        1,
      );
    }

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
  _InstanceGroup _groupFor(RenderItem item, _BlasEntry entry, int material) {
    final (nodeBase, triangleBase) = _staticOffsets[entry]!;
    var group = _groups[item];
    if (group == null || !group.holds(item, entry)) {
      group = _groups[item] = _InstanceGroup(item, entry);
    }
    if (group.address(nodeBase, triangleBase, material)) _joined = null;
    return group;
  }

  void _dropUnusedGroups(List<(RenderItem, _BlasEntry)> statics) {
    if (_groups.length <= statics.length) return;
    final live = Set<RenderItem>.identity()
      ..addAll([for (final (item, _) in statics) item]);
    _groups.removeWhere((item, _) => !live.contains(item));
  }

  // One tree and one instance list over every group.
  _JoinedGroups _joinGroups(List<_InstanceGroup> groups) {
    final last = _joined;
    if (last != null && listEquals(last.groups, groups)) return last;
    final tree = joinGiBvhs([for (final group in groups) group.tree]);
    var count = 0;
    for (final group in groups) {
      count += group.count;
    }
    final instances = Float32List(math.max(1, count) * kGiInstanceStride);
    for (var i = 0; i < groups.length; i++) {
      instances.setAll(
        tree.primitiveBases[i] * kGiInstanceStride,
        groups[i].instances,
      );
    }
    return _joined = _JoinedGroups(
      groups,
      tree.nodes,
      tree.primitiveBases,
      instances,
      count,
    );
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

  _BlasEntry? _entryFor(Geometry geometry) {
    final version = geometry.localBoundsVersion;
    var entry = _blases[geometry];
    final error = geometry is VirtualGeometry ? geometry.tracedError : null;
    if (entry == null ||
        entry.version != version ||
        entry.tracedError != error) {
      entry = _BlasEntry(version, error);
      _blases[geometry] = entry;
      _build(geometry, entry);
    }
    return entry.blas == null ? null : entry;
  }

  void _build(Geometry geometry, _BlasEntry entry) {
    final mesh = geometry is VirtualGeometry
        ? geometry.extractTracedMeshData()
        : geometry.extractMeshData();
    final indices = mesh.indices;
    final input = GiBlasInput(
      positions: mesh.positions,
      uvs: mesh.texCoords,
      indices: indices == null
          ? null
          : (indices is Int32List ? indices : Int32List.fromList(indices)),
    );
    if (!giBuildOnIsolate) {
      final watch = Stopwatch()..start();
      entry.blas = buildGiBlas(input);
      debugLastBuild = watch.elapsed;
      return;
    }
    final watch = Stopwatch()..start();
    compute(buildGiBlas, input, debugLabel: 'gi bottom level').then(
      (blas) {
        debugLastBuild = watch.elapsed;
        if (identical(_blases[geometry], entry)) entry.blas = blas;
      },
      onError: (Object error, StackTrace stack) {
        reportEngineError(
          error,
          stack,
          context: 'while building a traced GI mesh',
        );
      },
    );
  }

  // Packs every ready static bottom level, then a copy per skinned item,
  // when the set of either changed since the last frame.
  void _repack(
    List<(RenderItem, _BlasEntry)> statics,
    List<(RenderItem, _BlasEntry)> skinned,
  ) {
    final uniqueStatics = <_BlasEntry>{
      for (final (_, entry) in statics) entry,
    }.toList();
    final key = <Object>[
      ...uniqueStatics,
      _separator,
      for (final (item, entry) in skinned) ...[item, entry],
    ];
    if (listEquals(key, _layoutKey) && blasNodes != null) return;
    _layoutKey = key;
    // Unreferenced meshes are dropped, so a removed mesh frees its tree.
    final live = <Geometry>{
      for (final (item, _) in statics) item.geometry,
      for (final (item, _) in skinned) item.geometry,
    };
    _blases.removeWhere(
      (geometry, entry) => !live.contains(geometry) && entry.blas != null,
    );

    var nodeCount = 0;
    var triangleCount = 0;
    var cornerCount = 0;
    var orderCount = 0;
    for (final entry in uniqueStatics) {
      nodeCount += entry.blas!.nodeCount;
      triangleCount += entry.blas!.triangleCount;
    }
    for (final (_, entry) in skinned) {
      nodeCount += entry.blas!.nodeCount;
      triangleCount += entry.blas!.triangleCount;
      cornerCount += entry.blas!.corners.length;
      orderCount += entry.blas!.refitOrder.length;
    }
    final nodes = Float32List(math.max(1, nodeCount) * kGiBvhNodeStride);
    final triangles = Float32List(
      math.max(1, triangleCount) * kGiTriangleStride,
    );
    final cornerData = Int32List(math.max(1, cornerCount));
    final orderData = Int32List(math.max(1, orderCount));

    var nodeBase = 0;
    var triangleBase = 0;
    _staticOffsets.clear();
    void place(GiBlas blas) {
      nodes.setAll(nodeBase * kGiBvhNodeStride, blas.nodes);
      triangles.setAll(triangleBase * kGiTriangleStride, blas.triangles);
    }

    for (final entry in uniqueStatics) {
      final blas = entry.blas!;
      place(blas);
      _staticOffsets[entry] = (nodeBase, triangleBase);
      nodeBase += blas.nodeCount;
      triangleBase += blas.triangleCount;
    }
    _skinnedRegions.clear();
    var cornerBase = 0;
    var orderBase = 0;
    for (final (item, entry) in skinned) {
      final blas = entry.blas!;
      place(blas);
      cornerData.setAll(cornerBase, blas.corners);
      orderData.setAll(orderBase, blas.refitOrder);
      _skinnedRegions[item] = GiSkinnedRegion(
        nodeBase: nodeBase,
        triangleBase: triangleBase,
        triangleCount: blas.triangleCount,
        cornerBase: cornerBase,
        orderBase: orderBase,
        levelStarts: blas.levelStarts,
      );
      nodeBase += blas.nodeCount;
      triangleBase += blas.triangleCount;
      cornerBase += blas.corners.length;
      orderBase += blas.refitOrder.length;
    }

    gpu.DeviceBuffer upload(TypedData data) =>
        gpu.gpuContext.createDeviceBufferWithCopy(ByteData.sublistView(data));
    blasNodes = upload(nodes);
    blasTriangles = upload(triangles);
    corners = upload(cornerData);
    refitOrder = upload(orderData);
  }

  static final Object _separator = Object();
}

/// One skinned item's copy of its bottom level in the packed buffers.
class GiSkinnedRegion {
  GiSkinnedRegion({
    required this.nodeBase,
    required this.triangleBase,
    required this.triangleCount,
    required this.cornerBase,
    required this.orderBase,
    required this.levelStarts,
  });

  final int nodeBase;
  final int triangleBase;
  final int triangleCount;
  final int cornerBase;
  final int orderBase;

  /// Where each depth group starts in the refit order, deepest first.
  final Int32List levelStarts;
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
  _BlasEntry(this.version, this.tracedError);
  final int version;
  final double? tracedError;
  GiBlas? blas;
}

// Every instance of one static item: a tree over their world-space boxes, and
// their records in its leaf order.
class _InstanceGroup {
  factory _InstanceGroup(RenderItem item, _BlasEntry entry) {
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
      entry,
      item.worldTransform.clone(),
      transforms,
      item.instanceRevision,
      tree,
      instances,
    );
  }

  _InstanceGroup._(
    this.entry,
    this._world,
    this._transforms,
    this._revision,
    this.tree,
    this.instances,
  );

  final _BlasEntry entry;
  final Matrix4 _world;
  final List<Matrix4>? _transforms;
  final int _revision;
  final GiBvhNodes tree;
  final Float32List instances;
  int _nodeBase = 0;
  int _triangleBase = 0;
  int material = 0;

  int get count => tree.order.length;

  // Whether [item] still stands where this was built.
  bool holds(RenderItem item, _BlasEntry entry) =>
      identical(entry, this.entry) &&
      identical(item.instanceTransforms, _transforms) &&
      item.instanceRevision == _revision &&
      (item.instanceTransforms?.length ?? 1) == count &&
      item.worldTransform == _world;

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

// Every group under one tree. `bases` is each group's first instance.
class _JoinedGroups {
  _JoinedGroups(
    this.groups,
    this.nodes,
    this.bases,
    this.instances,
    this.count,
  );

  final List<_InstanceGroup> groups;
  final Float32List nodes;
  final Int32List bases;
  final Float32List instances;
  final int count;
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

  int indexOf(Material material) => _indices.putIfAbsent(material, () {
    _data.addAll(_entry(material));
    return _indices.length;
  });

  int get count => _indices.length;

  bool isEmissive(int index) {
    final row = index * kGiMaterialStride + 4;
    return _data[row] > 0 || _data[row + 1] > 0 || _data[row + 2] > 0;
  }

  Float32List finish() => _data.isEmpty
      ? Float32List(kGiMaterialStride)
      : Float32List.fromList(_data);

  List<double> _entry(Material material) {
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
        // TODO(gi-trace-albedo): read other material kinds instead of a
        // gray default.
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
