import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';
import 'package:vector_math/vector_math_64.dart' as vm64;

import 'package:scene3d/src/geometry/geometry.dart';
import 'package:scene3d/src/geometry/morph_targets.dart';
import 'package:scene3d/src/geometry/morphed_geometry.dart';
import 'package:scene3d/src/importer/constants.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/cluster_geometry.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/skinned_fallback.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_rays.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';

/// A [VirtualGeometry] for a character, whose clusters follow the joints of the
/// [Skin](package:flutter_scene/scene.dart) of its node, and its morph targets.
///
/// ```dart
/// final primitive = node.mesh!.primitives.single;
/// primitive.geometry = await SkinnedVirtualGeometry.bakeGeometry(
///   primitive.geometry as SkinnedGeometry,
/// );
/// ```
///
/// The geometry's own vertices are a simplified mesh that moves alike, for where
/// clusters are not drawn. Raycasts hit the full detail in the pose of the
/// moment. Like a [VirtualGeometry] it can be split into files with
/// [encodePages] and streamed with [open].
/// {@category Geometry}
// TODO(virtual-geometry-morphing): morph targets without a skin.
abstract class SkinnedVirtualGeometry
    implements SkinnedGeometry, ClusterGeometry {
  /// Splits a triangle mesh into clusters, on another isolate where there are
  /// any.
  ///
  /// [joints] holds four joints for each vertex, up to 65535, and [weights] how
  /// much each moves it. [bounds] should hold every pose, in the space of the
  /// node, or the character is drawn even where it is out of view.
  /// [morphTargets] must have a delta for each vertex, and at most 256 targets.
  /// All of them count, however many have a weight. The others are those of
  /// [VirtualGeometry.bake].
  static Future<SkinnedVirtualGeometry> bake({
    required Float32List positions,
    required List<int> indices,
    required List<int> joints,
    required Float32List weights,
    MorphTargetData? morphTargets,
    Float32List? normals,
    Float32List? texCoords,
    Float32List? texCoords1,
    Float32List? colors,
    Float32List? tangents,
    Aabb3? bounds,
    double? fallbackError,
    VirtualGeometryMask? mask,
    int trianglesPerCluster = 128,
    int clustersPerGroup = 8,
  }) async {
    final values = positions.length ~/ 3 * 4;
    if (joints.length != values || weights.length != values) {
      throw ArgumentError('joints and weights must hold four per vertex');
    }
    if (morphTargets != null && morphTargets.vertexCount * 4 != values) {
      throw ArgumentError('morphTargets must cover every vertex');
    }
    for (final joint in joints) {
      RangeError.checkValueInInterval(joint, 0, 0xFFFF, 'joints');
    }
    _checkError(fallbackError);
    final request = VirtualGeometry.bakeRequest(
      positions: positions,
      indices: indices,
      normals: normals,
      texCoords: texCoords,
      texCoords1: texCoords1,
      colors: colors,
      tangents: tangents,
      influences: SkinInfluences.pack(joints, weights),
      morphs: morphTargets == null ? null : ClusterMorphs.pack(morphTargets),
      trianglesPerCluster: trianglesPerCluster,
      clustersPerGroup: clustersPerGroup,
    );
    final (mesh, packed) = await compute(
      bakeClusterJob,
      request,
      debugLabel: 'virtual geometry bake',
    );
    return _ofMesh(
      mesh,
      packed: packed,
      poseBounds: bounds,
      fallbackError: fallbackError ?? mesh.defaultFallbackError,
      mask: mask,
    );
  }

  /// As [bake], for a [geometry] that an importer made.
  ///
  /// Throws an [ArgumentError] when it is not made of triangles, or no longer has
  /// its vertices in memory.
  static Future<SkinnedVirtualGeometry> bakeGeometry(
    SkinnedGeometry geometry, {
    double? fallbackError,
    VirtualGeometryMask? mask,
    int trianglesPerCluster = 128,
    int clustersPerGroup = 8,
  }) {
    final data = geometry.cpuMeshData;
    final isMorphed = geometry is MorphedSkinnedGeometry;
    final bytes = isMorphed
        ? switch (geometry.baseVertices) {
            final vertices? => ByteData.sublistView(vertices),
            _ => null,
          }
        : data.vertices;
    if (geometry is ClusterGeometry ||
        geometry.primitiveType != gpu.PrimitiveType.triangle ||
        bytes == null) {
      throw ArgumentError.value(
        geometry,
        'geometry',
        'must be skinned triangles that are still in memory',
      );
    }
    final vertices = Float32List.sublistView(bytes);
    final count = data.vertexCount;
    Float32List gather(int first, int width) {
      const floats = kSkinnedPerVertexSize ~/ 4;
      final out = Float32List(count * width);
      for (var v = 0; v < count; v++) {
        out.setRange(v * width, (v + 1) * width, vertices, v * floats + first);
      }
      return out;
    }

    // What a mesh does not have is left at one value.
    Float32List? unless(Float32List values, double missing) =>
        values.every((value) => value == missing) ? null : values;
    final indexBytes = data.indices;
    return bake(
      positions: gather(0, 3),
      normals: unless(gather(3, 3), 0),
      texCoords: unless(gather(6, 2), 0),
      texCoords1: unless(gather(8, 2), 0),
      colors: unless(gather(10, 4), 1),
      tangents: unless(gather(14, 4), 0),
      joints: [for (final joint in gather(18, 4)) joint.round()],
      weights: gather(22, 4),
      morphTargets: geometry.morphTargets,
      indices: indexBytes == null
          ? [for (var i = 0; i < count; i++) i]
          : data.indexType == gpu.IndexType.int32
          ? Uint32List.sublistView(indexBytes)
          : Uint16List.sublistView(indexBytes),
      bounds: geometry.localBounds,
      fallbackError: fallbackError,
      mask: mask,
      trianglesPerCluster: trianglesPerCluster,
      clustersPerGroup: clustersPerGroup,
    );
  }

  /// Reads what [toBytes] wrote, with the [bounds] and [mask] of [bake].
  ///
  /// Throws a [FormatException] when [bytes] are something else.
  factory SkinnedVirtualGeometry.fromBytes(
    Uint8List bytes, {
    Aabb3? bounds,
    double? fallbackError,
    VirtualGeometryMask? mask,
  }) {
    _checkError(fallbackError);
    final meshes = ClusterMeshCodec.decode(bytes);
    if (meshes.length != 1 || meshes.single.influences == null) {
      throw const FormatException('Expected one mesh with joints');
    }
    final mesh = meshes.single;
    return _ofMesh(
      mesh,
      poseBounds: bounds,
      fallbackError: fallbackError ?? mesh.defaultFallbackError,
      mask: mask,
    );
  }

  static void _checkError(double? fallbackError) {
    if (fallbackError != null && !(fallbackError >= 0.0)) {
      throw ArgumentError.value(
        fallbackError,
        'fallbackError',
        'must not be negative',
      );
    }
  }

  static SkinnedVirtualGeometry _ofMesh(
    ClusterMesh mesh, {
    required double fallbackError,
    required VirtualGeometryMask? mask,
    required Aabb3? poseBounds,
    PackedClusterMesh? packed,
  }) {
    final fallback = mesh.cut(fallbackError);
    return _of((
      mesh: mesh,
      packed: packed,
      stream: null,
      fallback: fallback,
      skin: SkinnedFallback.of(mesh, fallback),
      poseBounds: poseBounds,
      fallbackError: fallbackError,
      mask: mask,
    ));
  }

  static SkinnedVirtualGeometry _of(_Source source) {
    final morphs = source.skin.morphs;
    return morphs == null
        ? _SkinnedClusters(source)
        : _MorphedClusters(source, morphs.toTargets());
  }

  /// Opens a character that [encodePages] split into files, as
  /// [VirtualGeometry.open] does. It has the bounds it was baked with, unless
  /// [bounds] are given.
  static Future<SkinnedVirtualGeometry> open(
    Future<Uint8List> Function(String name) load, {
    Aabb3? bounds,
    VirtualGeometryMask? mask,
  }) async {
    final index = VirtualGeometryIndex.decode(
      await load(kVirtualGeometryIndexName),
    );
    final skin = index.skin;
    if (skin == null) throw const FormatException('The mesh has no joints');
    final box = skin.poseBounds;
    return _of((
      mesh: null,
      packed: null,
      stream: VirtualGeometryStream(index, load),
      fallback: index.fallback,
      skin: skin,
      poseBounds:
          bounds ??
          (box == null
              ? null
              : Aabb3.minMax(
                  Vector3(box.min.x, box.min.y, box.min.z),
                  Vector3(box.max.x, box.max.y, box.max.z),
                )),
      fallbackError: index.fallbackError,
      mask: mask,
    ));
  }

  /// How far the simplified mesh may lie from the full one at rest, in local
  /// units.
  double get fallbackError;

  /// The triangles at full detail.
  int get sourceTriangleCount;

  /// Whether the finer clusters are loaded as views need them.
  bool get isStreamed;

  /// The clusters of every level, for [SkinnedVirtualGeometry.fromBytes].
  /// Neither the bounds nor the [mask] are in it. Throws a [StateError] for a
  /// streamed mesh.
  Uint8List toBytes();

  /// Splits the mesh into files for [open], as [VirtualGeometry.encodePages]
  /// does.
  Future<Map<String, Uint8List>> encodePages({
    int pageBytes = VirtualGeometry.defaultPageBytes,
  });
}

// What a character is made of: its clusters or where they are loaded from.
typedef _Source = ({
  ClusterMesh? mesh,
  PackedClusterMesh? packed,
  VirtualGeometryStream? stream,
  ClusterSubMesh fallback,
  SkinnedFallback skin,
  Aabb3? poseBounds,
  double fallbackError,
  VirtualGeometryMask? mask,
});

class _SkinnedClusters extends SkinnedGeometry
    with _Clusters
    implements SkinnedVirtualGeometry {
  _SkinnedClusters(this._source) {
    _uploadFallback();
  }

  @override
  final _Source _source;
}

class _MorphedClusters extends MorphedSkinnedGeometry
    with _Clusters
    implements SkinnedVirtualGeometry {
  _MorphedClusters(this._source, super.morphTargets) {
    _uploadFallback();
  }

  @override
  final _Source _source;
}

mixin _Clusters on SkinnedGeometry implements SkinnedVirtualGeometry {
  _Source get _source;

  void _uploadFallback() {
    final fallback = _source.fallback, influences = _source.skin.influences;
    final count = fallback.positions.length ~/ 3;
    const floats = kSkinnedPerVertexSize ~/ 4;
    final vertices = Float32List(count * floats);
    void put(Float32List? from, int width, int at) {
      if (from == null) return;
      for (var v = 0; v < count; v++) {
        final to = v * floats + at;
        vertices.setRange(to, to + width, from, v * width);
      }
    }

    put(fallback.positions, 3, 0);
    put(fallback.normals, 3, 3);
    put(fallback.uvs, 2, 6);
    put(fallback.uvs1, 2, 8);
    put(fallback.colors, 4, 10);
    put(fallback.tangents, 4, 14);
    for (var v = 0; v < count; v++) {
      final o = v * floats;
      if (fallback.colors == null) vertices.fillRange(o + 10, o + 14, 1);
      for (var k = 0; k < 4; k++) {
        vertices
          ..[o + 18 + k] = SkinInfluences.jointOf(influences, v, k).toDouble()
          ..[o + 22 + k] = SkinInfluences.weightOf(influences, v, k) / 255;
      }
    }
    if (_source.poseBounds case final bounds?) {
      setLocalBounds(
        bounds,
        Sphere.centerRadius(
          bounds.center,
          (bounds.max - bounds.min).length / 2,
        ),
      );
    }
    uploadVertexData(
      vertices,
      count,
      Uint32List.sublistView(fallback.indices),
      indexType: gpu.IndexType.int32,
    );
  }

  @override
  double get fallbackError => _source.fallbackError;

  @override
  VirtualGeometryMask? get mask => _source.mask;

  @override
  int get sourceTriangleCount =>
      _source.mesh?.sourceTriangleCount ??
      _source.stream!.mesh.packed.sourceTriangles;

  @override
  bool get isStreamed => _source.stream != null;

  ClusterMesh get _wholeMesh =>
      _source.mesh ?? (throw StateError('A streamed mesh is already split.'));

  @override
  Uint8List toBytes() => ClusterMeshCodec.encode([_wholeMesh]);

  @override
  Future<Map<String, Uint8List>> encodePages({
    int pageBytes = VirtualGeometry.defaultPageBytes,
  }) {
    RangeError.checkValueInInterval(pageBytes, 4096, 1 << 24, 'pageBytes');
    final bounds = _source.poseBounds;
    return compute(
      encodeClusterPagesJob,
      ClusterPagesRequest(
        _wholeMesh,
        pageBytes: pageBytes,
        fallbackError: fallbackError,
        poseBounds: bounds == null
            ? null
            : vm64.Aabb3.minMax(
                vm64.Vector3(bounds.min.x, bounds.min.y, bounds.min.z),
                vm64.Vector3(bounds.max.x, bounds.max.y, bounds.max.z),
              ),
      ),
      debugLabel: 'virtual geometry pages',
    );
  }

  @override
  ClusterSkin get skin => _source.skin.skin;

  @override
  Null get heightMap => null;

  @override
  ClusterMorphs? get morphs => _source.skin.morphs;

  @override
  int get clusterCount =>
      _source.mesh?.clusters.length ?? _source.stream!.mesh.packed.clusterCount;

  @override
  late final PackedClusterMesh packed =
      _source.packed ?? PackedClusterMesh.pack(_wholeMesh);

  @override
  PackedClusterMesh get packedPart => throw UnsupportedError('Has no parts');

  @override
  ClusterAssembly? get assembly => null;

  @override
  VirtualGeometryStream? get stream => _source.stream;

  @override
  late final ClusterRays rays = switch (stream) {
    final stream? => ClusterRays.ofStream(stream),
    _ => ClusterRays.ofMesh(_wholeMesh),
  };
}
