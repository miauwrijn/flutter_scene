import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_clusters.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_groups.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/voxel_bricks.dart';

/// The binary form of baked [ClusterMesh]es, in the order they are given.
///
/// Flat typed arrays, little-endian and uncompressed.
abstract final class ClusterMeshCodec {
  static const magic = 0x4853434d; // 'MCSH'
  static const version = 1;

  /// The oldest version this build can still read.
  static const minReadVersion = 1;

  static Uint8List encode(List<ClusterMesh> meshes) {
    final w = _Writer()
      ..u32(magic)
      ..u32(version)
      ..u32(meshes.length);
    for (final m in meshes) {
      _writeMesh(w, m);
    }
    return w.take();
  }

  /// Throws a [FormatException] on bytes that are not a cluster mesh file, are
  /// truncated, or have a newer [version].
  static List<ClusterMesh> decode(Uint8List bytes) {
    final raw = Uint8List.fromList(bytes);
    final r = _Reader(raw);
    if (r.u32() != magic) {
      throw const FormatException('not a cluster mesh file');
    }
    final fileVersion = r.u32();
    if (fileVersion > version || fileVersion < minReadVersion) {
      throw FormatException('unsupported cluster mesh version $fileVersion');
    }
    final count = r.u32();
    return [for (var i = 0; i < count; i++) _readMesh(r)];
  }

  static void _writeMesh(_Writer w, ClusterMesh m) {
    final uvs = m.uvs, uvs1 = m.uvs1;
    final colors = m.colors, tangents = m.tangents;
    w
      ..u32(m.vertexCount)
      ..u32(m.indices.length)
      ..u32(m.clusters.length)
      ..u32(m.groups.length)
      ..u32(m.groups.clusters.length)
      ..u32(m.groups.outputs.length)
      ..u32(m.levels)
      ..u32(
        (uvs == null ? 0 : 1) |
            (colors == null ? 0 : 2) |
            (uvs1 == null ? 0 : 4) |
            (tangents == null ? 0 : 8) |
            (m.bricks == null ? 0 : 16) |
            (m.influences == null ? 0 : 32) |
            (m.morphs == null ? 0 : 64),
      )
      ..u32(m.residentLevel)
      ..u32(m.contentHash)
      ..f32v(m.bounds.min.x)
      ..f32v(m.bounds.min.y)
      ..f32v(m.bounds.min.z)
      ..f32v(m.bounds.max.x)
      ..f32v(m.bounds.max.y)
      ..f32v(m.bounds.max.z)
      ..bytesOf(m.positions)
      ..bytesOf(m.normals);
    if (uvs != null) w.bytesOf(uvs);
    if (colors != null) w.bytesOf(colors);
    if (uvs1 != null) w.bytesOf(uvs1);
    if (tangents != null) w.bytesOf(tangents);
    if (m.influences case final influences?) w.bytesOf(influences);
    m.morphs?.toParts().forEach(w.bytesOf);
    w
      ..bytesOf(m.indices)
      ..bytesOf(m.clusters.firstIndex)
      ..bytesOf(m.clusters.indexCount)
      ..bytesOf(m.clusters.bounds)
      ..bytesOf(m.clusters.lodSphere)
      ..bytesOf(m.clusters.lodError)
      ..bytesOf(m.clusters.parentSphere)
      ..bytesOf(m.clusters.parentError)
      ..bytesOf(m.clusters.level)
      ..bytesOf(m.clusters.sourcePart)
      ..bytesOf(m.groups.clusterStart)
      ..bytesOf(m.groups.clusterCount)
      ..bytesOf(m.groups.clusters)
      ..bytesOf(m.groups.outputStart)
      ..bytesOf(m.groups.outputCount)
      ..bytesOf(m.groups.outputs)
      ..bytesOf(m.groups.sphere)
      ..bytesOf(m.groups.error)
      ..bytesOf(m.groups.level)
      ..bytesOf(m.levelStart)
      ..bytesOf(m.levelCount)
      ..bytesOf(m.levelError);
    if (m.bricks case final bricks?) {
      w
        ..u32(bricks.length)
        ..u32(bricks.halfSize.length)
        ..bytesOf(bricks.clusterFirst)
        ..bytesOf(bricks.clusterCount)
        ..bytesOf(bricks.origin)
        ..bytesOf(bricks.mask)
        ..bytesOf(bricks.firstVoxel)
        ..bytesOf(bricks.clusterVoxel)
        ..bytesOf(bricks.halfSize);
    }
  }

  static ClusterMesh _readMesh(_Reader r) {
    final vertexCount = r.u32();
    final indexCount = r.u32();
    final clusterCount = r.u32();
    final groupCount = r.u32();
    final groupClusterCount = r.u32();
    final groupOutputCount = r.u32();
    final levels = r.u32();
    final attributes = r.u32();
    final residentLevel = r.u32();
    final contentHash = r.u32();
    final min = Vector3(r.f32v(), r.f32v(), r.f32v());
    final max = Vector3(r.f32v(), r.f32v(), r.f32v());
    final positions = r.f32(vertexCount * 3);
    final normals = r.f32(vertexCount * 3);
    final uvs = attributes & 1 != 0 ? r.f32(vertexCount * 2) : null;
    final colors = attributes & 2 != 0 ? r.f32(vertexCount * 4) : null;
    final uvs1 = attributes & 4 != 0 ? r.f32(vertexCount * 2) : null;
    final tangents = attributes & 8 != 0 ? r.f32(vertexCount * 4) : null;
    final influences = attributes & 32 != 0
        ? r.u32a(vertexCount * SkinInfluences.words)
        : null;
    final morphs = attributes & 64 != 0 ? ClusterMorphs.read(r.u32a) : null;
    final indices = r.u32a(indexCount);
    final clusters = MeshClusters(
      firstIndex: r.u32a(clusterCount),
      indexCount: r.u32a(clusterCount),
      bounds: r.f32(clusterCount * 4),
      lodSphere: r.f32(clusterCount * 4),
      lodError: r.f32(clusterCount),
      parentSphere: r.f32(clusterCount * 4),
      parentError: r.f32(clusterCount),
      level: r.u8(clusterCount),
      sourcePart: r.u32a(clusterCount),
    );
    final groups = ClusterGroups(
      clusterStart: r.u32a(groupCount),
      clusterCount: r.u32a(groupCount),
      clusters: r.u32a(groupClusterCount),
      outputStart: r.u32a(groupCount),
      outputCount: r.u32a(groupCount),
      outputs: r.u32a(groupOutputCount),
      sphere: r.f32(groupCount * 4),
      error: r.f32(groupCount),
      level: r.u8(groupCount),
    );
    final levelStart = r.u32a(levels);
    final levelCount = r.u32a(levels);
    final levelError = r.f32(levels);
    return ClusterMesh(
      bricks: attributes & 16 == 0 ? null : _readBricks(r, clusterCount),
      positions: positions,
      normals: normals,
      uvs: uvs,
      uvs1: uvs1,
      colors: colors,
      tangents: tangents,
      influences: influences,
      morphs: morphs,
      indices: indices,
      clusters: clusters,
      groups: groups,
      levelStart: levelStart,
      levelCount: levelCount,
      levelError: levelError,
      bounds: Aabb3.minMax(min, max),
      contentHash: contentHash,
    )..residentLevel = residentLevel;
  }

  static VoxelBricks _readBricks(_Reader r, int clusterCount) {
    final count = r.u32(), voxels = r.u32();
    return VoxelBricks(
      clusterFirst: r.u32a(clusterCount),
      clusterCount: r.u32a(clusterCount),
      origin: r.f32(count * 4),
      mask: r.u32a(count * 2),
      firstVoxel: r.u8(count),
      clusterVoxel: r.u32a(clusterCount),
      halfSize: r.f32(voxels),
    );
  }
}

/// What [FoliageCodec] writes.
typedef BakedFoliage = ({
  ClusterMesh mesh,
  ClusterAssembly? assembly,
  ClusterSubMesh fallback,
  double fallbackError,
});

/// The binary form of baked foliage: the arrays of its simplified mesh and
/// placements, then its meshes as [ClusterMeshCodec] writes them.
abstract final class FoliageCodec {
  static const int _magic = 0x47464c56; // 'VLFG'
  static const int _version = 1;

  static bool isFoliage(Uint8List bytes) =>
      bytes.length >= 4 &&
      ByteData.sublistView(bytes).getUint32(0, Endian.little) == _magic;

  static Uint8List encode(BakedFoliage foliage) {
    final (:mesh, :assembly, :fallback, :fallbackError) = foliage;
    final uvs = fallback.uvs, colors = fallback.colors;
    final w = _Writer()
      ..u32(_magic)
      ..u32(_version)
      ..f32v(fallbackError)
      ..u32(assembly?.length ?? 0)
      ..u32(fallback.positions.length ~/ 3)
      ..u32(fallback.indices.length)
      ..u32((uvs == null ? 0 : 1) | (colors == null ? 0 : 2))
      ..bytesOf(fallback.positions)
      ..bytesOf(fallback.normals);
    if (uvs != null) w.bytesOf(uvs);
    if (colors != null) w.bytesOf(colors);
    w.bytesOf(fallback.indices);
    if (assembly != null) {
      w
        ..bytesOf(assembly.placements)
        ..bytesOf(assembly.shades)
        ..bytesOf(assembly.partGroups);
    }
    w.bytesOf(ClusterMeshCodec.encode([mesh, ?assembly?.part]));
    return w.take();
  }

  /// Throws a [FormatException] on bytes that are not foliage, are truncated, or
  /// have a newer version.
  static BakedFoliage decode(Uint8List bytes) {
    final r = _Reader(bytes);
    if (r.u32() != _magic) throw const FormatException('not baked foliage');
    final fileVersion = r.u32();
    if (fileVersion != _version) {
      throw FormatException('unsupported foliage version $fileVersion');
    }
    final fallbackError = r.f32v();
    final placements = r.u32(), vertices = r.u32(), indices = r.u32();
    final attributes = r.u32();
    final fallback = (
      positions: r.f32(vertices * 3),
      normals: r.f32(vertices * 3),
      uvs: attributes & 1 == 0 ? null : r.f32(vertices * 2),
      uvs1: null,
      colors: attributes & 2 == 0 ? null : r.f32(vertices * 4),
      tangents: null,
      indices: Int32List.sublistView(r.u32a(indices)),
    );
    final transforms = r.f32(placements * 16);
    final shades = r.f32(placements);
    final partGroups = r.f32(placements * 5);
    final meshes = ClusterMeshCodec.decode(r.rest());
    if (meshes.length != (placements == 0 ? 1 : 2)) {
      throw FormatException('foliage with ${meshes.length} meshes');
    }
    return (
      mesh: meshes.first,
      assembly: placements == 0
          ? null
          : ClusterAssembly(
              part: meshes.last,
              placements: transforms,
              shades: shades,
              partGroups: partGroups,
            ),
      fallback: fallback,
      fallbackError: fallbackError,
    );
  }
}

/// Little-endian byte builder. Copying, deliberately: [_scratch] is reused for
/// every scalar, so a non-copying builder would hand out four aliases of the
/// same bytes and every number in the file would come out as the last one
/// written.
class _Writer {
  final BytesBuilder _out = BytesBuilder();
  final ByteData _scratch = ByteData(4);

  void u32(int v) {
    _scratch.setUint32(0, v, Endian.little);
    _out.add(_scratch.buffer.asUint8List(0, 4));
  }

  void f32v(double v) {
    _scratch.setFloat32(0, v, Endian.little);
    _out.add(_scratch.buffer.asUint8List(0, 4));
  }

  void bytesOf(TypedData a) =>
      _out.add(a.buffer.asUint8List(a.offsetInBytes, a.lengthInBytes));

  Uint8List take() => _out.takeBytes();
}

/// Little-endian cursor over a decompressed blob.
class _Reader {
  _Reader(this._bytes) : _view = ByteData.sublistView(_bytes);
  final Uint8List _bytes;
  final ByteData _view;
  int _at = 0;

  void _need(int bytes) {
    if (_at + bytes > _bytes.length) {
      throw const FormatException('the file is cut short');
    }
  }

  Uint8List rest() => Uint8List.sublistView(_bytes, _at);

  int u32() {
    _need(4);
    final v = _view.getUint32(_at, Endian.little);
    _at += 4;
    return v;
  }

  double f32v() {
    _need(4);
    final v = _view.getFloat32(_at, Endian.little);
    _at += 4;
    return v;
  }

  /// Copies rather than views: a view inherits the blob's byte offset, which
  /// is not guaranteed to satisfy the alignment a typed-data view requires.
  Float32List f32(int count) {
    _need(count * 4);
    final out = Float32List(count);
    out.buffer.asUint8List().setRange(0, count * 4, _bytes, _at);
    _at += count * 4;
    return out;
  }

  Uint32List u32a(int count) {
    _need(count * 4);
    final out = Uint32List(count);
    out.buffer.asUint8List().setRange(0, count * 4, _bytes, _at);
    _at += count * 4;
    return out;
  }

  Uint8List u8(int count) {
    _need(count);
    final out = Uint8List(count);
    out.setRange(0, count, _bytes, _at);
    _at += count;
    return out;
  }
}
