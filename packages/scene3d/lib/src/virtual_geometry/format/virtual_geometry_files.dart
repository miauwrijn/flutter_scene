// The files a streamed virtual geometry is split into. Pure Dart, shared by the
// build hook that writes them and the runtime that reads them.
//
// `index` holds every cluster, the simplified mesh, and the coarsest page. Each
// other file is one page, named by its number, after `part-` for the pages of
// the part of an assembly.

import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_tree.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/skinned_fallback.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// The file with everything but the finer pages.
const String kVirtualGeometryIndexName = 'index';

/// What the names of the pages of an assembly's part start with.
const String kVirtualGeometryPartPrefix = 'part-';

const int _magic = 0x47565346; // FSVG
const int _version = 1;
const int _headerWords = 16;
const int _meshHeaderWords = 8;

/// Thrown for a file that is not a part of a virtual geometry, or of a newer
/// format.
class VirtualGeometryFormatException implements Exception {
  const VirtualGeometryFormatException(this.message);

  final String message;

  @override
  String toString() => 'VirtualGeometryFormatException: $message';
}

/// The index of a streamed virtual geometry.
class VirtualGeometryIndex {
  VirtualGeometryIndex({
    required this.mesh,
    required this.rootPage,
    required this.fallback,
    required this.fallbackError,
    required this.bounds,
    this.isFoliage = false,
    this.skin,
    this.assembly,
  });

  final StreamedClusterMesh mesh;

  /// Page 0 of [mesh].
  final PackedClusterPage rootPage;

  /// The simplified mesh, for where clusters are not drawn.
  final ClusterSubMesh fallback;

  /// How far [fallback] may lie from the full mesh, in local units.
  final double fallbackError;
  final Aabb3 bounds;

  /// Whether it was baked from leaves.
  final bool isFoliage;

  /// What moves with joints, or null for a mesh without any.
  final SkinnedFallback? skin;

  /// What [mesh] stands for from afar, or null when that is all there is.
  final StreamedAssembly? assembly;

  Uint8List encode() {
    final (:uvs, :uvs1, :colors, :tangents, :positions, :normals, :indices) =
        fallback;
    final header = Uint32List(_headerWords)
      ..[0] = _magic
      ..[1] = _version
      ..[2] =
          (isFoliage ? 1 : 0) |
          (uvs == null ? 0 : 4) |
          (uvs1 == null ? 0 : 8) |
          (colors == null ? 0 : 16) |
          (tangents == null ? 0 : 32) |
          (skin == null ? 0 : 64) |
          (skin?.morphs == null ? 0 : 128) |
          (skin?.poseBounds == null ? 0 : 256)
      ..[3] = positions.length ~/ 3
      ..[4] = indices.length
      ..[5] = skin?.skin.weightedJoints ?? 0
      ..[6] = skin?.skin.mainJoint ?? 0
      ..[7] = assembly?.length ?? 0;
    Float32List.sublistView(header, 8, 15).setAll(0, [
      fallbackError,
      bounds.min.x, bounds.min.y, bounds.min.z, //
      bounds.max.x, bounds.max.y, bounds.max.z,
    ]);
    return _join([
      header,
      ..._meshParts(mesh),
      positions,
      normals,
      ?uvs,
      ?uvs1,
      ?colors,
      ?tangents,
      indices,
      if (skin case final skin?) ...[
        ...skin.skin.toParts(),
        skin.influences,
        ...?skin.morphs?.toParts(),
        if (skin.poseBounds case final box?)
          Float32List.fromList([
            box.min.x, box.min.y, box.min.z, //
            box.max.x, box.max.y, box.max.z,
          ]),
      ],
      ..._partsOf(rootPage),
      if (assembly case final assembly?) ...[
        assembly.placements,
        assembly.shades,
        assembly.partGroups,
        assembly.pageOfPlacement,
        ..._meshParts(assembly.part),
        ..._partsOf(assembly.rootPage),
      ],
    ]);
  }

  static List<TypedData> _meshParts(StreamedClusterMesh mesh) {
    final packed = mesh.packed, pages = mesh.pages;
    final parents = [for (final page in pages) ...page.parents];
    return [
      Uint32List(_meshHeaderWords)
        ..[0] = packed.clusterCount
        ..[1] = pages.length
        ..[2] = parents.length
        ..[3] = packed.sourceTriangles
        ..[4] = packed.tree.nodeCount
        ..[5] =
            (packed.hasSurfaceDetail ? 1 : 0) |
            (mesh.hasSecondUvs ? 2 : 0) |
            (mesh.hasInfluences ? 4 : 0),
      packed.row,
      packed.clusters,
      packed.tree.nodes,
      packed.tree.items,
      mesh.pageOf,
      mesh.finerPageOf,
      Uint32List.fromList([
        for (final page in pages) ...[
          page.vertexCount,
          page.triangleCount,
          page.brickCount,
          page.morphCount,
          page.parents.length,
        ],
      ]),
      Uint32List.fromList(parents),
    ];
  }

  static StreamedClusterMesh _meshOf(_Reader reader) {
    final header = reader.words(_meshHeaderWords);
    final clusterCount = header[0], pageCount = header[1], flags = header[5];
    final row = reader.floats(VirtualGeometryTables.meshTexels * 4);
    final clusters = reader.floats(
      clusterCount * VirtualGeometryTables.clusterTexels * 4,
    );
    final tree = ClusterTree(
      reader.floats(header[4] * VirtualGeometryTables.nodeTexels * 4),
      reader.floats(clusterCount),
    );
    final pageOf = reader.words(clusterCount);
    final finerPageOf = reader.words(clusterCount);
    final counts = reader.words(pageCount * 5);
    final parents = reader.words(header[2]);
    var parent = 0;
    return StreamedClusterMesh(
      packed: PackedClusterMesh(
        row: row,
        clusters: clusters,
        vertices: Uint32List(0),
        triangles: Uint32List(0),
        triangleCount: 0,
        sourceTriangles: header[3],
        hasSurfaceDetail: flags & 1 != 0,
        leaves: const [],
        tree: tree,
      ),
      pages: [
        for (var p = 0; p < pageCount * 5; p += 5)
          ClusterPage(
            vertexCount: counts[p],
            triangleCount: counts[p + 1],
            brickCount: counts[p + 2],
            morphCount: counts[p + 3],
            parents: parents.sublist(parent, parent += counts[p + 4]),
          ),
      ],
      pageOf: pageOf,
      finerPageOf: finerPageOf,
      hasSecondUvs: flags & 2 != 0,
      hasInfluences: flags & 4 != 0,
    );
  }

  /// Throws a [VirtualGeometryFormatException] for anything else.
  factory VirtualGeometryIndex.decode(Uint8List bytes) {
    final reader = _Reader(bytes, kVirtualGeometryIndexName);
    final header = reader.words(_headerWords);
    if (header[0] != _magic) {
      throw const VirtualGeometryFormatException(
        '$kVirtualGeometryIndexName is not a virtual geometry',
      );
    }
    if (header[1] != _version) {
      throw VirtualGeometryFormatException(
        '$kVirtualGeometryIndexName has format ${header[1]}, and this build '
        'reads $_version',
      );
    }
    final flags = header[2], vertices = header[3], placements = header[7];
    final numbers = Float32List.sublistView(header, 8, 15);
    final mesh = _meshOf(reader);
    final fallback = (
      positions: reader.floats(vertices * 3),
      normals: reader.floats(vertices * 3),
      uvs: flags & 4 == 0 ? null : reader.floats(vertices * 2),
      uvs1: flags & 8 == 0 ? null : reader.floats(vertices * 2),
      colors: flags & 16 == 0 ? null : reader.floats(vertices * 4),
      tangents: flags & 32 == 0 ? null : reader.floats(vertices * 4),
      indices: Int32List.sublistView(reader.words(header[4])),
    );
    final skin = flags & 64 == 0
        ? null
        : SkinnedFallback(
            skin: ClusterSkin.read(header[5], header[6], reader.words),
            influences: reader.words(vertices * SkinInfluences.words),
            morphs: flags & 128 == 0 ? null : ClusterMorphs.read(reader.words),
            poseBounds: flags & 256 == 0 ? null : _boxOf(reader.floats(6)),
          );
    final rootPage = _pageOf(reader, mesh, 0);
    final assembly = placements == 0 ? null : _assemblyOf(reader, placements);
    if (!reader.isAtEnd) {
      throw const VirtualGeometryFormatException(
        '$kVirtualGeometryIndexName does not hold what it should',
      );
    }
    return VirtualGeometryIndex(
      mesh: mesh,
      rootPage: rootPage,
      fallback: fallback,
      fallbackError: numbers[0],
      bounds: _boxOf(Float32List.sublistView(numbers, 1)),
      isFoliage: flags & 1 != 0,
      skin: skin,
      assembly: assembly,
    );
  }

  static StreamedAssembly _assemblyOf(_Reader reader, int placements) {
    final transforms = reader.floats(placements * 16);
    final shades = reader.floats(placements);
    final partGroups = reader.floats(placements * 5);
    final pageOfPlacement = reader.words(placements);
    final part = _meshOf(reader);
    return StreamedAssembly(
      part: part,
      rootPage: _pageOf(reader, part, 0),
      placements: transforms,
      shades: shades,
      partGroups: partGroups,
      pageOfPlacement: pageOfPlacement,
    );
  }

  static Aabb3 _boxOf(Float32List corners) => Aabb3.minMax(
    Vector3(corners[0], corners[1], corners[2]),
    Vector3(corners[3], corners[4], corners[5]),
  );

  /// The file of a finer page.
  static Uint8List encodePage(PackedClusterPage page) => _join(_partsOf(page));

  /// Reads the file of [page] of [mesh].
  static PackedClusterPage decodePage(
    StreamedClusterMesh mesh,
    int page,
    Uint8List bytes,
  ) {
    final reader = _Reader(bytes, 'page $page');
    final read = _pageOf(reader, mesh, page);
    if (!reader.isAtEnd) {
      throw VirtualGeometryFormatException(
        '${reader.name} does not hold what it should',
      );
    }
    return read;
  }

  static List<TypedData> _partsOf(PackedClusterPage page) => [
    page.vertices,
    page.triangles,
    page.bricks,
    page.secondUvs,
    page.influences,
    page.morphs,
  ];

  static PackedClusterPage _pageOf(
    _Reader reader,
    StreamedClusterMesh mesh,
    int page,
  ) {
    final ClusterPage(:vertexCount, :triangleCount, :brickCount, :morphCount) =
        mesh.pages[page];
    return (
      vertices: reader.words(vertexCount * VirtualGeometryTables.vertexWords),
      triangles: reader.words(
        triangleCount * VirtualGeometryTables.triangleWords,
      ),
      bricks: reader.words(brickCount * VirtualGeometryTables.brickWords),
      secondUvs: reader.words(mesh.hasSecondUvs ? vertexCount : 0),
      influences: reader.words(
        mesh.hasInfluences ? vertexCount * influenceWords : 0,
      ),
      morphs: reader.words(morphCount * ClusterMorphs.entryWords),
    );
  }

  static Uint8List _join(List<TypedData> parts) {
    final out = Uint8List(parts.fold(0, (sum, p) => sum + p.lengthInBytes));
    var at = 0;
    for (final part in parts) {
      out.setAll(at, Uint8List.sublistView(part));
      at += part.lengthInBytes;
    }
    return out;
  }
}

class _Reader {
  _Reader(this._bytes, this.name);

  final Uint8List _bytes;
  final String name;
  int _at = 0;

  bool get isAtEnd => _at == _bytes.length;

  // A copy, since a file need not start at a whole word in memory.
  Uint32List words(int count) {
    if (_at + count * 4 > _bytes.length) {
      throw VirtualGeometryFormatException('$name is cut short');
    }
    final out = Uint32List(count);
    Uint8List.sublistView(out).setRange(0, count * 4, _bytes, _at);
    _at += count * 4;
    return out;
  }

  Float32List floats(int count) => Float32List.sublistView(words(count));
}
