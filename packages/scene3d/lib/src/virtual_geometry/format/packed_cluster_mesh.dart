import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/off_heap.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_tree.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// A [ClusterMesh] as rows of [VirtualGeometryTables], whose ids count from 0.
///
/// Packing takes longer than everything else about adding a mesh, and needs
/// nothing of the tables, so it can run on another isolate or ahead of time.
class PackedClusterMesh {
  PackedClusterMesh({
    required this.row,
    required this.clusters,
    required this.vertices,
    required this.triangles,
    required this.triangleCount,
    required this.sourceTriangles,
    required this.hasSurfaceDetail,
    required this.leaves,
    ClusterTree? tree,
  }) : tree = tree ?? ClusterTree.overClusters(clusters);

  /// Packs every level of [mesh].
  factory PackedClusterMesh.pack(ClusterMesh mesh) {
    final grid = _GeometryGrid.of(mesh);
    final packer = _ClusterGeometryPacker._(mesh, grid);
    final triangleCount = mesh.indices.length ~/ 3;
    final bricks = mesh.bricks, c = mesh.clusters;
    for (var i = 0; i < c.length; i++) {
      assert(
        packer.triangles.length ==
            c.firstIndex[i] ~/ 3 * VirtualGeometryTables.triangleWords,
      );
      packer.addCluster(i);
    }
    // The bricks follow the triangles, then the second texture channel, the
    // joints, and the morphs.
    final triangles = packer.triangles;
    if (bricks != null) {
      for (var b = 0; b < bricks.length; b++) {
        _addBrick(triangles, mesh, b);
      }
    }
    final firstSecondUv =
        triangles.length ~/ VirtualGeometryTables.triangleWords;
    triangles.addAll(packer.secondUvs);
    if (triangles.length.isOdd) triangles.add(0);
    final firstInfluence =
        triangles.length ~/ VirtualGeometryTables.triangleWords;
    packer.placeMorphs(packer.influences.length ~/ 2);
    triangles
      ..addAll(packer.influences)
      ..addAll(packer.morphs);
    return PackedClusterMesh(
      row: _rowOf(mesh, grid, firstSecondUv, firstInfluence),
      clusters: _packClusters(
        mesh,
        [for (var i = 0; i < c.length; i++) c.firstIndex[i] ~/ 3],
        [
          if (bricks != null)
            for (final first in bricks.clusterFirst)
              triangleCount + VirtualGeometryTables.brickTriangles * first,
        ],
      ),
      vertices: Uint32List.fromList(packer.vertices),
      triangles: Uint32List.fromList(triangles),
      triangleCount: triangleCount,
      sourceTriangles: _finestTriangles(mesh),
      hasSurfaceDetail: mesh.uvs1 != null || mesh.tangents != null,
      leaves: [
        if (mesh.residentLevel > 0)
          for (var i = 0; i < c.length; i++)
            if (c.level[i] <= mesh.residentLevel) i,
      ],
    );
  }

  /// This mesh with its large arrays outside the Dart heap, for the isolate that
  /// keeps it.
  PackedClusterMesh offHeap() => PackedClusterMesh(
    row: row,
    clusters: float32OffHeap(clusters),
    vertices: uint32OffHeap(vertices),
    triangles: uint32OffHeap(triangles),
    triangleCount: triangleCount,
    sourceTriangles: sourceTriangles,
    hasSurfaceDetail: hasSurfaceDetail,
    leaves: leaves,
    tree: tree,
  );

  /// Packs [mesh] with its geometry left to [pages], each a list of clusters.
  /// The triangles and bricks of a cluster then count from the start of its page.
  static (PackedClusterMesh, List<PackedClusterPage>) packPages(
    ClusterMesh mesh,
    List<List<int>> pages,
  ) {
    final grid = _GeometryGrid.of(mesh);
    final packer = _ClusterGeometryPacker._(mesh, grid);
    final firstTriangles = List.filled(mesh.clusters.length, 0);
    final firstBricks = List.filled(mesh.clusters.length, 0);
    final packed = <PackedClusterPage>[];
    const triangleWords = VirtualGeometryTables.triangleWords;
    final voxels = mesh.bricks;
    for (final page in pages) {
      packer.clear();
      for (final c in page) {
        firstTriangles[c] = packer.triangles.length ~/ triangleWords;
        packer.addCluster(c);
      }
      final bricks = <int>[];
      final firstBrick = packer.triangles.length ~/ triangleWords;
      if (voxels != null) {
        for (final c in page) {
          firstBricks[c] = firstBrick + bricks.length ~/ triangleWords;
          final first = voxels.clusterFirst[c];
          for (var b = first; b < first + voxels.clusterCount[c]; b++) {
            _addBrick(bricks, mesh, b);
          }
        }
      }
      packed.add((
        vertices: Uint32List.fromList(packer.vertices),
        triangles: Uint32List.fromList(packer.triangles),
        bricks: Uint32List.fromList(bricks),
        secondUvs: Uint32List.fromList(packer.secondUvs),
        influences: Uint32List.fromList(packer.influences),
        morphs: Uint32List.fromList(packer.morphs),
      ));
    }
    return (
      PackedClusterMesh(
        row: _rowOf(mesh, grid, 0, 0),
        clusters: _packClusters(mesh, firstTriangles, firstBricks),
        vertices: Uint32List(0),
        triangles: Uint32List(0),
        triangleCount: 0,
        sourceTriangles: _finestTriangles(mesh),
        hasSurfaceDetail: mesh.uvs1 != null || mesh.tangents != null,
        leaves: const [],
      ),
      packed,
    );
  }

  /// The row of the mesh table.
  final Float32List row;

  /// The tree over [clusters], built unless one is given.
  final ClusterTree tree;

  /// The rows of the cluster table, with a cone for a single-sided material.
  final Float32List clusters;

  /// Words of [VirtualGeometryTables.vertices] and, with the bricks, the second
  /// texture channel, the joints and the morphs after them,
  /// [VirtualGeometryTables.triangles].
  final Uint32List vertices, triangles;

  /// The triangles before what follows them.
  final int triangleCount;

  /// The triangles of the surface at the finest level in memory.
  final int sourceTriangles;

  /// Whether it has tangents or a second texture channel.
  final bool hasSurfaceDetail;

  /// The clusters with nothing finer in memory although they have an error.
  final List<int> leaves;

  int get clusterCount =>
      clusters.length ~/ (VirtualGeometryTables.clusterTexels * 4);

  static int _finestTriangles(ClusterMesh mesh) {
    final c = mesh.clusters;
    var n = 0;
    for (var i = 0; i < c.length; i++) {
      if (c.level[i] <= mesh.residentLevel) n += c.indexCount[i] ~/ 3;
    }
    return n;
  }

  static Float32List _rowOf(
    ClusterMesh mesh,
    _GeometryGrid grid,
    int firstSecondUv,
    int firstInfluence,
  ) {
    final lo = mesh.bounds.min, hi = mesh.bounds.max;
    final x = (lo.x + hi.x) / 2, y = (lo.y + hi.y) / 2, z = (lo.z + hi.z) / 2;
    var r = 0.0;
    final p = mesh.positions;
    for (var v = 0; v < p.length; v += 3) {
      final dx = p[v] - x, dy = p[v + 1] - y, dz = p[v + 2] - z;
      r = math.max(r, dx * dx + dy * dy + dz * dz);
    }
    return Float32List(VirtualGeometryTables.meshTexels * 4)
      ..[1] = mesh.clusters.length.toDouble()
      ..[2] = VirtualGeometryTables.packIndex(0)
      ..[3] = VirtualGeometryTables.packIndex(0)
      ..[5] = mesh.levels == 0 ? 0 : mesh.levelError[0]
      ..[6] = mesh.levels.toDouble()
      ..[8] = x
      ..[9] = y
      ..[10] = z
      ..[11] = math.sqrt(r)
      ..setAll(12, grid.row)
      ..[24] = VirtualGeometryTables.packIndex(firstSecondUv)
      ..[25] = mesh.uvs1 == null ? 0 : 1
      ..[26] = grid.voxelStep
      ..[27] = VirtualGeometryTables.packIndex(firstInfluence);
  }

  // Two texels: (min corner, cell size), and the mask in four 16-bit quarters
  // with the extent of its set cells and its first voxel above them.
  static void _addBrick(List<int> out, ClusterMesh mesh, int b) {
    final bricks = mesh.bricks!;
    final lo = bricks.mask[b * 2], hi = bricks.mask[b * 2 + 1];
    // Six bits for each corner of the extent, which bounds the trace.
    var x0 = 3, y0 = 3, z0 = 3, x1 = 0, y1 = 0, z1 = 0;
    for (var bit = 0; bit < 64; bit++) {
      if (!bricks.has(b, bit)) continue;
      final x = bit & 3, y = (bit >> 2) & 3, z = bit >> 4;
      x0 = math.min(x0, x);
      y0 = math.min(y0, y);
      z0 = math.min(z0, z);
      x1 = math.max(x1, x);
      y1 = math.max(y1, y);
      z1 = math.max(z1, z);
    }
    final boxLo = x0 | y0 << 2 | z0 << 4, boxHi = x1 | y1 << 2 | z1 << 4;
    for (final f in [
      bricks.origin[b * 4],
      bricks.origin[b * 4 + 1],
      bricks.origin[b * 4 + 2],
      bricks.origin[b * 4 + 3],
      ((lo & 0xFFFF) + 65536 * boxLo).toDouble(),
      ((lo >> 16) + 65536 * boxHi).toDouble(),
      (hi & 0xFFFF).toDouble(),
      ((hi >> 16) + 65536 * bricks.firstVoxel[b]).toDouble(),
    ]) {
      out.add(VirtualGeometryTables.bitsOf(f));
    }
  }

  static Float32List _packClusters(
    ClusterMesh mesh,
    List<int> firstTriangles,
    List<int> firstBricks,
  ) {
    const stride = VirtualGeometryTables.clusterTexels * 4;
    const groupTriangles = VirtualGeometryTables.groupTriangles;
    final c = mesh.clusters, bricks = mesh.bricks;
    final out = Float32List(c.length * stride);
    for (var i = 0; i < c.length; i++) {
      final o = i * stride;
      out
        ..setRange(o, o + 4, c.bounds, i * 4)
        ..setRange(o + 4, o + 8, c.lodSphere, i * 4)
        ..setRange(o + 8, o + 12, c.parentSphere, i * 4)
        ..[o + 12] = c.lodError[i]
        ..[o + 13] = math.min(
          c.parentError[i],
          VirtualGeometryTables.infiniteError,
        )
        ..[o + 14] = VirtualGeometryTables.packIndex(firstTriangles[i])
        ..[o + 15] = (c.indexCount[i] ~/ 3).toDouble();
      // A cluster with bricks names the first one and how many there are,
      // instead of a cone.
      final brickCount = bricks == null ? 0 : bricks.clusterCount[i];
      if (brickCount > 0) {
        out
          ..[o + 16] = VirtualGeometryTables.packIndex(firstBricks[i])
          ..[o + 17] = brickCount.toDouble()
          ..[o + 19] = VirtualGeometryTables.brickClusterMarker;
      } else {
        out.setAll(
          o + 16,
          VirtualGeometryTables.coneOf(mesh, c.firstIndex[i], c.indexCount[i]),
        );
      }
      final from = c.firstIndex[i] ~/ 3, triangles = c.indexCount[i] ~/ 3;
      final items = brickCount > 0 ? brickCount : triangles;
      assert(items <= groupTriangles * VirtualGeometryTables.clusterGroups);
      final sphere = (
        c.bounds[i * 4],
        c.bounds[i * 4 + 1],
        c.bounds[i * 4 + 2],
        c.bounds[i * 4 + 3],
      );
      for (var g = 0; g < VirtualGeometryTables.clusterGroups; g++) {
        final at = g * groupTriangles;
        final n = math.min(groupTriangles, items - at);
        out[o + 20 + g] = n <= 0
            ? -1
            : brickCount > 0
            ? VirtualGeometryTables.packBrickGroup(
                bricks!,
                bricks.clusterFirst[i] + at,
                n,
                sphere,
              )
            : VirtualGeometryTables.packGroup(mesh, from + at, n, sphere);
      }
    }
    return out;
  }
}

/// The geometry of some clusters, whose triangles count vertices from 0. The
/// bricks are those of its clusters of voxels, as they follow triangles. The
/// second texture channel is empty or has a word for each vertex. The influences
/// are empty or have [influenceWords] for each, the last of which counts the
/// entries of the page's morphs from 0.
typedef PackedClusterPage = ({
  Uint32List vertices,
  Uint32List triangles,
  Uint32List bricks,
  Uint32List secondUvs,
  Uint32List influences,
  Uint32List morphs,
});

/// The words of a vertex's joints once packed: those of [SkinInfluences], and
/// the first entry of its run of [ClusterMorphs].
const int influenceWords = SkinInfluences.words + 1;

/// Packs triangles of a mesh and the vertices they use.
class _ClusterGeometryPacker {
  _ClusterGeometryPacker._(this._mesh, this._grid)
    : _written = Int32List(_mesh.vertexCount)
        ..fillRange(0, _mesh.vertexCount, -1);

  final ClusterMesh _mesh;
  final _GeometryGrid _grid;

  /// The words packed so far.
  final List<int> vertices = [], triangles = [], secondUvs = [];
  final List<int> influences = [], morphs = [];

  // Where each run of the mesh's morphs was written.
  final Map<int, int> _runs = {};

  // Where each vertex was written last, or -1, and which were.
  final Int32List _written;
  final List<int> _touched = [];
  int _count = 0;

  /// Starts again with no vertices.
  void clear() {
    vertices.clear();
    triangles.clear();
    secondUvs.clear();
    influences.clear();
    morphs.clear();
    _runs.clear();
    for (final v in _touched) {
      _written[v] = -1;
    }
    _touched.clear();
    _count = 0;
  }

  // The id of a vertex. A triangle names its corners by their distance from the
  // lowest, so a vertex is written again once the last one is out of reach.
  int _idOf(int v) {
    final last = _written[v];
    if (last >= 0 && _count + 2 - last <= VirtualGeometryTables.cornerReach) {
      return last;
    }
    if (last < 0) _touched.add(v);
    final n = _mesh.normals, c = _mesh.colors, t = _mesh.tangents;
    final uvs = _mesh.uvs;
    final normal = VirtualGeometryTables.packNormal(
      n[v * 3],
      n[v * 3 + 1],
      n[v * 3 + 2],
    );
    _grid.pack(
      vertices,
      _mesh.positions,
      v,
      normal.toInt(),
      c == null
          ? 0xFFFFFF
          : VirtualGeometryTables.packRgb(
              c[v * 4],
              c[v * 4 + 1],
              c[v * 4 + 2],
            ).toInt(),
      t == null
          ? 0
          : VirtualGeometryTables.packTangent(
              normal,
              t[v * 4],
              t[v * 4 + 1],
              t[v * 4 + 2],
              t[v * 4 + 3],
            ),
      uvs == null ? 0 : uvs[v * 2],
      uvs == null ? 0 : uvs[v * 2 + 1],
    );
    if (_mesh.uvs1 case final uvs1?) {
      secondUvs.add(_grid.packSecondUv(uvs1[v * 2], uvs1[v * 2 + 1]));
    }
    if (_mesh.influences case final from?) {
      const words = SkinInfluences.words;
      influences
        ..addAll(Uint32List.sublistView(from, v * words, (v + 1) * words))
        ..add(_runOf(v));
    }
    return _written[v] = _count++;
  }

  int _runOf(int v) {
    final from = _mesh.morphs;
    if (from == null || from.runs[v] == ClusterMorphs.noRun) {
      return ClusterMorphs.noRun;
    }
    return _runs[from.runs[v]] ??= () {
      final first = morphs.length ~/ ClusterMorphs.entryWords;
      ClusterMorphs.visitRun(from.entries, from.runs[v], (_, position, normal) {
        morphs
          ..add(position)
          ..add(normal);
      });
      return first;
    }();
  }

  /// Counts the entries of the morphs from [first] on instead of 0.
  void placeMorphs(int first) {
    for (
      var i = influenceWords - 1;
      i < influences.length;
      i += influenceWords
    ) {
      if (influences[i] != ClusterMorphs.noRun) influences[i] += first;
    }
  }

  void addCluster(int c) {
    final clusters = _mesh.clusters, bricks = _mesh.bricks;
    final first = clusters.firstIndex[c] ~/ 3;
    final count = clusters.indexCount[c] ~/ 3;
    if (bricks != null && bricks.clusterCount[c] > 0) {
      addVoxels(first, count, bricks.clusterVoxel[c]);
    } else {
      add(first, count);
    }
  }

  /// Packs [count] triangles of the mesh from [first] on.
  void add(int first, int count) {
    final indices = _mesh.indices;
    for (var t = first; t < first + count; t++) {
      final a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
      final i0 = _idOf(a), i1 = _idOf(b), i2 = _idOf(c);
      final low = i0 <= i1 && i0 <= i2 ? 0 : (i1 <= i2 ? 1 : 2);
      final (lowest, next, last) = switch (low) {
        0 => (i0, i1, i2),
        1 => (i1, i2, i0),
        _ => (i2, i0, i1),
      };
      assert(
        math.max(next, last) - lowest <= VirtualGeometryTables.cornerReach,
      );
      triangles
        ..add(lowest)
        ..add((next - lowest) | (last - lowest) << 14 | low << 28);
    }
  }

  /// Packs the [count] triangles of a cluster of voxels from [first] on, whose
  /// sizes start at [voxel]. Each says which corners of its square it spans.
  void addVoxels(int first, int count, int voxel) {
    for (var t = first; t < first + count; t += 2, voxel++) {
      final id = _idOf(_mesh.indices[t * 3]);
      final size = _grid.packVoxelSize(_mesh.bricks!.halfSize[voxel]);
      for (final (b, c) in const [(1, 2), (2, 3)]) {
        triangles
          ..add(id)
          ..add(0x80000000 | size << 8 | (1 + 4 * b + 16 * c));
      }
    }
  }
}

/// The grid a mesh's positions are rounded to, and the range of its texture
/// coordinates.
class _GeometryGrid {
  _GeometryGrid._(this.row, this.voxelStep);

  /// Origin and step of the positions, then of both texture channels.
  final Float32List row;

  /// The step of [packVoxelSize].
  final double voxelStep;

  static const int _cells = (1 << 21) - 1;

  factory _GeometryGrid.of(ClusterMesh mesh) {
    final p = mesh.positions;
    final row = Float32List(12);
    var extent = 0.0;
    final lo = [0.0, 0.0, 0.0];
    for (var k = 0; k < 3 && p.isNotEmpty; k++) {
      var a = p[k], b = p[k];
      for (var i = k + 3; i < p.length; i += 3) {
        if (p[i] < a) a = p[i];
        if (p[i] > b) b = p[i];
      }
      lo[k] = a;
      extent = math.max(extent, b - a);
    }
    // A power of two that most meshes share, so that meshes with a common edge
    // round its vertices alike.
    var step = 1.0 / (1 << 14);
    if (extent < 4) {
      while (step > 1e-12 && extent <= step / 2 * (_cells - 1)) {
        step /= 2;
      }
    } else {
      while (extent > step * (_cells - 1)) {
        step *= 2;
      }
    }
    for (var k = 0; k < 3; k++) {
      row[k] = (lo[k] / step).floorToDouble() * step;
    }
    row[3] = step;
    final uv = mesh.uvs;
    if (uv != null && uv.isNotEmpty) {
      for (var k = 0; k < 2; k++) {
        var a = double.infinity, b = double.negativeInfinity;
        for (var i = k; i < uv.length; i += 2) {
          final c = uv[i];
          if (c < a) a = c;
          if (c > b) b = c;
        }
        row[4 + k] = a;
        row[6 + k] = (b - a) / 65535;
      }
    }
    final uv1 = mesh.uvs1;
    if (uv1 != null && uv1.isNotEmpty) {
      for (var k = 0; k < 2; k++) {
        var a = double.infinity, b = double.negativeInfinity;
        for (var i = k; i < uv1.length; i += 2) {
          a = math.min(a, uv1[i]);
          b = math.max(b, uv1[i]);
        }
        row[8 + k] = a;
        row[10 + k] = (b - a) / 65535;
      }
    }
    var largestVoxel = 0.0;
    for (final half in mesh.bricks?.halfSize ?? const <double>[]) {
      largestVoxel = math.max(largestVoxel, half);
    }
    return _GeometryGrid._(row, largestVoxel / 65535);
  }

  /// Writes a vertex of [VirtualGeometryTables.vertices].
  void pack(
    List<int> out,
    Float32List p,
    int v,
    int normal,
    int rgb,
    int tangent,
    double u,
    double vv,
  ) {
    int at(int k) =>
        ((p[v * 3 + k] - row[k]) / row[3]).round().clamp(0, _cells);
    final x = at(0), y = at(1), z = at(2);
    out
      ..add((x | y << 21) & 0xFFFFFFFF)
      ..add((y >> 11 | z << 10) & 0xFFFFFFFF)
      ..add((normal | tangent << 24) & 0xFFFFFFFF)
      ..add((rgb | (tangent >> 8) << 24) & 0xFFFFFFFF)
      ..add(_uvWord(u, vv, 4));
  }

  int packVoxelSize(double half) =>
      voxelStep <= 0 ? 0 : (half / voxelStep).round().clamp(0, 65535);

  int packSecondUv(double u, double v) => _uvWord(u, v, 8);

  int _uvWord(double u, double v, int from) {
    int at(double c, int k) => row[from + 2 + k] <= 0
        ? 0
        : ((c - row[from + k]) / row[from + 2 + k]).round().clamp(0, 65535);
    return at(u, 0) | at(v, 1) << 16;
  }
}
