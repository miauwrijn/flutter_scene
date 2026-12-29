import 'dart:math' as math;
import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/virtual_geometry/format/voxel_bricks.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_clusters.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_groups.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';

/// Builds the levels of a cloud of small separate pieces, such as foliage.
///
/// [bakeClusterMesh] simplifies by collapsing edges, and loose leaves share
/// none. This bake makes them fewer instead: each leaf merges with its nearest
/// neighbor into one of their combined area, so the whole stays as dense, and
/// from a set size on voxels take their place.
///
/// [leafOfTriangle] says which leaf each triangle belongs to. [colors] are four
/// floats a vertex. [twigOfTriangle] marks triangles that are not leaves, which
/// leave at the first coarser level.
///
/// [exposureOfTriangle], from 0 to 1, says how much of a leaf is seen from
/// outside. Hidden leaves go first, and no voxel is made where all are below
/// [minExposure]. A voxel whose leaves cover less than [minVoxelCoverage] of
/// its face gives them to a neighbor.
///
/// A leaf grows to at most [maxGrowth] times its size. Voxels take over once
/// the leaves of a group have grown [voxelFromGrowth] times. [leafCoverage] is
/// the share of a leaf's triangles that its cutout leaves. The finest voxels
/// are [voxelSize] wide, or half a leaf, or larger until there are at most
/// [voxelsPerTriangle] for each triangle they replace, and the largest are
/// [maxVoxelShare] of the radius of the whole. The errors it writes are
/// [errorScale] times the real ones.
ClusterMesh bakeAggregateMesh({
  required Float32List positions,
  required Float32List normals,
  required Uint32List indices,
  required Uint32List leafOfTriangle,
  Float32List? uvs,
  Float32List? colors,
  Uint8List? twigOfTriangle,
  Float32List? exposureOfTriangle,
  double maxGrowth = 2.0,
  double voxelFromGrowth = double.infinity,
  double? voxelSize,
  double voxelsPerTriangle = 0.25,
  double maxVoxelShare = 1 / 3,
  double minExposure = 0.5,
  double minVoxelCoverage = 0,
  double leafCoverage = 1.0,
  int maxTrianglesPerCluster = 128,
  int maxClustersPerGroup = 8,
  int maxLevels = 16,
  bool simplifyRoot = false,
  double errorScale = 1.0,
}) => bakeAggregateAssembly(
  positions: positions,
  normals: normals,
  indices: indices,
  leafOfTriangle: leafOfTriangle,
  uvs: uvs,
  colors: colors,
  twigOfTriangle: twigOfTriangle,
  exposureOfTriangle: exposureOfTriangle,
  maxGrowth: maxGrowth,
  voxelFromGrowth: voxelFromGrowth,
  voxelSize: voxelSize,
  voxelsPerTriangle: voxelsPerTriangle,
  maxVoxelShare: maxVoxelShare,
  minExposure: minExposure,
  minVoxelCoverage: minVoxelCoverage,
  leafCoverage: leafCoverage,
  maxTrianglesPerCluster: maxTrianglesPerCluster,
  maxClustersPerGroup: maxClustersPerGroup,
  maxLevels: maxLevels,
  simplifyRoot: simplifyRoot,
  errorScale: errorScale,
).mesh;

/// [bakeAggregateMesh] for an assembly, a part placed many times.
/// [partOfTriangle] says which placement each triangle is.
///
/// Level 0 is grouped by whole placements, and `partGroups` holds the sphere
/// and error of each one's group, `x, y, z, radius, error`. The placement is
/// drawn where that error is too large for the screen and the mesh where it is
/// not, so the two never overlap.
///
/// [dropSource] leaves level 0 out.
({ClusterMesh mesh, Float32List partGroups}) bakeAggregateAssembly({
  required Float32List positions,
  required Float32List normals,
  required Uint32List indices,
  required Uint32List leafOfTriangle,
  Uint32List? partOfTriangle,
  Float32List? uvs,
  Float32List? colors,
  Uint8List? twigOfTriangle,
  Float32List? exposureOfTriangle,
  double maxGrowth = 2.0,
  double voxelFromGrowth = double.infinity,
  double? voxelSize,
  double voxelsPerTriangle = 0.25,
  double maxVoxelShare = 1 / 3,
  double minExposure = 0.5,
  double minVoxelCoverage = 0,
  double leafCoverage = 1.0,
  int maxTrianglesPerCluster = 128,
  int maxClustersPerGroup = 8,
  int maxLevels = 16,
  bool simplifyRoot = false,
  bool dropSource = false,
  double errorScale = 1.0,
}) {
  final bake =
      _FoliageBake(
          positions,
          normals,
          indices,
          leafOfTriangle,
          uvs,
          colors,
          maxTrianglesPerCluster,
          maxClustersPerGroup,
          maxLevels,
          twigOfTriangle,
          maxGrowth,
          exposureOfTriangle,
          voxelFromGrowth,
          simplifyRoot,
        )
        ..leafCoverage = leafCoverage
        ..partOf = partOfTriangle
        ..dropSource = dropSource
        ..voxelSize = voxelSize
        ..voxelsPerTriangle = voxelsPerTriangle
        ..maxVoxelShare = maxVoxelShare
        ..minExposure = minExposure
        ..minVoxelCoverage = minVoxelCoverage
        ..errorScale = errorScale;
  final mesh = bake.run();
  return (mesh: mesh, partGroups: bake.partGroups);
}

class _Leaf {
  _Leaf(this.verts, this.tris, this.cx, this.cy, this.cz, this.area, this.r);

  /// Its vertices and triangles, as ids into the output vertex arrays.
  final Int32List verts;
  final Int32List tris;
  final double cx, cy, cz, r;

  /// The area it covers.
  double area;
  int morton = 0;

  /// Not a leaf (see `twigOfTriangle`).
  bool twig = false;

  /// How much it has grown since level 0, linear.
  double scale = 1;

  /// How much of it is seen from outside, 0 to 1.
  double exposure = 1;

  /// Its placement (see [bakeAggregateAssembly]), or -1.
  int part = -1;

  /// A voxel's side, or 0 for a leaf.
  double cell = 0;

  /// A voxel's normal spread, 0..1 (see `_FoliageBake._voxelize`).
  double spread = 0;

  /// A voxel's cell in the grid of its level.
  int ix = 0, iy = 0, iz = 0;
}

class _Vox {
  _Vox(this.ix, this.iy, this.iz);
  final int ix, iy, iz;
  double area = 0, cx = 0, cy = 0, cz = 0;
  double nx = 0, ny = 0, nz = 0, r = 0, g = 0, b = 0, weight = 0;
  double alpha = 0, exposure = -1;

  /// A place on the texture of its most exposed leaf.
  double u = 0, v = 0;

  /// Adds the leaves of [other].
  void take(_Vox other) {
    area += other.area;
    cx += other.cx;
    cy += other.cy;
    cz += other.cz;
    nx += other.nx;
    ny += other.ny;
    nz += other.nz;
    weight += other.weight;
    r += other.r;
    g += other.g;
    b += other.b;
    alpha += other.alpha;
    if (other.exposure > exposure) {
      exposure = other.exposure;
      u = other.u;
      v = other.v;
    }
  }
}

class _Cluster {
  _Cluster(this.leaves);
  final List<_Leaf> leaves;
  int id = -1;
}

class _FoliageBake {
  _FoliageBake(
    this.srcPositions,
    this.srcNormals,
    this.srcIndices,
    this.leafOf,
    this.srcUvs,
    this.srcColors,
    this.maxTris,
    this.maxClusters,
    this.maxLevels,
    this.twigOf,
    this.maxGrowth,
    this.exposureOf,
    this.voxelFrom,
    this.simplifyRoot,
  );

  /// Whether a level that fits in one cluster is simplified further.
  final bool simplifyRoot;

  /// The growth at which a group's leaves become voxels.
  final double voxelFrom;

  final Float32List? exposureOf;

  final Uint8List? twigOf;
  final double maxGrowth;

  final Float32List srcPositions, srcNormals;
  final Uint32List srcIndices, leafOf;
  final Float32List? srcUvs, srcColors;
  final int maxTris, maxClusters, maxLevels;

  final _F pos = _F(), nrm = _F(), uv = _F(), col = _F();

  double leafCoverage = 1;
  double? voxelSize;
  double voxelsPerTriangle = 0.25;
  double maxVoxelShare = 1 / 3;
  double minExposure = 0.5;
  double minVoxelCoverage = 0;

  /// What the errors are multiplied by as they are written.
  double errorScale = 1;

  /// Whether the mesh is built without level 0 ([bakeAggregateAssembly]).
  bool dropSource = false;

  /// Per triangle its part ([bakeAggregateAssembly]), or null.
  Uint32List? partOf;

  /// Per part: its level-0 group's sphere and error (5 floats).
  Float32List partGroups = Float32List(0);
  final _U idx = _U();

  // The cluster table, appended level by level.
  final _U firstIndex = _U(), indexCount = _U(), sourcePart = _U();
  final _F bounds = _F(), lodSphere = _F(), lodError = _F();
  final _F parentSphere = _F(), parentError = _F();
  final List<int> level = [];

  // The bricks, per cluster and then per brick.
  final _U brickClusterFirst = _U(), brickClusterCount = _U();
  final _F brickOrigin = _F();
  final _U brickMask = _U();
  final List<int> brickFirstVoxel = [];
  final _U brickClusterVoxel = _U();
  final _F voxelHalf = _F();

  // The group table.
  final List<List<int>> groupMembers = [];
  final List<List<int>> groupOutputs = [];
  final _F groupSphere = _F(), groupError = _F();
  final List<int> groupLevel = [];

  final List<int> levelStart = [], levelCount = [];
  final List<double> levelError = [];

  double _minX = 0, _minY = 0, _minZ = 0, _span = 1;

  ClusterMesh run() {
    final leaves = _sourceLeaves();
    _level0Count = pos.length ~/ 3;
    if (leaves.isEmpty) return _build();
    // Parts: level 0 in whole parts, a group a run of them (see
    // [bakeAggregateAssembly]).
    final byParts = partOf != null ? _partGroups(leaves) : null;
    var clusters = byParts == null
        ? _cluster(leaves, 0, null, 0)
        : [for (final g in byParts.groups) ...g];
    // Voxels grow no larger than a share of the whole.
    final maxCell = maxVoxelShare * _span * 0.5;
    var l = 0;
    while ((clusters.length > 1 || simplifyRoot) && l + 1 < maxLevels) {
      var cell = 0.0;
      for (final c in clusters) {
        for (final leaf in c.leaves) {
          cell = math.max(cell, leaf.cell);
        }
      }
      if (cell > 0 && cell * math.sqrt2 > maxCell) break;
      final before = _triangles(clusters);
      final next = <_Cluster>[];
      final groups = l == 0 && byParts != null
          ? byParts.groups
          : [
              for (var g = 0; g * maxClusters < clusters.length; g++)
                clusters.sublist(
                  g * maxClusters,
                  math.min(clusters.length, (g + 1) * maxClusters),
                ),
            ];
      for (final members in groups) {
        next.addAll(_simplifyGroup(members, l));
      }
      if (l == 0 && byParts != null) {
        // Each part's group: the first groups booked, in order.
        final out = Float32List(byParts.partCount * 5);
        for (var g = 0; g < byParts.groups.length; g++) {
          for (final p in byParts.partsOf[g]) {
            for (var k = 0; k < 4; k++) {
              out[p * 5 + k] = groupSphere[g * 4 + k];
            }
            out[p * 5 + 4] = groupError[g];
          }
        }
        partGroups = out;
      }
      levelStart.add(firstIndex.length - next.length);
      levelCount.add(next.length);
      levelError.add(_maxErrorOf(next));
      l++;
      clusters = next;
      // A level that did not shrink is the last, and its clusters are roots.
      if (_triangles(clusters) > before * 0.95) break;
    }
    // Whatever the last level is, nothing replaces it.
    for (final c in clusters) {
      parentError[c.id] = double.infinity;
      for (var k = 0; k < 4; k++) {
        parentSphere[c.id * 4 + k] = lodSphere[c.id * 4 + k];
      }
    }
    return _build();
  }

  // --- Level 0 -------------------------------------------------------------

  List<_Leaf> _sourceLeaves() {
    final tris = srcIndices.length ~/ 3;
    // The triangles by leaf, by a counting sort over the leaf ids.
    var top = -1;
    for (var t = 0; t < tris; t++) {
      top = math.max(top, leafOf[t]);
    }
    final first = Int32List(top + 2);
    for (var t = 0; t < tris; t++) {
      first[leafOf[t] + 1]++;
    }
    for (var k = 0; k <= top; k++) {
      first[k + 1] += first[k];
    }
    final byLeaf = Int32List(tris);
    final next = Int32List.fromList(first);
    for (var t = 0; t < tris; t++) {
      byLeaf[next[leafOf[t]]++] = t;
    }
    // Per source vertex the piece that last copied it, plus one, and the copy.
    final sources = srcPositions.length ~/ 3;
    final copiedBy = Int32List(sources), copy = Int32List(sources);
    final verts = <int>[];
    // Level 0's vertices stay where they are ([_F.base]): [from] names the
    // source of each.
    final from = _U()..reserve(sources);
    pos.base(srcPositions, 3, from);
    nrm.base(srcNormals, 3, from);
    final u = srcUvs, c = srcColors;
    if (u != null) uv.base(u, 2, from);
    if (c != null) col.base(c, 4, from);
    idx.reserve(srcIndices.length + srcIndices.length ~/ 8);
    var x0 = double.infinity, y0 = double.infinity, z0 = double.infinity;
    var x1 = double.negativeInfinity, y1 = double.negativeInfinity;
    var z1 = double.negativeInfinity;
    for (var i = 0; i < srcPositions.length; i += 3) {
      x0 = math.min(x0, srcPositions[i]);
      y0 = math.min(y0, srcPositions[i + 1]);
      z0 = math.min(z0, srcPositions[i + 2]);
      x1 = math.max(x1, srcPositions[i]);
      y1 = math.max(y1, srcPositions[i + 1]);
      z1 = math.max(z1, srcPositions[i + 2]);
    }
    _minX = x0;
    _minY = y0;
    _minZ = z0;
    _span = math.max(1e-6, math.max(x1 - x0, math.max(y1 - y0, z1 - z0)));
    final leaves = <_Leaf>[];
    // A leaf that no cluster can hold is cut into several.
    final pieces = [
      for (var key = 0; key <= top; key++)
        for (var at = first[key]; at < first[key + 1]; at += maxTris)
          (at, math.min(at + maxTris, first[key + 1])),
    ];
    for (final (piece, (start, end)) in pieces.indexed) {
      final ts = Int32List.sublistView(byLeaf, start, end);
      verts.clear();
      final out = Int32List(ts.length * 3);
      for (var i = 0; i < ts.length; i++) {
        for (var k = 0; k < 3; k++) {
          final v = srcIndices[ts[i] * 3 + k];
          if (copiedBy[v] != piece + 1) {
            copiedBy[v] = piece + 1;
            copy[v] = from.length;
            verts.add(from.length);
            from.add(v);
          }
          out[i * 3 + k] = copy[v];
        }
      }
      // (A needle, one triangle of its own three vertices: one list.)
      final own = ts.length == 1 && verts.length == 3
          ? out
          : Int32List.fromList(verts);
      final leaf = _leafOf(own, out);
      final parts = partOf;
      if (parts != null) leaf.part = parts[ts.first];
      final twigs = twigOf;
      leaf.twig = twigs != null && twigs[ts.first] != 0;
      if (!leaf.twig) leaf.area *= leafCoverage;
      final exposure = exposureOf;
      if (exposure != null) {
        var e = 0.0;
        for (final t in ts) {
          e += exposure[t];
        }
        leaf.exposure = (e / ts.length).clamp(0.0, 1.0);
      }
      leaves.add(leaf);
    }
    return leaves;
  }

  _Leaf _leafOf(Int32List verts, Int32List tris) {
    var area = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    for (var i = 0; i < tris.length; i += 3) {
      final a = tris[i] * 3, b = tris[i + 1] * 3, c = tris[i + 2] * 3;
      final ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1];
      final uz = pos[b + 2] - pos[a + 2];
      final vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1];
      final vz = pos[c + 2] - pos[a + 2];
      final nx = uy * vz - uz * vy, ny = uz * vx - ux * vz;
      final nz = ux * vy - uy * vx;
      final ta = 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz);
      area += ta;
      cx += (pos[a] + pos[b] + pos[c]) / 3 * ta;
      cy += (pos[a + 1] + pos[b + 1] + pos[c + 1]) / 3 * ta;
      cz += (pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3 * ta;
    }
    if (area > 0) {
      cx /= area;
      cy /= area;
      cz /= area;
    } else {
      final v = verts[0] * 3;
      cx = pos[v];
      cy = pos[v + 1];
      cz = pos[v + 2];
    }
    var r = 0.0;
    for (final v in verts) {
      final dx = pos[v * 3] - cx, dy = pos[v * 3 + 1] - cy;
      final dz = pos[v * 3 + 2] - cz;
      r = math.max(r, math.sqrt(dx * dx + dy * dy + dz * dz));
    }
    final leaf = _Leaf(verts, tris, cx, cy, cz, area, r);
    leaf.morton = _morton(cx, cy, cz);
    return leaf;
  }

  int _morton(double x, double y, double z) {
    int q(double v, double lo) =>
        (((v - lo) / _span) * 1023).floor().clamp(0, 1023);
    int spread(int v) {
      var r = 0;
      for (var b = 0; b < 10; b++) {
        r |= ((v >> b) & 1) << (3 * b);
      }
      return r;
    }

    return spread(q(x, _minX)) |
        spread(q(y, _minY)) << 1 |
        spread(q(z, _minZ)) << 2;
  }

  // --- Clusters --------------------------------------------------------------

  /// Cuts [leaves] into clusters of whole leaves in Morton order and adds them
  /// at level [lvl]. [sphere] and [error] are those of the group that made
  /// them, or null at level 0. Level 0 of an assembly is grouped by whole
  /// placements.
  ({List<List<_Cluster>> groups, List<List<int>> partsOf, int partCount})
  _partGroups(List<_Leaf> leaves) {
    final byPart = <int, List<_Leaf>>{};
    var partCount = 0;
    for (final l in leaves) {
      (byPart[l.part] ??= []).add(l);
      partCount = math.max(partCount, l.part + 1);
    }
    double cx(List<_Leaf> ls) {
      var a = 0.0;
      for (final l in ls) {
        a += l.morton;
      }
      return a / ls.length;
    }

    final parts = byPart.keys.toList()
      ..sort((a, b) => cx(byPart[a]!).compareTo(cx(byPart[b]!)));
    final budget = maxClusters * maxTris;
    final groupsLeaves = <List<_Leaf>>[];
    final partsOf = <List<int>>[];
    var current = <_Leaf>[];
    var currentParts = <int>[];
    var tris = 0;
    for (final p in parts) {
      final ls = byPart[p]!;
      var n = 0;
      for (final l in ls) {
        n += l.tris.length ~/ 3;
      }
      if (current.isNotEmpty && tris + n > budget) {
        groupsLeaves.add(current);
        partsOf.add(currentParts);
        current = <_Leaf>[];
        currentParts = <int>[];
        tris = 0;
      }
      current.addAll(ls);
      currentParts.add(p);
      tris += n;
    }
    if (current.isNotEmpty) {
      groupsLeaves.add(current);
      partsOf.add(currentParts);
    }
    levelStart.add(firstIndex.length);
    final groups = <List<_Cluster>>[];
    var count = 0;
    for (final ls in groupsLeaves) {
      final g = _cluster(ls, 0, null, 0, startLevel: false);
      groups.add(g);
      count += g.length;
    }
    levelCount.add(count);
    levelError.add(0);
    return (groups: groups, partsOf: partsOf, partCount: partCount);
  }

  List<_Cluster> _cluster(
    List<_Leaf> leaves,
    int lvl,
    List<double>? sphere,
    double error, {
    bool startLevel = true,
  }) {
    leaves.sort((a, b) => a.morton.compareTo(b.morton));
    final out = <_Cluster>[];
    var current = <_Leaf>[];
    var tris = 0;
    for (final leaf in leaves) {
      final n = leaf.tris.length ~/ 3;
      if (current.isNotEmpty && tris + n > maxTris) {
        out.add(_Cluster(current));
        current = <_Leaf>[];
        tris = 0;
      }
      current.add(leaf);
      tris += n;
    }
    if (current.isNotEmpty) out.add(_Cluster(current));
    if (lvl == 0 && startLevel) levelStart.add(firstIndex.length);
    for (final c in out) {
      _emit(c, lvl, sphere, error);
    }
    if (lvl == 0 && startLevel) {
      levelCount.add(out.length);
      levelError.add(0);
    }
    return out;
  }

  void _emit(_Cluster c, int lvl, List<double>? sphere, double error) {
    c.id = firstIndex.length;
    _bricks(c);
    firstIndex.add(idx.length);
    var n = 0;
    for (final leaf in c.leaves) {
      for (final v in leaf.tris) {
        idx.add(v);
      }
      n += leaf.tris.length;
    }
    indexCount.add(n);
    // What it is made of: 0 for leaves, 1 for merged leaves, 2 for voxels.
    sourcePart.add(
      c.leaves.every((l) => l.cell > 0)
          ? 2
          : c.leaves.any((l) => l.scale > 1.0001)
          ? 1
          : 0,
    );
    final own = _sphereOfLeaves(c.leaves);
    bounds.addAll(own);
    lodSphere.addAll(sphere ?? own);
    lodError.add(error);
    // Set when the group that contains it is simplified (or at the root).
    parentSphere.addAll(own);
    parentError.add(double.infinity);
    level.add(lvl);
  }

  /// Adds the bricks of a cluster of voxels, and puts its leaves in their
  /// order.
  void _bricks(_Cluster c) {
    brickClusterFirst.add(brickFirstVoxel.length);
    brickClusterVoxel.add(voxelHalf.length);
    // A group's leaves all become voxels of one size, or none does.
    final cell = c.leaves.isEmpty ? 0.0 : c.leaves.first.cell;
    assert(c.leaves.every((l) => l.cell == cell));
    if (cell == 0) {
      brickClusterCount.add(0);
      return;
    }
    int brickKey(_Leaf l) =>
        ((l.iz >> 2) & 0x3FF) << 20 |
        ((l.iy >> 2) & 0x3FF) << 10 |
        ((l.ix >> 2) & 0x3FF);
    int bit(_Leaf l) => VoxelBricks.bitOf(l.ix & 3, l.iy & 3, l.iz & 3);
    c.leaves.sort((a, b) {
      final k = brickKey(a).compareTo(brickKey(b));
      return k != 0 ? k : bit(a).compareTo(bit(b));
    });
    for (final l in c.leaves) {
      voxelHalf.add(l.r);
    }
    var count = 0;
    for (var i = 0; i < c.leaves.length;) {
      final key = brickKey(c.leaves[i]);
      var lo = 0, hi = 0;
      final first = i;
      for (; i < c.leaves.length && brickKey(c.leaves[i]) == key; i++) {
        final b = bit(c.leaves[i]);
        if (b < 32) {
          lo |= 1 << b;
        } else {
          hi |= 1 << (b - 32);
        }
      }
      final l = c.leaves[first];
      brickOrigin
        ..add(_minX + (l.ix >> 2) * 4 * cell)
        ..add(_minY + (l.iy >> 2) * 4 * cell)
        ..add(_minZ + (l.iz >> 2) * 4 * cell)
        ..add(cell);
      brickMask
        ..add(lo)
        ..add(hi);
      brickFirstVoxel.add(first);
      count++;
    }
    brickClusterCount.add(count);
  }

  List<double> _sphereOfLeaves(List<_Leaf> leaves) {
    var x0 = double.infinity, y0 = double.infinity, z0 = double.infinity;
    var x1 = double.negativeInfinity, y1 = double.negativeInfinity;
    var z1 = double.negativeInfinity;
    for (final l in leaves) {
      x0 = math.min(x0, l.cx - l.r);
      y0 = math.min(y0, l.cy - l.r);
      z0 = math.min(z0, l.cz - l.r);
      x1 = math.max(x1, l.cx + l.r);
      y1 = math.max(y1, l.cy + l.r);
      z1 = math.max(z1, l.cz + l.r);
    }
    final cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2;
    var r = 0.0;
    for (final l in leaves) {
      final dx = l.cx - cx, dy = l.cy - cy, dz = l.cz - cz;
      r = math.max(r, math.sqrt(dx * dx + dy * dy + dz * dz) + l.r);
    }
    return [cx, cy, cz, r];
  }

  // --- A group, halved ------------------------------------------------------

  List<_Cluster> _simplifyGroup(List<_Cluster> members, int lvl) {
    // The group's sphere encloses its members' LOD spheres, so the projected
    // error only grows going up.
    var x0 = double.infinity, y0 = double.infinity, z0 = double.infinity;
    var x1 = double.negativeInfinity, y1 = double.negativeInfinity;
    var z1 = double.negativeInfinity;
    var memberError = 0.0;
    for (final m in members) {
      final o = m.id * 4;
      final r = lodSphere[o + 3];
      x0 = math.min(x0, lodSphere[o] - r);
      y0 = math.min(y0, lodSphere[o + 1] - r);
      z0 = math.min(z0, lodSphere[o + 2] - r);
      x1 = math.max(x1, lodSphere[o] + r);
      y1 = math.max(y1, lodSphere[o + 1] + r);
      z1 = math.max(z1, lodSphere[o + 2] + r);
      memberError = math.max(memberError, lodError[m.id]);
    }
    final gx = (x0 + x1) / 2, gy = (y0 + y1) / 2, gz = (z0 + z1) / 2;
    var gr = 0.0;
    for (final m in members) {
      final o = m.id * 4;
      final dx = lodSphere[o] - gx, dy = lodSphere[o + 1] - gy;
      final dz = lodSphere[o + 2] - gz;
      gr = math.max(
        gr,
        math.sqrt(dx * dx + dy * dy + dz * dz) + lodSphere[o + 3],
      );
    }

    final all = [for (final m in members) ...m.leaves];
    // Twigs leave now and do not count toward the area kept.
    final leaves = [
      for (final l in all)
        if (!l.twig) l,
    ]..sort((a, b) => a.morton.compareTo(b.morton));
    // First each leaf becomes a four-triangle oval of its own area and facing,
    // unless a cutout gives it its shape.
    // The triangles its outline costs are better spent on more leaves.
    if (voxelFrom > 1 &&
        leafCoverage == 1 &&
        leaves.any((l) => l.cell == 0 && l.tris.length > 12)) {
      final kept = [for (final l in leaves) _diamond(l)];
      final shapes = [for (final l in leaves) l.r * 0.35]..sort();
      final shape = shapes.isEmpty
          ? 0.0
          : shapes[((shapes.length - 1) * 0.9).round()];
      return _finishGroup(
        members,
        lvl,
        [gx, gy, gz, gr],
        math.max(memberError, shape),
        kept,
      );
    }
    // Once grown far enough, the group's leaves become voxels.
    if (voxelFrom.isFinite && leaves.isNotEmpty) {
      final scales = [
        for (final l in leaves) l.cell > 0 ? double.infinity : l.scale,
      ]..sort();
      if (scales[scales.length ~/ 2] >= voxelFrom ||
          leaves.any((l) => l.cell > 0)) {
        var cell = 0.0;
        for (final l in leaves) {
          cell = math.max(cell, l.cell);
        }
        if (cell > 0) {
          // Half the faces a level, as every other level halves: a box's
          // faces go with the square of its side.
          cell *= math.sqrt2;
        } else {
          // Voxels start small enough that their error continues where the
          // leaves' ends.
          final sizes = [for (final l in leaves) l.r]..sort();
          cell = math.max(
            voxelSize ?? sizes[sizes.length ~/ 2],
            // The grid has 1024 cells to a side.
            _span / 1000,
          );
        }
        final first = !leaves.any((l) => l.cell > 0);
        final allowed = first ? voxelsPerTriangle : 0.25;
        // The cell grows until at least half the triangles are gone. A leaf
        // counts as four however finely it is modeled, since the voxels stand
        // for what it covers.
        var tris = 0;
        for (final l in leaves) {
          tris += math.min(l.tris.length ~/ 3, 4);
        }
        var voxels = _voxelize(leaves, cell);
        for (
          var tries = 0;
          tries < 32 && voxels.length * 2 > tris * 2 * allowed;
          tries++
        ) {
          _dropVertices(voxels);
          // As many steps of the square root of two as the excess asks for at
          // once.
          final excess = voxels.length / math.max(1.0, tris * allowed);
          final steps = (math.log(excess) / math.ln2).floor().clamp(1, 8);
          cell *= math.pow(math.sqrt2, steps).toDouble();
          tries += steps - 1;
          voxels = _voxelize(leaves, cell);
        }
        return _finishGroup(
          members,
          lvl,
          [gx, gy, gz, gr],
          math.max(memberError, cell),
          voxels,
        );
      }
    }
    // Each leaf merges with its nearest neighbor into one of their combined
    // area at their weighted center. The error is how far either moved and how
    // far its edge grew.
    final n = leaves.length;
    final partner = Int32List(n)..fillRange(0, n, -1);
    {
      // Pairs by distance, nearest first, each leaf taken once.
      final pairs = <(double, int, int)>[];
      for (var i = 0; i < n; i++) {
        final a = leaves[i];
        for (var j = i + 1; j < n; j++) {
          final b = leaves[j];
          final dx = a.cx - b.cx, dy = a.cy - b.cy, dz = a.cz - b.cz;
          pairs.add((dx * dx + dy * dy + dz * dz, i, j));
        }
      }
      pairs.sort((p, q) => p.$1.compareTo(q.$1));
      for (final (d2, i, j) in pairs) {
        if (partner[i] >= 0 || partner[j] >= 0) continue;
        // Only near neighbors pair up. The others stay as they are.
        final reach = 1.5 * (leaves[i].r + leaves[j].r);
        if (d2 > reach * reach) continue;
        partner[i] = j;
        partner[j] = i;
      }
    }
    var top = 1e-6;
    for (final l in leaves) {
      top = math.max(top, l.exposure);
    }
    final kept = <_Leaf>[];
    final errors = <double>[];
    for (var i = 0; i < n; i++) {
      final j = partner[i];
      if (j >= 0 && j < i) continue; // merged with an earlier one
      final a = leaves[i];
      if (j < 0) {
        kept.add(a);
        continue;
      }
      final b = leaves[j];
      // The more exposed one's shape carries the pair.
      final keep = b.exposure > a.exposure ? b : a;
      final other = identical(keep, a) ? b : a;
      final area = a.area + b.area;
      final g = math.max(
        1.0,
        math.min(
          math.sqrt(area / math.max(keep.area, 1e-12)),
          maxGrowth / keep.scale,
        ),
      );
      final wa = a.area / math.max(area, 1e-12), wb = 1 - wa;
      final cx = a.cx * wa + b.cx * wb;
      final cy = a.cy * wa + b.cy * wb;
      final cz = a.cz * wa + b.cz * wb;
      kept.add(_grown(keep, g, other, center: (cx, cy, cz)));
      double dist(_Leaf l) => math.sqrt(
        (l.cx - cx) * (l.cx - cx) +
            (l.cy - cy) * (l.cy - cy) +
            (l.cz - cz) * (l.cz - cz),
      );
      // The farther of the two from the merged leaf, or how far its edge grew,
      // weighted by how much of the pair can be seen.
      final seen = math.max(a.exposure, b.exposure) / top;
      // Area that growth could not keep counts as a leaf gone.
      final lost = math.max(0.0, 1 - keep.area * g * g / area);
      final deviation = math.max(
        math.max(dist(a), dist(b)),
        math.max(keep.r * (g - 1), other.r * 2 * math.sqrt(lost)),
      );
      errors.add(deviation * (0.5 + 0.5 * seen));
    }
    errors.sort();
    // The worst one, so that no leaf changes by more than the error says.
    final step = errors.isEmpty ? 0.0 : errors.last;
    return _finishGroup(
      members,
      lvl,
      [gx, gy, gz, gr],
      math.max(memberError, step),
      kept,
    );
  }

  /// Books the group (its sphere, [error], members) and clusters [kept] as
  /// its outputs at the next level.
  List<_Cluster> _finishGroup(
    List<_Cluster> members,
    int lvl,
    List<double> sphere,
    double error,
    List<_Leaf> kept,
  ) {
    groupMembers.add([for (final m in members) m.id]);
    groupSphere.addAll(sphere);
    groupError.add(error);
    groupLevel.add(lvl);
    for (final m in members) {
      parentError[m.id] = error;
      for (var k = 0; k < 4; k++) {
        parentSphere[m.id * 4 + k] = sphere[k];
      }
    }
    final outputs = _cluster(kept, lvl + 1, sphere, error, startLevel: false);
    groupOutputs.add([for (final c in outputs) c.id]);
    return outputs;
  }

  /// Takes back the vertices of [voxels], which were the last ones added.
  void _dropVertices(List<_Leaf> voxels) {
    if (voxels.isEmpty) return;
    var first = voxels.first.verts.first;
    for (final v in voxels) {
      for (final i in v.verts) {
        if (i < first) first = i;
      }
    }
    pos.length = first * 3;
    nrm.length = first * 3;
    if (srcUvs != null) uv.length = first * 2;
    if (srcColors != null) col.length = first * 4;
  }

  List<_Leaf> _voxelize(List<_Leaf> leaves, double cell) {
    final cells = <int, _Vox>{};
    int keyOf(int ix, int iy, int iz) =>
        (ix & 0x3FF) | (iy & 0x3FF) << 10 | (iz & 0x3FF) << 20;
    // A leaf's area goes into every cell it covers, by points spread over its
    // triangles. A voxel is smaller than the cell and goes in by its center.
    final points = <(double, double, double, double)>[];
    for (final l in leaves) {
      points.clear();
      var u = 0.0, v = 0.0;
      if (srcUvs != null) {
        for (final i in l.verts) {
          u += uv[i * 2] / l.verts.length;
          v += uv[i * 2 + 1] / l.verts.length;
        }
      }
      if (l.cell > 0) {
        points.add((l.cx, l.cy, l.cz, math.max(l.area, 1e-9)));
      } else {
        var triTotal = 0.0;
        final tris = l.tris;
        final triAreas = Float64List(tris.length ~/ 3);
        for (var i = 0; i < tris.length; i += 3) {
          final a = tris[i] * 3, b = tris[i + 1] * 3, c = tris[i + 2] * 3;
          final ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1];
          final uz = pos[b + 2] - pos[a + 2];
          final vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1];
          final vz = pos[c + 2] - pos[a + 2];
          final nx = uy * vz - uz * vy, ny = uz * vx - ux * vz;
          final nz = ux * vy - uy * vx;
          triAreas[i ~/ 3] = 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz);
          triTotal += triAreas[i ~/ 3];
        }
        final scale = triTotal > 0 ? l.area / triTotal : 0.0;
        for (var i = 0; i < tris.length; i += 3) {
          final ta = triAreas[i ~/ 3];
          if (ta <= 0) continue;
          // A k by k lattice, spaced under half a cell.
          final k = math.sqrt(ta / (cell * cell * 0.25)).ceil().clamp(1, 24);
          final a = tris[i] * 3, b = tris[i + 1] * 3, c = tris[i + 2] * 3;
          final each = ta * scale / (k * k);
          for (var p = 0; p < k; p++) {
            for (var q = 0; q < k - p; q++) {
              // Two triangles of the lattice cell (one at the edge).
              for (final (fu, fv, last) in [
                ((p + 1 / 3) / k, (q + 1 / 3) / k, false),
                ((p + 2 / 3) / k, (q + 2 / 3) / k, true),
              ]) {
                if (last && p + q + 1 >= k) continue;
                final fw = 1 - fu - fv;
                points.add((
                  pos[a] * fw + pos[b] * fu + pos[c] * fv,
                  pos[a + 1] * fw + pos[b + 1] * fu + pos[c + 1] * fv,
                  pos[a + 2] * fw + pos[b + 2] * fu + pos[c + 2] * fv,
                  each,
                ));
              }
            }
          }
        }
        if (points.isEmpty) {
          points.add((l.cx, l.cy, l.cz, math.max(l.area, 1e-9)));
        }
      }
      for (final (px, py, pz, a) in points) {
        final ix = ((px - _minX) / cell).floor();
        final iy = ((py - _minY) / cell).floor();
        final iz = ((pz - _minZ) / cell).floor();
        final vox = cells.putIfAbsent(
          keyOf(ix, iy, iz),
          () => _Vox(ix, iy, iz),
        );
        vox.area += a;
        vox.cx += px * a;
        vox.cy += py * a;
        vox.cz += pz * a;
        final w = a / l.verts.length;
        // A voxel of voxels carries its own spread on: its normal counts
        // shortened by it, so the spread compounds level to level.
        final keep = l.cell > 0 ? 1 - l.spread : 1.0;
        for (final i in l.verts) {
          var nx = nrm[i * 3], ny = nrm[i * 3 + 1], nz = nrm[i * 3 + 2];
          final nl = math.sqrt(nx * nx + ny * ny + nz * nz);
          if (nl > 1e-9) {
            nx /= nl;
            ny /= nl;
            nz /= nl;
          }
          vox.nx += nx * w * keep;
          vox.ny += ny * w * keep;
          vox.nz += nz * w * keep;
          vox.weight += w;
          if (srcColors != null) {
            vox.r += col[i * 4] * w;
            vox.g += col[i * 4 + 1] * w;
            vox.b += col[i * 4 + 2] * w;
            vox.alpha += col[i * 4 + 3] * w;
          }
        }
        if (l.exposure >= vox.exposure) {
          vox
            ..exposure = l.exposure
            ..u = u
            ..v = v;
        }
      }
    }
    _mergeFaint(cells, cell, keyOf);
    final out = <_Leaf>[];
    for (final v in cells.values) {
      // Nothing outside sees a voxel deep inside.
      if (v.exposure < minExposure) continue;
      final a = v.area;
      final cx = v.cx / a, cy = v.cy / a, cz = v.cz / a;
      // Leaves at every angle show half their area on average and overlap, so a
      // cell of side c with leaf area a covers 1 - exp(-a / 2c^2) of its face.
      final opacity = 1 - math.exp(-0.5 * a / (cell * cell));
      final h = 0.5 * cell * math.sqrt(opacity).clamp(0.2, 1.0);
      final ml = math.sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
      final spread = (1 - ml / math.max(v.weight, 1e-12)).clamp(0.0, 1.0);
      final first = pos.length ~/ 3;
      pos
        ..add(cx)
        ..add(cy)
        ..add(cz);
      if (ml > 1e-9) {
        nrm
          ..add(v.nx / ml)
          ..add(v.ny / ml)
          ..add(v.nz / ml);
      } else {
        nrm
          ..add(0)
          ..add(0)
          ..add(1);
      }
      if (srcUvs != null) {
        uv
          ..add(v.u)
          ..add(v.v);
      }
      if (srcColors != null) {
        col
          ..add(v.r / v.weight)
          ..add(v.g / v.weight)
          ..add(v.b / v.weight)
          ..add(v.alpha / v.weight);
      }
      final leaf =
          _Leaf(
              Int32List(1)..[0] = first,
              Int32List(6)..fillRange(0, 6, first),
              cx,
              cy,
              cz,
              a,
              h,
            )
            ..cell = cell
            ..spread = spread
            ..scale = double.infinity
            ..exposure = v.exposure
            ..ix = v.ix
            ..iy = v.iy
            ..iz = v.iz;
      leaf.morton = _morton(cx, cy, cz);
      out.add(leaf);
    }
    return out;
  }

  /// Moves the leaves of each voxel that covers under [minVoxelCoverage] of its
  /// face to the fullest voxel beside it.
  ///
  /// A brick costs a ray through its box wherever it is on screen, however
  /// little it holds, so a few full voxels are far cheaper than many faint ones.
  void _mergeFaint(
    Map<int, _Vox> cells,
    double cell,
    int Function(int ix, int iy, int iz) keyOf,
  ) {
    if (minVoxelCoverage <= 0) return;
    // The leaf area that covers this much, by the opacity in _voxelize.
    final least = -2 * math.log(1 - minVoxelCoverage) * cell * cell;
    final faint =
        [
          for (final entry in cells.entries)
            if (entry.value.area < least) entry,
        ]..sort((a, b) {
          final byArea = a.value.area.compareTo(b.value.area);
          return byArea != 0 ? byArea : a.key.compareTo(b.key);
        });
    for (final MapEntry(:key, value: v) in faint) {
      if (v.area >= least || v.exposure < minExposure) continue;
      _Vox? fullest;
      for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
          for (var dx = -1; dx <= 1; dx++) {
            final (x, y, z) = (v.ix + dx, v.iy + dy, v.iz + dz);
            if (x < 0 || y < 0 || z < 0 || x > 1023 || y > 1023 || z > 1023) {
              continue;
            }
            final beside = cells[keyOf(x, y, z)];
            if (beside == null ||
                identical(beside, v) ||
                beside.exposure < minExposure) {
              continue;
            }
            if (fullest == null || beside.area > fullest.area) fullest = beside;
          }
        }
      }
      if (fullest == null) continue;
      fullest.take(v);
      cells.remove(key);
    }
  }

  /// [leaf] as an oval of four triangles in its own plane, with its own area
  /// and its mean color and normal.
  _Leaf _diamond(_Leaf leaf) {
    // The leaf's plane, from its area-weighted normal.
    var nx = 0.0, ny = 0.0, nz = 0.0;
    for (var i = 0; i < leaf.tris.length; i += 3) {
      final a = leaf.tris[i] * 3, b = leaf.tris[i + 1] * 3;
      final c = leaf.tris[i + 2] * 3;
      final ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1];
      final uz = pos[b + 2] - pos[a + 2];
      final vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1];
      final vz = pos[c + 2] - pos[a + 2];
      nx += uy * vz - uz * vy;
      ny += uz * vx - ux * vz;
      nz += ux * vy - uy * vx;
    }
    var nl = math.sqrt(nx * nx + ny * ny + nz * nz);
    if (nl < 1e-12) {
      final v = leaf.verts[0] * 3;
      nx = nrm[v];
      ny = nrm[v + 1];
      nz = nrm[v + 2];
      nl = math.max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-9);
    }
    nx /= nl;
    ny /= nl;
    nz /= nl;
    // Its long axis: toward its farthest vertex, flattened into the plane.
    var ax = 0.0, ay = 0.0, az = 0.0, far = -1.0;
    for (final v in leaf.verts) {
      final dx = pos[v * 3] - leaf.cx, dy = pos[v * 3 + 1] - leaf.cy;
      final dz = pos[v * 3 + 2] - leaf.cz;
      final d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > far) {
        far = d2;
        ax = dx;
        ay = dy;
        az = dz;
      }
    }
    final along = ax * nx + ay * ny + az * nz;
    ax -= nx * along;
    ay -= ny * along;
    az -= nz * along;
    var al = math.sqrt(ax * ax + ay * ay + az * az);
    if (al < 1e-9) {
      ax = 1;
      ay = 0;
      az = 0;
      al = 1;
    }
    ax /= al;
    ay /= al;
    az /= al;
    final bx = ny * az - nz * ay, by = nz * ax - nx * az;
    final bz = nx * ay - ny * ax;
    // Half-lengths along and across, then scaled to the leaf's area.
    var ha = 1e-6, hb = 1e-6;
    for (final v in leaf.verts) {
      final dx = pos[v * 3] - leaf.cx, dy = pos[v * 3 + 1] - leaf.cy;
      final dz = pos[v * 3 + 2] - leaf.cz;
      ha = math.max(ha, (dx * ax + dy * ay + dz * az).abs());
      hb = math.max(hb, (dx * bx + dy * by + dz * bz).abs());
    }
    // The oval's six corners span 2.32 times the product of its half-lengths.
    final k = math.sqrt(math.max(leaf.area, 1e-12) / (2.32 * ha * hb));
    ha *= k;
    hb *= k;
    final texture = srcUvs == null
        ? null
        : _textureOver(leaf, (ax, ay, az), (bx, by, bz));
    // Its mean color and the first vertex's normal.
    final mean = Float64List(4);
    if (srcColors != null) {
      for (final v in leaf.verts) {
        for (var c = 0; c < 4; c++) {
          mean[c] += col[v * 4 + c];
        }
      }
      for (var c = 0; c < 4; c++) {
        mean[c] /= leaf.verts.length;
      }
    }
    final v0 = leaf.verts[0];
    final first = pos.length ~/ 3;
    // The tip, two shoulders, two hips, and the base.
    for (final (sa, sb) in const [
      (1.0, 0.0),
      (0.35, 0.85),
      (-0.3, 0.9),
      (-1.0, 0.0),
      (-0.3, -0.9),
      (0.35, -0.85),
    ]) {
      pos
        ..add(leaf.cx + ax * ha * sa + bx * hb * sb)
        ..add(leaf.cy + ay * ha * sa + by * hb * sb)
        ..add(leaf.cz + az * ha * sa + bz * hb * sb);
      nrm
        ..add(nrm[v0 * 3])
        ..add(nrm[v0 * 3 + 1])
        ..add(nrm[v0 * 3 + 2]);
      if (texture != null) {
        final (u, v) = texture(ha * sa, hb * sb);
        uv
          ..add(u)
          ..add(v);
      }
      if (srcColors != null) {
        for (var c = 0; c < 4; c++) {
          col.add(mean[c]);
        }
      }
    }
    final verts = Int32List.fromList([for (var i = 0; i < 6; i++) first + i]);
    final tris = Int32List.fromList([
      first, first + 1, first + 5, //
      first + 1, first + 2, first + 4,
      first + 1, first + 4, first + 5,
      first + 2, first + 3, first + 4,
    ]);
    final out =
        _Leaf(
            verts,
            tris,
            leaf.cx,
            leaf.cy,
            leaf.cz,
            leaf.area,
            math.max(ha, hb),
          )
          ..morton = leaf.morton
          ..scale = leaf.scale
          ..exposure = leaf.exposure;
    return out;
  }

  /// The texture coordinates of [leaf] over its plane, whose axes are [a] and
  /// [b], as the affine map that fits its vertices best. They stay within those
  /// of the leaf.
  (double, double) Function(double, double) _textureOver(
    _Leaf leaf,
    (double, double, double) a,
    (double, double, double) b,
  ) {
    final n = leaf.verts.length;
    final along = Float64List(n), across = Float64List(n);
    var ma = 0.0, mb = 0.0;
    final mean = [0.0, 0.0];
    final lo = [double.infinity, double.infinity];
    final hi = [double.negativeInfinity, double.negativeInfinity];
    for (var i = 0; i < n; i++) {
      final v = leaf.verts[i];
      final dx = pos[v * 3] - leaf.cx, dy = pos[v * 3 + 1] - leaf.cy;
      final dz = pos[v * 3 + 2] - leaf.cz;
      along[i] = dx * a.$1 + dy * a.$2 + dz * a.$3;
      across[i] = dx * b.$1 + dy * b.$2 + dz * b.$3;
      ma += along[i] / n;
      mb += across[i] / n;
      for (var k = 0; k < 2; k++) {
        final c = uv[v * 2 + k];
        mean[k] += c / n;
        lo[k] = math.min(lo[k], c);
        hi[k] = math.max(hi[k], c);
      }
    }
    // Least squares about the mean.
    var saa = 0.0, sab = 0.0, sbb = 0.0;
    final sa = [0.0, 0.0], sb = [0.0, 0.0];
    for (var i = 0; i < n; i++) {
      final da = along[i] - ma, db = across[i] - mb;
      saa += da * da;
      sab += da * db;
      sbb += db * db;
      for (var k = 0; k < 2; k++) {
        final c = uv[leaf.verts[i] * 2 + k] - mean[k];
        sa[k] += da * c;
        sb[k] += db * c;
      }
    }
    final det = saa * sbb - sab * sab;
    final isFlat = det <= 1e-9 * saa * sbb;
    return (x, y) {
      double at(int k) {
        if (isFlat) return mean[k];
        final ga = (sa[k] * sbb - sb[k] * sab) / det;
        final gb = (sb[k] * saa - sa[k] * sab) / det;
        return (mean[k] + ga * (x - ma) + gb * (y - mb)).clamp(lo[k], hi[k]);
      }

      return (at(0), at(1));
    };
  }

  /// [leaf] scaled by [s] about its center, as new vertices, with its color
  /// halfway to that of [dropped], which it now also stands for.
  _Leaf _grown(
    _Leaf leaf,
    double s,
    _Leaf? dropped, {
    (double, double, double)? center,
  }) {
    // Scaled about the leaf's own center, then moved to [center].
    final (mx, my, mz) = center ?? (leaf.cx, leaf.cy, leaf.cz);
    final hasColor = srcColors != null;
    final mix = Float64List(4);
    if (hasColor && dropped != null) {
      for (final v in dropped.verts) {
        for (var k = 0; k < 4; k++) {
          mix[k] += col[v * 4 + k];
        }
      }
      for (var k = 0; k < 4; k++) {
        mix[k] /= dropped.verts.length;
      }
    }
    final remap = <int, int>{};
    for (final v in leaf.verts) {
      final id = pos.length ~/ 3;
      remap[v] = id;
      pos
        ..add(mx + (pos[v * 3] - leaf.cx) * s)
        ..add(my + (pos[v * 3 + 1] - leaf.cy) * s)
        ..add(mz + (pos[v * 3 + 2] - leaf.cz) * s);
      nrm
        ..add(nrm[v * 3])
        ..add(nrm[v * 3 + 1])
        ..add(nrm[v * 3 + 2]);
      if (srcUvs != null) {
        uv
          ..add(uv[v * 2])
          ..add(uv[v * 2 + 1]);
      }
      if (hasColor) {
        for (var k = 0; k < 4; k++) {
          final own = col[v * 4 + k];
          // Alpha stays the leaf's own.
          col.add(dropped == null || k == 3 ? own : (own + mix[k]) / 2);
        }
      }
    }
    final tris = Int32List(leaf.tris.length);
    for (var i = 0; i < tris.length; i++) {
      tris[i] = remap[leaf.tris[i]]!;
    }
    final grown = _Leaf(
      Int32List.fromList([for (final v in leaf.verts) remap[v]!]),
      tris,
      mx,
      my,
      mz,
      leaf.area * s * s,
      leaf.r * s,
    );
    grown
      ..morton = leaf.morton
      ..scale = leaf.scale * s
      ..exposure = leaf.exposure;
    return grown;
  }

  int _triangles(List<_Cluster> clusters) {
    var n = 0;
    for (final c in clusters) {
      n += indexCount[c.id] ~/ 3;
    }
    return n;
  }

  double _maxErrorOf(List<_Cluster> clusters) {
    var e = 0.0;
    for (final c in clusters) {
      e = math.max(e, lodError[c.id]);
    }
    return e;
  }

  ClusterMesh _build() {
    // Without level 0: its vertices are left out and every later index moved
    // down past them; the trim then drops its clusters.
    final drop = dropSource && levelStart.length > 1;
    final mesh = _buildFrom(drop ? _level0Vertices : 0);
    return drop ? trimToLevel(mesh, 1) : mesh;
  }

  ClusterMesh _buildFrom(int firstVertex) {
    final members = <int>[], outputs = <int>[];
    final gStart = Uint32List(groupMembers.length);
    final gCount = Uint32List(groupMembers.length);
    final oStart = Uint32List(groupMembers.length);
    final oCount = Uint32List(groupMembers.length);
    for (var g = 0; g < groupMembers.length; g++) {
      gStart[g] = members.length;
      gCount[g] = groupMembers[g].length;
      members.addAll(groupMembers[g]);
      oStart[g] = outputs.length;
      oCount[g] = groupOutputs[g].length;
      outputs.addAll(groupOutputs[g]);
    }
    var x0 = double.infinity, y0 = double.infinity, z0 = double.infinity;
    var x1 = double.negativeInfinity, y1 = double.negativeInfinity;
    var z1 = double.negativeInfinity;
    // The extent of level 0: its vertices come first.
    final level0Vertices = srcIndices.isEmpty ? 0 : _level0Vertices;
    for (var i = 0; i < level0Vertices * 3; i += 3) {
      x0 = math.min(x0, pos[i]);
      y0 = math.min(y0, pos[i + 1]);
      z0 = math.min(z0, pos[i + 2]);
      x1 = math.max(x1, pos[i]);
      y1 = math.max(y1, pos[i + 1]);
      z1 = math.max(z1, pos[i + 2]);
    }
    if (level0Vertices == 0) {
      x0 = y0 = z0 = x1 = y1 = z1 = 0;
    }
    final bricks = brickFirstVoxel.isEmpty
        ? null
        : VoxelBricks(
            clusterFirst: brickClusterFirst.takeU32(),
            clusterCount: brickClusterCount.takeU32(),
            origin: brickOrigin.take(),
            mask: brickMask.takeU32(),
            firstVoxel: Uint8List.fromList(brickFirstVoxel),
            clusterVoxel: brickClusterVoxel.takeU32(),
            halfSize: voxelHalf.take(),
          );
    return ClusterMesh(
      bricks: bricks,
      positions: pos.take(firstVertex * 3),
      normals: nrm.take(firstVertex * 3),
      uvs: srcUvs == null ? null : uv.take(firstVertex * 2),
      colors: srcColors == null ? null : col.take(firstVertex * 4),
      indices: firstVertex == 0
          ? idx.takeU32()
          : idx.takeFrom(firstIndex[levelStart[1]], firstVertex),
      clusters: MeshClusters(
        firstIndex: firstIndex.takeU32(),
        indexCount: indexCount.takeU32(),
        bounds: bounds.take(),
        lodSphere: lodSphere.take(),
        lodError: _scaled(lodError.take()),
        parentSphere: parentSphere.take(),
        parentError: _scaled(parentError.take()),
        level: Uint8List.fromList(level),
        sourcePart: sourcePart.takeU32(),
      ),
      groups: ClusterGroups(
        clusterStart: gStart,
        clusterCount: gCount,
        clusters: Uint32List.fromList(members),
        outputStart: oStart,
        outputCount: oCount,
        outputs: Uint32List.fromList(outputs),
        sphere: groupSphere.take(),
        error: _scaled(groupError.take()),
        level: Uint8List.fromList(groupLevel),
      ),
      levelStart: Uint32List.fromList(levelStart),
      levelCount: Uint32List.fromList(levelCount),
      levelError: _scaled(Float32List.fromList(levelError)),
      bounds: Aabb3.minMax(Vector3(x0, y0, z0), Vector3(x1, y1, z1)),
      contentHash: _hash(),
    )..residentLevel = 0;
  }

  /// Vertices level 0 holds (they are written first, before any level).
  int _level0Count = 0;
  int get _level0Vertices => _level0Count;

  Float32List _scaled(Float32List errors) {
    if (errorScale == 1) return errors;
    for (var i = 0; i < errors.length; i++) {
      errors[i] *= errorScale;
    }
    return errors;
  }

  int _hash() {
    var h = 0x1505;
    void mix(int v) => h = ((h * 33) ^ v) & 0x3fffffff;
    mix(srcIndices.length);
    for (var i = 0; i < srcPositions.length; i += 97) {
      mix((srcPositions[i] * 4096).round());
    }
    mix(0xF01A6E); // foliage
    if (errorScale != 1) mix((errorScale * 65536).round());
    return h;
  }
}

/// A growable Float32 array (doubles while it grows, floats when taken),
/// its first values perhaps read out of a source array ([base]).
class _F {
  Float64List _d = Float64List(1024);

  /// How many of its own values it holds, after the base's.
  int _own = 0;

  Float32List _base = Float32List(0);
  _U? _from;
  int _width = 1;

  /// Starts with [values]' items of [width], in the order [from] names them
  /// (read when asked for: [from] may still grow, until the first [add]).
  void base(Float32List values, int width, _U from) {
    assert(_own == 0);
    _base = values;
    _width = width;
    _from = from;
  }

  int get _baseLength => (_from?.length ?? 0) * _width;

  int get length => _baseLength + _own;
  set length(int n) => _own = n - _baseLength;

  void add(double v) {
    if (_own == _d.length) {
      _d = Float64List(_d.length * 2)..setRange(0, _own, _d);
    }
    _d[_own++] = v;
  }

  void addAll(List<double> vs) {
    for (final v in vs) {
      add(v);
    }
  }

  double operator [](int i) {
    final from = _from;
    if (from == null) return _d[i];
    final own = i - from.length * _width;
    if (own >= 0) return _d[own];
    final item = i ~/ _width;
    return _base[from[item] * _width + i - item * _width];
  }

  /// (Of its own values only.)
  void operator []=(int i, double v) => _d[i - _baseLength] = v;

  /// The values from [start] on.
  Float32List take([int start = 0]) {
    final out = Float32List(length - start), based = _baseLength;
    for (var i = start; i < based; i++) {
      out[i - start] = this[i];
    }
    final at = math.max(start, based);
    out.setRange(at - start, out.length, _d, at - based);
    return out;
  }
}

class _U {
  Uint32List _d = Uint32List(1024);
  int length = 0;

  /// Room for [n], not grown into by doubling.
  void reserve(int n) {
    if (n > _d.length) _d = Uint32List(n)..setRange(0, length, _d);
  }

  void add(int v) {
    if (length == _d.length) {
      _d = Uint32List(_d.length * 2)..setRange(0, length, _d);
    }
    _d[length++] = v;
  }

  int operator [](int i) => _d[i];

  /// The same length, each value from [start] on less [by], those before 0.
  Uint32List takeFrom(int start, int by) {
    final out = Uint32List(length);
    for (var i = start; i < length; i++) {
      out[i] = _d[i] - by;
    }
    return out;
  }

  Uint32List takeU32() => Uint32List(length)..setRange(0, length, _d);
}
