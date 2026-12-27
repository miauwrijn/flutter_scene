import 'dart:math' as math;
import 'dart:typed_data';

import 'package:vector_math/vector_math_64.dart';

import 'package:scene3d/src/virtual_geometry/format/mesh_clusters.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_content_hash.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_groups.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_partition.dart';
import 'package:scene3d/src/virtual_geometry/bake/group_partition.dart';
import 'package:scene3d/src/virtual_geometry/bake/level_normals.dart';
import 'package:scene3d/src/virtual_geometry/bake/surface_distance.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_report.dart';
import 'package:scene3d/src/virtual_geometry/bake/simplify.dart';
import 'package:scene3d/src/virtual_geometry/bake/time_slice.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'package:scene3d/src/virtual_geometry/bake/attribute_seams.dart';
import 'package:scene3d/src/virtual_geometry/bake/weld_soup.dart';

/// A baked asset and what the bake did.
typedef ClusterBakeResult = ({ClusterMesh mesh, ClusterBakeReport report});

/// Builds the levels of detail of a triangle mesh.
///
/// 1. Weld it and cut it into clusters of [maxTrianglesPerCluster].
/// 2. Gather the clusters into groups of [maxClustersPerGroup] that share the
///    most boundary.
/// 3. Simplify each group to half its triangles with everything outside it
///    locked, and cut the result into clusters again.
/// 4. Weld the new level, so that boundaries locked in this round are inside a
///    group in the next, and repeat.
///
/// It stops at one cluster, at [maxLevels], or when a level hardly shrinks (see
/// [ClusterBakeReport.stalled]).
///
/// [partOfTriangle] is an id for each source triangle that every level carries
/// along.
///
/// [componentMerge] lets surfaces that are not connected merge when they are
/// this near, in multiples of a group's mean edge length (see
/// [simplifyLocked]). Off by default.
///
/// [errorBudget] is how far one level may move the surface, also in multiples
/// of the mean edge length. A group that cannot be halved within it stops
/// early.
ClusterBakeResult bakeClusterMesh(
  Float32List positions,
  Uint32List indices, {
  Float32List? uvs,
  Float32List? uvs1,
  Float32List? colors,
  Float32List? tangents,
  Float32List? normals,
  bool lockOpenEdges = true,
  Uint32List? partOfTriangle,
  int maxTrianglesPerCluster = 128,
  int maxClustersPerGroup = 8,
  double creaseAngle = 20 * math.pi / 180,
  double weldEpsilon = 1e-4,
  double componentMerge = 0,
  double errorBudget = 0.5,
  int maxLevels = 16,
}) {
  final bake = ClusterBake(
    positions: positions,
    indices: indices,
    uvs: uvs,
    uvs1: uvs1,
    colors: colors,
    tangents: tangents,
    normals: normals,
    lockOpenEdges: lockOpenEdges,
    partOfTriangle: partOfTriangle,
    maxTrianglesPerCluster: maxTrianglesPerCluster,
    maxClustersPerGroup: maxClustersPerGroup,
    creaseAngle: creaseAngle,
    weldEpsilon: weldEpsilon,
    componentMerge: componentMerge,
    errorBudget: errorBudget,
    maxLevels: maxLevels,
  );
  for (final _ in bake.steps()) {
    // Drained flat out: a caller with an isolate wants the whole thing.
  }
  return bake.result;
}

/// [bakeClusterMesh] with pauses between groups, for a platform without
/// isolates. A pause comes after each budget of the [TimeSlice], plus at most
/// one group.
Future<ClusterBakeResult> bakeClusterMeshSliced(
  Float32List positions,
  Uint32List indices, {
  Float32List? uvs,
  Float32List? uvs1,
  Float32List? colors,
  Float32List? tangents,
  Float32List? normals,
  bool lockOpenEdges = true,
  Uint32List? partOfTriangle,
  int maxTrianglesPerCluster = 128,
  int maxClustersPerGroup = 8,
  double creaseAngle = 20 * math.pi / 180,
  double weldEpsilon = 1e-4,
  double componentMerge = 0,
  double errorBudget = 0.5,
  int maxLevels = 16,
  TimeSlice? slice,
}) async {
  final bake = ClusterBake(
    positions: positions,
    indices: indices,
    uvs: uvs,
    uvs1: uvs1,
    colors: colors,
    tangents: tangents,
    normals: normals,
    lockOpenEdges: lockOpenEdges,
    partOfTriangle: partOfTriangle,
    maxTrianglesPerCluster: maxTrianglesPerCluster,
    maxClustersPerGroup: maxClustersPerGroup,
    creaseAngle: creaseAngle,
    weldEpsilon: weldEpsilon,
    componentMerge: componentMerge,
    errorBudget: errorBudget,
    maxLevels: maxLevels,
  );
  final budget = slice ?? TimeSlice();
  for (final _ in bake.steps()) {
    await budget.yieldIfExhausted();
  }
  return bake.result;
}

/// A bake as a sequence of steps ([steps]), for a drainer that wants to
/// run its group jobs elsewhere ([pendingJobs]). [bakeClusterMesh] and
/// [bakeClusterMeshSliced] are the two drainers most callers want.
class ClusterBake {
  ClusterBake({
    required this.positions,
    required this.indices,
    this.uvs,
    this.uvs1,
    this.colors,
    this.tangents,
    this.normals,
    this.lockOpenEdges = true,
    this.partOfTriangle,
    this.maxTrianglesPerCluster = 128,
    this.maxClustersPerGroup = 8,
    this.creaseAngle = 20 * math.pi / 180,
    this.weldEpsilon = 1e-4,
    this.componentMerge = 0,
    this.errorBudget = 0.5,
    this.maxLevels = 16,
  });

  final Float32List positions;
  final Uint32List indices;

  /// Two floats per source vertex, or null. An import carries none; a library
  /// asset carries them and its textures depend on them surviving the bake.
  final Float32List? uvs;

  /// Four floats per source vertex, linear RGBA, or null.
  final Float32List? colors;

  /// The second texture channel, two floats per source vertex, or null.
  final Float32List? uvs1;

  /// Four floats per source vertex, a tangent and the bitangent's sign, or
  /// null.
  final Float32List? tangents;

  // The floats a corner carries: both texture channels, its color, the
  // bitangent's sign, and the tangent.
  late final int _uv1At = uvs == null ? 0 : 2;
  late final int _colorAt = _uv1At + (uvs1 == null ? 0 : 2);
  late final int _signAt = _colorAt + (colors == null ? 0 : 4);
  late final int _attributeSize = _signAt + (tangents == null ? 0 : 4);

  /// The attributes that make a seam where they disagree. A tangent only does
  /// by its sign, since it turns with every facet of a hard edge.
  late final int _seamSize = _signAt + (tangents == null ? 0 : 1);

  /// Three floats per source vertex, or null to derive them at the crease
  /// angle. Every coarser level samples level 0's.
  final Float32List? normals;

  /// Whether open edges stay where they are, not only the edges that leave a
  /// group. An open edge is often where the mesh meets another one, and a
  /// cutout's cards would shrink without it.
  final bool lockOpenEdges;
  final Uint32List? partOfTriangle;

  /// [normals] lifted onto level 0's corners (nine floats per triangle).
  Float32List? _level0Normals;
  final int maxTrianglesPerCluster;
  final int maxClustersPerGroup;
  final double creaseAngle;
  final double weldEpsilon;
  final double componentMerge;
  final double errorBudget;
  final int maxLevels;

  final _F32Buf _outPositions = _F32Buf();
  final _F32Buf _outNormals = _F32Buf();
  final _F32Buf _outAttributes = _F32Buf();
  final _U32Buf _outIndices = _U32Buf();
  final List<_ClusterRec> _clusters = [];
  final List<_GroupRec> _groups = [];
  final List<int> _levelStart = [];
  final List<int> _levelCount = [];
  final List<double> _levelError = [];
  final List<int> _trianglesPerLevel = [];

  /// The finest level's shading normals, as a lookup by position.
  _NormalField? _sourceNormals;

  /// Groups simplified a step: one for a bake drained on the frame (each
  /// step short), more for a drainer that runs them in parallel.
  int groupBatch = 1;

  /// The groups of the step just yielded. A caller may run them with
  /// [simplifyGroup] and answer in [pendingResults] in the same order.
  /// Otherwise the bake runs them itself.
  List<ClusterGroupJob>? pendingJobs;
  List<ClusterGroupResult>? pendingResults;

  /// The bake as steps, one for each group and one for each level, so that a
  /// caller can pause in between. [result] is set once it is drained.
  Iterable<int> steps() sync* {
    final welded = weldSoup(positions, indices, epsilon: weldEpsilon);
    var levelPositions = welded.positions;
    var levelIndices = welded.indices;
    var levelParts = _liftParts(partOfTriangle, welded.keptTriangles);
    var levelAttributes = Float32List(0);
    var levelSeams = Uint8List(welded.positions.length ~/ 3);
    if (_attributeSize > 0) {
      final lifted = weldAttributesToCorners(
        _sourceAttributes(),
        _attributeSize,
        indices,
        welded.keptTriangles,
        welded.indices,
        welded.positions.length ~/ 3,
        comparedSize: _seamSize,
      );
      levelAttributes = lifted.cornerAttributes;
      levelSeams = lifted.seamVertices;
    }

    final sourceNormals = normals;
    if (sourceNormals != null &&
        sourceNormals.length == positions.length &&
        welded.keptTriangles.isNotEmpty) {
      final kept = welded.keptTriangles;
      final out = Float32List(kept.length * 9);
      for (var t = 0; t < kept.length; t++) {
        final original = kept[t];
        for (var k = 0; k < 3; k++) {
          final v = indices[original * 3 + k];
          out[t * 9 + k * 3] = sourceNormals[v * 3];
          out[t * 9 + k * 3 + 1] = sourceNormals[v * 3 + 1];
          out[t * 9 + k * 3 + 2] = sourceNormals[v * 3 + 2];
        }
      }
      _level0Normals = out;
    }

    if (levelIndices.isEmpty) {
      _result = (
        mesh: _empty(),
        report: _report(welded.droppedTriangles, false),
      );
      return;
    }

    var graph = TriangleGraph.of(levelIndices, levelPositions.length ~/ 3);
    var clusterTris = partitionIntoClusters(
      levelPositions,
      levelIndices,
      graph,
      maxTriangles: maxTrianglesPerCluster,
    );
    var clusterIds = _emitLevel(
      levelPositions,
      levelIndices,
      levelAttributes,
      clusterTris,
      0,
      [for (final tris in clusterTris) _dominantPart(levelParts, tris)],
      [for (final _ in clusterTris) 0.0],
      null,
    );

    var stalled = false;
    var level = 0;
    while (clusterIds.length > 1 && level + 1 < maxLevels) {
      final triangleCount = levelIndices.length ~/ 3;
      final clusterOfTri = Uint32List(triangleCount);
      for (var c = 0; c < clusterTris.length; c++) {
        for (final t in clusterTris[c]) {
          clusterOfTri[t] = c;
        }
      }
      final groups = partitionIntoGroups(
        clusterTris,
        graph,
        clusterOfTri,
        maxClusters: maxClustersPerGroup,
        positions: levelPositions,
        indices: levelIndices,
      );
      final groupOfTri = Int32List(triangleCount)
        ..fillRange(0, triangleCount, -1);
      for (var g = 0; g < groups.length; g++) {
        for (final c in groups[g]) {
          for (final t in clusterTris[c]) {
            groupOfTri[t] = g;
          }
        }
      }

      yield _step++;
      yield* _simplifyLevelSteps(
        levelPositions,
        levelIndices,
        levelParts,
        levelAttributes,
        levelSeams,
        graph,
        clusterTris,
        clusterIds,
        groups,
        groupOfTri,
      );
      final next = _next;
      _next = null;
      if (next == null || next.triangleCount == 0) {
        stalled = true;
        break;
      }
      // A level that will not shrink is the end of the road: accepting it
      // would cost memory and a level and buy nothing, and the parent
      // pointers it implies would then have to be honoured by the cut.
      if (next.triangleCount > triangleCount * 0.95) {
        stalled = true;
        break;
      }

      // The level is accepted, so the clusters it replaces learn what replaces
      // them.
      for (final link in next.parentLinks) {
        final rec = _clusters[link.cluster];
        rec.parentError = link.error;
        rec.px = link.x;
        rec.py = link.y;
        rec.pz = link.z;
        rec.pr = link.r;
      }

      level++;
      levelPositions = next.positions;
      levelIndices = next.indices;
      levelParts = next.parts;
      levelAttributes = next.cornerAttributes;
      levelSeams = next.seams;
      clusterTris = next.clusterTris;
      graph = TriangleGraph.of(levelIndices, levelPositions.length ~/ 3);
      clusterIds = _emitLevel(
        levelPositions,
        levelIndices,
        levelAttributes,
        clusterTris,
        level,
        next.clusterParts,
        next.clusterErrors,
        next.clusterSpheres,
      );
      for (var i = 0; i < next.groupRecs.length; i++) {
        final rec = next.groupRecs[i];
        rec.outputs.addAll([
          for (var c = 0; c < next.clusterOfGroup.length; c++)
            if (next.clusterOfGroup[c] == i) clusterIds[c],
        ]);
        _groups.add(rec);
      }
    }

    _result = (
      mesh: _build(welded.positions),
      report: _report(welded.droppedTriangles, stalled),
    );
  }

  ClusterBakeResult? _result;

  /// What [steps] built. Throws if asked before the iterator is drained.
  ClusterBakeResult get result {
    final built = _result;
    if (built == null) {
      throw StateError('the bake was asked for its result before it ran');
    }
    return built;
  }

  /// The level [_simplifyLevelSteps] built.
  _NextLevel? _next;

  /// Counts the steps handed out, which is what each one yields. Nothing
  /// reads it yet; a progress bar would.
  int _step = 0;

  // --- One level of simplification -------------------------------------------

  Iterable<int> _simplifyLevelSteps(
    Float32List levelPositions,
    Uint32List levelIndices,
    Uint32List levelParts,
    Float32List levelAttributes,
    Uint8List levelSeams,
    TriangleGraph graph,
    List<Uint32List> clusterTris,
    List<int> clusterIds,
    List<Uint32List> groups,
    Int32List groupOfTri,
  ) sync* {
    final nextPositions = _F32Buf();
    final nextIndices = _U32Buf();
    final nextParts = _U32Buf();
    final nextAttributes = _F32Buf();
    final triangleSize = 3 * _attributeSize;
    final nextClusterTris = <List<int>>[];
    final clusterErrors = <double>[];
    final clusterSpheres = <double>[];
    final clusterParts = <int>[];
    final clusterOfGroup = <int>[];
    final parentLinks = <_ParentLink>[];
    final groupRecs = <_GroupRec>[];
    var nextTriangleCount = 0;

    for (var g0 = 0; g0 < groups.length; g0 += math.max(1, groupBatch)) {
      final g1 = math.min(groups.length, g0 + math.max(1, groupBatch));
      // Each group's own mesh, which of its vertices may not move, and how far
      // it may be simplified.
      final jobs = <ClusterGroupJob>[];
      final batchMembers = <Uint32List>[];
      final batchSpheres = <_Sphere>[];
      for (var g = g0; g < g1; g++) {
        final members = groups[g];
        final tris = <int>[for (final c in members) ...clusterTris[c]]..sort();
        final local = _extract(
          levelPositions,
          levelIndices,
          levelAttributes,
          levelSeams,
          graph,
          tris,
          g,
          groupOfTri,
        );
        final memberError = members.fold<double>(
          0,
          (e, c) => math.max(e, _clusters[clusterIds[c]].lodError),
        );
        final meanEdge = _meanEdge(local.positions, local.indices);
        jobs.add(
          ClusterGroupJob(
            positions: local.positions,
            indices: local.indices,
            locked: local.locked,
            cornerAttributes: local.cornerAttributes,
            attributeSize: _attributeSize,
            seams: local.seams,
            targetTriangles: math.max(1, tris.length ~/ 2),
            maxError: errorBudget <= 0
                ? double.infinity
                : errorBudget * meanEdge,
            // In multiples of this group's own mean edge length, which is
            // the scale it is being simplified at: the radius grows with
            // the level exactly as the geometry coarsens, so level 1 merges
            // a door handle into its plate and level 8 merges the door into
            // the wall.
            mergeRadius: componentMerge <= 0 ? 0 : componentMerge * meanEdge,
            maxTrianglesPerCluster: maxTrianglesPerCluster,
            memberError: memberError,
          ),
        );
        batchMembers.add(members);
        batchSpheres.add(_encloseLodSpheres(members, clusterIds));
      }
      // The caller may run them on other isolates and fill [pendingResults]. A
      // group depends on nothing but its own job, so the result is the same.
      pendingJobs = jobs;
      pendingResults = null;
      // One group (or one batch) is the unit of work: a few hundred
      // triangles simplified, short enough that a frame can be handed back
      // between them.
      yield _step++;
      final results =
          pendingResults ?? [for (final j in jobs) simplifyGroup(j)];
      pendingJobs = null;
      pendingResults = null;

      for (var k = 0; k < jobs.length; k++) {
        final g = g0 + k;
        final members = batchMembers[k];
        final sphere = batchSpheres[k];
        final result = results[k];
        final outPositions = result.positions;
        final outIndices = result.indices;
        final outAttributes = result.attributes;
        final groupError = result.error;
        final parts = result.parts;
        final part = members.isEmpty
            ? 0
            : _clusters[clusterIds[members.first]].sourcePart;

        final vertexBase = nextPositions.length ~/ 3;
        nextPositions.addAll(outPositions);
        for (final cluster in parts) {
          final ids = <int>[];
          for (final t in cluster) {
            ids.add(nextTriangleCount++);
            nextIndices
              ..add(vertexBase + outIndices[t * 3])
              ..add(vertexBase + outIndices[t * 3 + 1])
              ..add(vertexBase + outIndices[t * 3 + 2]);
            nextParts.add(part);
            for (var i = 0; i < triangleSize; i++) {
              nextAttributes.add(outAttributes[t * triangleSize + i]);
            }
          }
          nextClusterTris.add(ids);
          clusterErrors.add(groupError);
          clusterSpheres.addAll([sphere.x, sphere.y, sphere.z, sphere.r]);
          clusterParts.add(part);
          clusterOfGroup.add(g);
        }

        for (final c in members) {
          parentLinks.add(
            _ParentLink(
              cluster: clusterIds[c],
              error: groupError,
              x: sphere.x,
              y: sphere.y,
              z: sphere.z,
              r: sphere.r,
            ),
          );
        }
        groupRecs.add(
          _GroupRec(
            members: [for (final c in members) clusterIds[c]],
            sphere: sphere,
            error: groupError,
            level: _clusters[clusterIds[members.first]].level,
          ),
        );
      }
    }

    if (nextTriangleCount == 0) return;

    // Weld the groups back together, so that the boundaries locked in this
    // round are ordinary edges in the next.
    final welded = weldSoup(
      nextPositions.take(),
      nextIndices.take(),
      epsilon: weldEpsilon,
    );
    final newOf = Int32List(nextTriangleCount)
      ..fillRange(0, nextTriangleCount, -1);
    for (var t = 0; t < welded.keptTriangles.length; t++) {
      newOf[welded.keptTriangles[t]] = t;
    }
    final weldedAttributes = Float32List(
      welded.keptTriangles.length * triangleSize,
    );
    if (weldedAttributes.isNotEmpty) {
      final raw = nextAttributes.take();
      for (var t = 0; t < welded.keptTriangles.length; t++) {
        weldedAttributes.setRange(
          t * triangleSize,
          (t + 1) * triangleSize,
          raw,
          welded.keptTriangles[t] * triangleSize,
        );
      }
    }
    final keptClusterTris = <Uint32List>[];
    final keptErrors = <double>[];
    final keptSpheres = <double>[];
    final keptParts = <int>[];
    final keptOfGroup = <int>[];
    for (var c = 0; c < nextClusterTris.length; c++) {
      final ids = <int>[
        for (final t in nextClusterTris[c])
          if (newOf[t] >= 0) newOf[t],
      ];
      if (ids.isEmpty) continue;
      keptClusterTris.add(Uint32List.fromList(ids..sort()));
      keptErrors.add(clusterErrors[c]);
      keptSpheres.addAll(clusterSpheres.sublist(c * 4, c * 4 + 4));
      keptParts.add(clusterParts[c]);
      keptOfGroup.add(clusterOfGroup[c]);
    }
    if (keptClusterTris.isEmpty) return;

    final liftedParts = _liftParts(nextParts.take(), welded.keptTriangles);
    _next = _NextLevel(
      positions: welded.positions,
      indices: welded.indices,
      parts: liftedParts,
      cornerAttributes: weldedAttributes,
      // Found again, since the weld may have joined two charts.
      seams: seamsOf(
        welded.indices,
        weldedAttributes,
        _attributeSize,
        welded.positions.length ~/ 3,
        comparedSize: _seamSize,
      ),
      clusterTris: keptClusterTris,
      clusterErrors: keptErrors,
      clusterSpheres: Float64List.fromList(keptSpheres),
      clusterParts: keptParts,
      clusterOfGroup: keptOfGroup,
      parentLinks: parentLinks,
      groupRecs: groupRecs,
      triangleCount: welded.indices.length ~/ 3,
    );
  }

  /// The group's triangles as a mesh with its own numbering, and the vertices
  /// on every edge that leaves the group locked.
  _LocalMesh _extract(
    Float32List levelPositions,
    Uint32List levelIndices,
    Float32List levelAttributes,
    Uint8List levelSeams,
    TriangleGraph graph,
    List<int> tris,
    int group,
    Int32List groupOfTri,
  ) {
    final map = <int, int>{};
    final positions = <double>[];
    final indices = Uint32List(tris.length * 3);
    final triangleSize = 3 * _attributeSize;
    final cornerAttributes = Float32List(tris.length * triangleSize);
    final lockedLevel = <int>{};
    var at = 0;
    var localTriangle = 0;
    for (final t in tris) {
      if (triangleSize > 0) {
        cornerAttributes.setRange(
          localTriangle * triangleSize,
          (localTriangle + 1) * triangleSize,
          levelAttributes,
          t * triangleSize,
        );
      }
      localTriangle++;
      for (var k = 0; k < 3; k++) {
        final e = graph.triEdges[t * 3 + k];
        // Locked when anything outside the group uses this edge, and with
        // [lockOpenEdges] on an open rim too.
        if (!graph.isInterior(e, groupOfTri, group) ||
            (lockOpenEdges && graph.isOpen(e))) {
          lockedLevel
            ..add(graph.edgeA[e])
            ..add(graph.edgeB[e]);
        }
      }
      for (var k = 0; k < 3; k++) {
        final v = levelIndices[t * 3 + k];
        final local = map.putIfAbsent(v, () {
          positions
            ..add(levelPositions[v * 3])
            ..add(levelPositions[v * 3 + 1])
            ..add(levelPositions[v * 3 + 2]);
          return map.length;
        });
        indices[at++] = local;
      }
    }
    final locked = Uint8List(map.length);
    for (final v in lockedLevel) {
      final local = map[v];
      if (local != null) locked[local] = 1;
    }
    // A seam is pinned wherever it is, for the whole bake, and carried
    // separately because it is stricter than a lock: see [simplifyLocked].
    final seams = Uint8List(map.length);
    for (final entry in map.entries) {
      if (entry.key < levelSeams.length && levelSeams[entry.key] != 0) {
        locked[entry.value] = 1;
        seams[entry.value] = 1;
      }
    }
    return _LocalMesh(
      positions: Float32List.fromList(positions),
      indices: indices,
      cornerAttributes: cornerAttributes,
      locked: locked,
      seams: seams,
    );
  }

  Float32List _sourceAttributes() {
    final count = positions.length ~/ 3;
    final out = Float32List(count * _attributeSize);
    void put(Float32List? source, int offset, int size) {
      if (source == null) return;
      for (var v = 0; v < count && (v + 1) * size <= source.length; v++) {
        final to = v * _attributeSize + offset;
        out.setRange(to, to + size, source, v * size);
      }
    }

    put(uvs, 0, 2);
    put(uvs1, _uv1At, 2);
    put(colors, _colorAt, 4);
    final from = tangents;
    if (from != null) {
      for (var v = 0; v < count && (v + 1) * 4 <= from.length; v++) {
        final to = v * _attributeSize + _signAt;
        out[to] = from[v * 4 + 3] < 0 ? -1 : 1;
        out.setRange(to + 1, to + 4, from, v * 4);
      }
    }
    return out;
  }

  /// [size] floats of every emitted vertex, from [offset] in its attributes.
  Float32List _attribute(int offset, int size, {bool clampToUnit = false}) {
    final count = _outPositions.length ~/ 3;
    final out = Float32List(count * size);
    for (var v = 0; v < count; v++) {
      for (var i = 0; i < size; i++) {
        final value = _outAttributes[v * _attributeSize + offset + i];
        // Simplifying can extrapolate a little past the source's colors.
        out[v * size + i] = clampToUnit ? value.clamp(0.0, 1.0) : value;
      }
    }
    return out;
  }

  Float32List _tangents() {
    final count = _outPositions.length ~/ 3;
    final out = Float32List(count * 4);
    for (var v = 0; v < count; v++) {
      final at = v * _attributeSize + _signAt;
      final x = _outAttributes[at + 1], y = _outAttributes[at + 2];
      final z = _outAttributes[at + 3];
      final length = math.sqrt(x * x + y * y + z * z);
      // One with no direction left stays zero, which stands for none.
      final scale = length > 1e-6 ? 1 / length : 0.0;
      out[v * 4] = x * scale;
      out[v * 4 + 1] = y * scale;
      out[v * 4 + 2] = z * scale;
      out[v * 4 + 3] = _outAttributes[at] < 0 ? -1 : 1;
    }
    return out;
  }

  // --- Emission ---------------------------------------------------------------

  /// Adds every cluster of one level to the output arrays and returns their
  /// ids. The clusters of a level share vertices, split only where a point
  /// needs two normals or sets of attributes.
  List<int> _emitLevel(
    Float32List levelPositions,
    Uint32List levelIndices,
    Float32List levelAttributes,
    List<Uint32List> clusterTris,
    int level,
    List<int> parts,
    List<double> errors,
    Float64List? spheres,
  ) {
    var normals = cornerNormals(
      levelPositions,
      levelIndices,
      creaseAngle: creaseAngle,
    );
    // Level 0 shades as the source mesh does, where it said how.
    final given = level == 0 ? _level0Normals : null;
    if (given != null && given.length == normals.length) {
      for (var i = 0; i < given.length; i += 3) {
        final x = given[i], y = given[i + 1], z = given[i + 2];
        final len = math.sqrt(x * x + y * y + z * z);
        if (len < 0.5) continue; // a missing normal: keep the derived one
        normals[i] = x / len;
        normals[i + 1] = y / len;
        normals[i + 2] = z / len;
      }
    }
    // A coarse level borrows the fine surface's normals, or its large triangles
    // would show as flat panels.
    if (level > 0) {
      final field = _sourceNormals;
      if (field != null) {
        normals = field.resample(levelPositions, levelIndices, normals);
      }
    }
    final ids = <int>[];
    var triangles = 0;
    var worst = 0.0;
    _levelStart.add(_clusters.length);
    final emitted = <int, List<int>>{};
    for (var c = 0; c < clusterTris.length; c++) {
      final tris = clusterTris[c];
      final firstIndex = _outIndices.length;

      for (final t in tris) {
        for (var k = 0; k < 3; k++) {
          final v = levelIndices[t * 3 + k];
          final nx = normals[t * 9 + k * 3];
          final ny = normals[t * 9 + k * 3 + 1];
          final nz = normals[t * 9 + k * 3 + 2];
          final corner = (t * 3 + k) * _attributeSize;
          // One vertex for each position, normal, and set of attributes.
          final seen = emitted.putIfAbsent(v, () => <int>[]);
          var found = -1;
          for (final e in seen) {
            if (_outNormals[e * 3] != nx ||
                _outNormals[e * 3 + 1] != ny ||
                _outNormals[e * 3 + 2] != nz) {
              continue;
            }
            var i = 0;
            while (i < _attributeSize &&
                _outAttributes[e * _attributeSize + i] ==
                    levelAttributes[corner + i]) {
              i++;
            }
            if (i < _attributeSize) continue;
            found = e;
            break;
          }
          if (found < 0) {
            found = _outPositions.length ~/ 3;
            _outPositions
              ..add(levelPositions[v * 3])
              ..add(levelPositions[v * 3 + 1])
              ..add(levelPositions[v * 3 + 2]);
            _outNormals
              ..add(nx)
              ..add(ny)
              ..add(nz);
            for (var i = 0; i < _attributeSize; i++) {
              _outAttributes.add(levelAttributes[corner + i]);
            }
            seen.add(found);
          }
          _outIndices.add(found);
        }
      }

      final sphere = _sphereOf(firstIndex, _outIndices.length);
      final error = errors[c];
      final rec =
          _ClusterRec(
              firstIndex: firstIndex,
              indexCount: _outIndices.length - firstIndex,
              level: level,
              sourcePart: parts[c],
            )
            ..cx = sphere.x
            ..cy = sphere.y
            ..cz = sphere.z
            ..r = sphere.r
            ..lodError = error;
      if (spheres != null) {
        rec
          ..lx = spheres[c * 4]
          ..ly = spheres[c * 4 + 1]
          ..lz = spheres[c * 4 + 2]
          ..lr = spheres[c * 4 + 3];
      } else {
        rec
          ..lx = sphere.x
          ..ly = sphere.y
          ..lz = sphere.z
          ..lr = sphere.r;
      }
      ids.add(_clusters.length);
      _clusters.add(rec);
      triangles += tris.length;
      if (error > worst) worst = error;
    }
    // Level 0's vertices, once they are emitted, are the surface every
    // coarser level shades against.
    if (level == 0) {
      _sourceNormals = _NormalField.of(
        _outPositions,
        _outNormals,
        _outPositions.length ~/ 3,
        creaseCos: math.cos(creaseAngle),
      );
    }
    _levelCount.add(_clusters.length - _levelStart.last);
    _levelError.add(worst);
    _trianglesPerLevel.add(triangles);
    return ids;
  }

  /// The sphere around the vertices an index run touches. Over the run rather
  /// than over a vertex range: a level's vertices are shared, so a cluster
  /// does not own a contiguous slice of them.
  _Sphere _sphereOf(int firstIndex, int endIndex) {
    var x = 0.0, y = 0.0, z = 0.0;
    final n = endIndex - firstIndex;
    if (n <= 0) return const _Sphere(0, 0, 0, 0);
    for (var i = firstIndex; i < endIndex; i++) {
      final v = _outIndices[i];
      x += _outPositions[v * 3];
      y += _outPositions[v * 3 + 1];
      z += _outPositions[v * 3 + 2];
    }
    x /= n;
    y /= n;
    z /= n;
    var r = 0.0;
    for (var i = firstIndex; i < endIndex; i++) {
      final v = _outIndices[i];
      final dx = _outPositions[v * 3] - x;
      final dy = _outPositions[v * 3 + 1] - y;
      final dz = _outPositions[v * 3 + 2] - z;
      final d = dx * dx + dy * dy + dz * dz;
      if (d > r) r = d;
    }
    return _Sphere(x, y, z, math.sqrt(r));
  }

  /// A sphere containing every member's LOD sphere. Containment is the
  /// invariant that makes the projected error monotonic toward coarser levels: a parent
  /// is never judged finer than its child, from any camera.
  _Sphere _encloseLodSpheres(Uint32List members, List<int> clusterIds) {
    var x = 0.0, y = 0.0, z = 0.0;
    for (final c in members) {
      final rec = _clusters[clusterIds[c]];
      x += rec.lx;
      y += rec.ly;
      z += rec.lz;
    }
    final n = members.length;
    x /= n;
    y /= n;
    z /= n;
    var r = 0.0;
    for (final c in members) {
      final rec = _clusters[clusterIds[c]];
      final dx = rec.lx - x, dy = rec.ly - y, dz = rec.lz - z;
      final d = math.sqrt(dx * dx + dy * dy + dz * dz) + rec.lr;
      if (d > r) r = d;
    }
    return _Sphere(x, y, z, r);
  }

  // --- Output ------------------------------------------------------------------

  ClusterMesh _build(Float32List sourcePositions) {
    final n = _clusters.length;
    final firstIndex = Uint32List(n);
    final indexCount = Uint32List(n);
    final bounds = Float32List(n * 4);
    final lodSphere = Float32List(n * 4);
    final lodError = Float32List(n);
    final parentSphere = Float32List(n * 4);
    final parentError = Float32List(n);
    final level = Uint8List(n);
    final sourcePart = Uint32List(n);
    for (var c = 0; c < n; c++) {
      final rec = _clusters[c];
      firstIndex[c] = rec.firstIndex;
      indexCount[c] = rec.indexCount;
      bounds[c * 4] = rec.cx;
      bounds[c * 4 + 1] = rec.cy;
      bounds[c * 4 + 2] = rec.cz;
      bounds[c * 4 + 3] = rec.r;
      lodSphere[c * 4] = rec.lx;
      lodSphere[c * 4 + 1] = rec.ly;
      lodSphere[c * 4 + 2] = rec.lz;
      lodSphere[c * 4 + 3] = rec.lr;
      lodError[c] = rec.lodError;
      parentSphere[c * 4] = rec.px;
      parentSphere[c * 4 + 1] = rec.py;
      parentSphere[c * 4 + 2] = rec.pz;
      parentSphere[c * 4 + 3] = rec.pr;
      parentError[c] = rec.parentError;
      level[c] = rec.level;
      sourcePart[c] = rec.sourcePart;
    }

    final groupClusters = <int>[];
    final groupOutputs = <int>[];
    final clusterStart = Uint32List(_groups.length);
    final clusterCount = Uint32List(_groups.length);
    final outputStart = Uint32List(_groups.length);
    final outputCount = Uint32List(_groups.length);
    final groupSphere = Float32List(_groups.length * 4);
    final groupError = Float32List(_groups.length);
    final groupLevel = Uint8List(_groups.length);
    for (var g = 0; g < _groups.length; g++) {
      final rec = _groups[g];
      clusterStart[g] = groupClusters.length;
      clusterCount[g] = rec.members.length;
      groupClusters.addAll(rec.members);
      outputStart[g] = groupOutputs.length;
      outputCount[g] = rec.outputs.length;
      groupOutputs.addAll(rec.outputs);
      groupSphere[g * 4] = rec.sphere.x;
      groupSphere[g * 4 + 1] = rec.sphere.y;
      groupSphere[g * 4 + 2] = rec.sphere.z;
      groupSphere[g * 4 + 3] = rec.sphere.r;
      groupError[g] = rec.error;
      groupLevel[g] = rec.level;
    }

    return ClusterMesh(
      positions: _outPositions.take(),
      normals: _outNormals.take(),
      uvs: uvs == null ? null : _attribute(0, 2),
      colors: colors == null
          ? null
          : _attribute(_colorAt, 4, clampToUnit: true),
      uvs1: uvs1 == null ? null : _attribute(_uv1At, 2),
      tangents: tangents == null ? null : _tangents(),
      indices: _outIndices.take(),
      clusters: MeshClusters(
        firstIndex: firstIndex,
        indexCount: indexCount,
        bounds: bounds,
        lodSphere: lodSphere,
        lodError: lodError,
        parentSphere: parentSphere,
        parentError: parentError,
        level: level,
        sourcePart: sourcePart,
      ),
      groups: ClusterGroups(
        clusterStart: clusterStart,
        clusterCount: clusterCount,
        clusters: Uint32List.fromList(groupClusters),
        outputStart: outputStart,
        outputCount: outputCount,
        outputs: Uint32List.fromList(groupOutputs),
        sphere: groupSphere,
        error: groupError,
        level: groupLevel,
      ),
      levelStart: Uint32List.fromList(_levelStart),
      levelCount: Uint32List.fromList(_levelCount),
      levelError: Float32List.fromList(_levelError),
      bounds: _boundsOf(sourcePositions),
      // Of the mesh that was handed in, which is what a caller can look up.
      contentHash: meshContentHash(
        positions,
        indices,
        variant: lockOpenEdges ? 1 : 0,
      ),
    );
  }

  ClusterMesh _empty() => ClusterMesh(
    positions: Float32List(0),
    normals: Float32List(0),
    indices: Uint32List(0),
    clusters: MeshClusters(
      firstIndex: Uint32List(0),
      indexCount: Uint32List(0),
      bounds: Float32List(0),
      lodSphere: Float32List(0),
      lodError: Float32List(0),
      parentSphere: Float32List(0),
      parentError: Float32List(0),
      level: Uint8List(0),
      sourcePart: Uint32List(0),
    ),
    groups: ClusterGroups(
      clusterStart: Uint32List(0),
      clusterCount: Uint32List(0),
      clusters: Uint32List(0),
      outputStart: Uint32List(0),
      outputCount: Uint32List(0),
      outputs: Uint32List(0),
      sphere: Float32List(0),
      error: Float32List(0),
      level: Uint8List(0),
    ),
    levelStart: Uint32List(0),
    levelCount: Uint32List(0),
    levelError: Float32List(0),
    bounds: Aabb3.minMax(Vector3.zero(), Vector3.zero()),
  );

  ClusterBakeReport _report(int dropped, bool stalled) => ClusterBakeReport(
    sourceTriangles: indices.length ~/ 3,
    droppedTriangles: dropped,
    trianglesPerLevel: _trianglesPerLevel,
    clustersPerLevel: List.of(_levelCount),
    errorPerLevel: _levelError,
    stalled: stalled,
  );

  Aabb3 _boundsOf(Float32List p) {
    if (p.isEmpty) return Aabb3.minMax(Vector3.zero(), Vector3.zero());
    var minX = double.infinity, minY = double.infinity, minZ = double.infinity;
    var maxX = -double.infinity,
        maxY = -double.infinity,
        maxZ = -double.infinity;
    for (var i = 0; i < p.length; i += 3) {
      if (p[i] < minX) minX = p[i];
      if (p[i + 1] < minY) minY = p[i + 1];
      if (p[i + 2] < minZ) minZ = p[i + 2];
      if (p[i] > maxX) maxX = p[i];
      if (p[i + 1] > maxY) maxY = p[i + 1];
      if (p[i + 2] > maxZ) maxZ = p[i + 2];
    }
    return Aabb3.minMax(Vector3(minX, minY, minZ), Vector3(maxX, maxY, maxZ));
  }

  /// The mean length of a triangle's edge.
  static double _meanEdge(Float32List positions, Uint32List indices) {
    if (indices.isEmpty) return 0;
    var total = 0.0;
    for (var t = 0; t < indices.length; t += 3) {
      for (var k = 0; k < 3; k++) {
        final a = indices[t + k], b = indices[t + (k + 1) % 3];
        final dx = positions[b * 3] - positions[a * 3];
        final dy = positions[b * 3 + 1] - positions[a * 3 + 1];
        final dz = positions[b * 3 + 2] - positions[a * 3 + 2];
        total += math.sqrt(dx * dx + dy * dy + dz * dz);
      }
    }
    return total / indices.length;
  }

  static Uint32List _liftParts(Uint32List? parts, Uint32List keptTriangles) {
    final out = Uint32List(keptTriangles.length);
    if (parts == null || parts.isEmpty) return out;
    for (var t = 0; t < keptTriangles.length; t++) {
      final from = keptTriangles[t];
      if (from < parts.length) out[t] = parts[from];
    }
    return out;
  }

  static int _dominantPart(Uint32List parts, Uint32List tris) {
    if (parts.isEmpty || tris.isEmpty) return 0;
    final counts = <int, int>{};
    var best = 0;
    var bestCount = 0;
    for (final t in tris) {
      final p = parts[t];
      final c = (counts[p] ?? 0) + 1;
      counts[p] = c;
      if (c > bestCount || (c == bestCount && p < best)) {
        best = p;
        bestCount = c;
      }
    }
    return best;
  }
}

/// Level 0's vertex normals in a hash grid, so a coarser level can ask what
/// the real surface faced at a point.
class _NormalField {
  _NormalField._(
    this._cell,
    this._heads,
    this._next,
    this._positions,
    this._normals,
    this._count,
    this._crease,
    this._creaseCos,
  );

  factory _NormalField.of(
    _F32Buf positions,
    _F32Buf normals,
    int count, {
    required double creaseCos,
  }) {
    if (count == 0) {
      return _NormalField._(
        1,
        Uint32List(1),
        Uint32List(0),
        positions,
        normals,
        0,
        Uint8List(0),
        creaseCos,
      );
    }
    // A cell of roughly the mean vertex spacing: big enough that a probe of
    // the twenty-seven cells around a point finds something, small enough
    // that each holds a handful.
    var minX = double.infinity, minY = double.infinity, minZ = double.infinity;
    var maxX = -double.infinity,
        maxY = -double.infinity,
        maxZ = -double.infinity;
    for (var v = 0; v < count; v++) {
      final x = positions[v * 3], y = positions[v * 3 + 1];
      final z = positions[v * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    final extent = math.max(maxX - minX, math.max(maxY - minY, maxZ - minZ));
    final cell = extent <= 0
        ? 1.0
        : math.max(extent / math.pow(count, 1 / 3).clamp(1, 1024), 1e-4);

    var capacity = 16;
    while (capacity < count * 2) {
      capacity <<= 1;
    }
    final heads = Uint32List(capacity);
    final next = Uint32List(count);
    final mask = capacity - 1;
    for (var v = 0; v < count; v++) {
      final slot =
          _NormalField._slot(
            (positions[v * 3] / cell).floor(),
            (positions[v * 3 + 1] / cell).floor(),
            (positions[v * 3 + 2] / cell).floor(),
          ) &
          mask;
      next[v] = heads[slot];
      heads[slot] = v + 1;
    }
    // A vertex on a hard edge has another at the same point whose normal is
    // past the crease angle. Its normal is right only for its own face.
    final crease = Uint8List(count);
    for (var v = 0; v < count; v++) {
      final x = positions[v * 3], y = positions[v * 3 + 1];
      final z = positions[v * 3 + 2];
      var at =
          heads[_NormalField._slot(
                (x / cell).floor(),
                (y / cell).floor(),
                (z / cell).floor(),
              ) &
              mask];
      while (at != 0) {
        final u = at - 1;
        at = next[u];
        if (u == v) continue;
        if ((positions[u * 3] - x).abs() > 1e-6 ||
            (positions[u * 3 + 1] - y).abs() > 1e-6 ||
            (positions[u * 3 + 2] - z).abs() > 1e-6) {
          continue;
        }
        final d =
            normals[u * 3] * normals[v * 3] +
            normals[u * 3 + 1] * normals[v * 3 + 1] +
            normals[u * 3 + 2] * normals[v * 3 + 2];
        if (d < creaseCos) {
          crease[v] = 1;
          break;
        }
      }
    }
    return _NormalField._(
      cell,
      heads,
      next,
      positions,
      normals,
      count,
      crease,
      creaseCos,
    );
  }

  final double _cell;
  final Uint32List _heads;
  final Uint32List _next;
  final _F32Buf _positions;
  final _F32Buf _normals;
  final int _count;

  /// Per level-0 vertex: 1 on a hard edge (see [_NormalField.of]).
  final Uint8List _crease;
  final double _creaseCos;

  /// [normals] (nine floats per triangle) with each corner replaced by the
  /// finest surface's normal at that point, where one is near enough to
  /// stand for it.
  Float32List resample(
    Float32List positions,
    Uint32List indices,
    Float32List normals,
  ) {
    if (_count == 0) return normals;
    final out = Float32List.fromList(normals);
    // The mean of its corners' faces says which side of the surface a vertex is
    // on. The nearest fine vertex that faces within 60 degrees of that lends
    // its normal to every corner that faces that way too. Where the faces
    // cancel out, each corner borrows for its own side.
    final cornersOf = <int, List<int>>{};
    for (var c = 0; c < indices.length; c++) {
      (cornersOf[indices[c]] ??= []).add(c);
    }
    // Corners that took a hard edge's normal: a flat face's own, kept as it
    // is by the smoothing below (see [_nearestFacing]).
    final exact = Uint8List(indices.length);
    cornersOf.forEach((v, corners) {
      final x = positions[v * 3], y = positions[v * 3 + 1];
      final z = positions[v * 3 + 2];
      var sx = 0.0, sy = 0.0, sz = 0.0;
      for (final c in corners) {
        sx += normals[c * 3];
        sy += normals[c * 3 + 1];
        sz += normals[c * 3 + 2];
      }
      final l = math.sqrt(sx * sx + sy * sy + sz * sz);
      var shared = -1;
      if (l > 0.3 * corners.length) {
        shared = _nearestFacing(x, y, z, sx / l, sy / l, sz / l);
      }
      for (final c in corners) {
        final nx = normals[c * 3], ny = normals[c * 3 + 1];
        final nz = normals[c * 3 + 2];
        var found = shared;
        if (found >= 0) {
          final d =
              _normals[found * 3] * nx +
              _normals[found * 3 + 1] * ny +
              _normals[found * 3 + 2] * nz;
          // Within 60 degrees of the corner's own face. A hard edge's normal is
          // shared only with the corners of its own face.
          if (d < 0.5 || (_crease[found] != 0 && d < _creaseCos)) found = -1;
        }
        if (found < 0) found = _nearestFacing(x, y, z, nx, ny, nz);
        if (found < 0) continue;
        if (_crease[found] != 0) exact[c] = 1;
        out[c * 3] = _normals[found * 3];
        out[c * 3 + 1] = _normals[found * 3 + 1];
        out[c * 3 + 2] = _normals[found * 3 + 2];
      }
    });
    // The corners of a vertex that face within 60 degrees of one another then
    // share their mean, so only a real crease keeps two normals.
    final smooth = Float32List.fromList(out);
    for (final corners in cornersOf.values) {
      if (corners.length < 2) continue;
      for (final c in corners) {
        if (exact[c] != 0) continue;
        var sx = 0.0, sy = 0.0, sz = 0.0;
        for (final o in corners) {
          if (exact[o] != 0) continue;
          final d =
              out[c * 3] * out[o * 3] +
              out[c * 3 + 1] * out[o * 3 + 1] +
              out[c * 3 + 2] * out[o * 3 + 2];
          if (d < 0.5) continue;
          sx += out[o * 3];
          sy += out[o * 3 + 1];
          sz += out[o * 3 + 2];
        }
        final l = math.sqrt(sx * sx + sy * sy + sz * sz);
        if (l < 1e-9) continue;
        smooth[c * 3] = sx / l;
        smooth[c * 3 + 1] = sy / l;
        smooth[c * 3 + 2] = sz / l;
      }
    }
    return smooth;
  }

  /// The nearest level 0 vertex within about a cell whose normal is within 60
  /// degrees of ([nx], [ny], [nz]), or -1.
  int _nearestFacing(
    double x,
    double y,
    double z,
    double nx,
    double ny,
    double nz,
  ) {
    final cx = (x / _cell).floor();
    final cy = (y / _cell).floor();
    final cz = (z / _cell).floor();
    final mask = _heads.length - 1;
    var best = -1;
    var bestDistance = double.infinity;
    for (var dz = -1; dz <= 1; dz++) {
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          var at = _heads[_slot(cx + dx, cy + dy, cz + dz) & mask];
          while (at != 0) {
            final v = at - 1;
            at = _next[v];
            final facing =
                _normals[v * 3] * nx +
                _normals[v * 3 + 1] * ny +
                _normals[v * 3 + 2] * nz;
            if (facing < 0.5) continue;
            // A hard edge's vertex lends only to its own face. The nearest
            // fine vertex to a coarse box corner is often a bevel's, 45 degrees off
            // every face: borrowed, it tilted the corner, and a cabinet door
            // shaded as a gradient from edge to edge, darker than the wall.
            // A smooth surface has no such vertices, so a coarse tube still
            // borrows the fine radial normals within 60 degrees.
            if (_crease[v] != 0 && facing < _creaseCos) continue;
            final ex = _positions[v * 3] - x;
            final ey = _positions[v * 3 + 1] - y;
            final ez = _positions[v * 3 + 2] - z;
            final d = ex * ex + ey * ey + ez * ez;
            if (d < bestDistance) {
              bestDistance = d;
              best = v;
            }
          }
        }
      }
    }
    return best;
  }

  static int _slot(int x, int y, int z) {
    var h = 0x811c9dc5;
    h = (h ^ (x & 0xffffffff)) * 0x01000193 & 0x3fffffff;
    h = (h ^ (y & 0xffffffff)) * 0x01000193 & 0x3fffffff;
    h = (h ^ (z & 0xffffffff)) * 0x01000193 & 0x3fffffff;
    return h;
  }
}

class _ClusterRec {
  _ClusterRec({
    required this.firstIndex,
    required this.indexCount,
    required this.level,
    required this.sourcePart,
  });

  final int firstIndex;
  final int indexCount;
  final int level;
  final int sourcePart;

  double cx = 0, cy = 0, cz = 0, r = 0;
  double lx = 0, ly = 0, lz = 0, lr = 0;
  double lodError = 0;
  double px = 0, py = 0, pz = 0, pr = 0;
  double parentError = double.infinity;
}

class _GroupRec {
  _GroupRec({
    required this.members,
    required this.sphere,
    required this.error,
    required this.level,
  });

  final List<int> members;
  final List<int> outputs = [];
  final _Sphere sphere;
  final double error;
  final int level;
}

class _ParentLink {
  const _ParentLink({
    required this.cluster,
    required this.error,
    required this.x,
    required this.y,
    required this.z,
    required this.r,
  });

  final int cluster;
  final double error;
  final double x;
  final double y;
  final double z;
  final double r;
}

class _NextLevel {
  const _NextLevel({
    required this.positions,
    required this.indices,
    required this.parts,
    required this.cornerAttributes,
    required this.seams,
    required this.clusterTris,
    required this.clusterErrors,
    required this.clusterSpheres,
    required this.clusterParts,
    required this.clusterOfGroup,
    required this.parentLinks,
    required this.groupRecs,
    required this.triangleCount,
  });

  final Float32List positions;
  final Uint32List indices;
  final Uint32List parts;
  final Float32List cornerAttributes;
  final Uint8List seams;
  final List<Uint32List> clusterTris;
  final List<double> clusterErrors;
  final Float64List clusterSpheres;
  final List<int> clusterParts;
  final List<int> clusterOfGroup;
  final List<_ParentLink> parentLinks;
  final List<_GroupRec> groupRecs;
  final int triangleCount;
}

class _LocalMesh {
  const _LocalMesh({
    required this.positions,
    required this.indices,
    required this.cornerAttributes,
    required this.locked,
    required this.seams,
  });

  final Float32List positions;
  final Uint32List indices;
  final Float32List cornerAttributes;
  final Uint8List locked;
  final Uint8List seams;
}

class _Sphere {
  const _Sphere(this.x, this.y, this.z, this.r);
  final double x;
  final double y;
  final double z;
  final double r;
}

/// A growable Float32List. `List<double>` boxes on the web and costs eight
/// bytes a float everywhere; a bake writes tens of millions of them.
class _F32Buf {
  Float32List _data = Float32List(1024);
  int _length = 0;

  int get length => _length;

  double operator [](int i) => _data[i];

  void add(double v) {
    if (_length == _data.length) _grow(_length + 1);
    _data[_length++] = v;
  }

  void addAll(Float32List values) {
    if (_length + values.length > _data.length) _grow(_length + values.length);
    _data.setRange(_length, _length + values.length, values);
    _length += values.length;
  }

  void _grow(int needed) {
    var capacity = _data.length * 2;
    while (capacity < needed) {
      capacity *= 2;
    }
    _data = Float32List(capacity)..setRange(0, _length, _data);
  }

  Float32List take() => Float32List(_length)..setRange(0, _length, _data);
}

/// A growable Uint32List, for the same reason as [_F32Buf].
class _U32Buf {
  Uint32List _data = Uint32List(1024);
  int _length = 0;

  int get length => _length;

  int operator [](int i) => _data[i];

  void add(int v) {
    if (_length == _data.length) _grow(_length + 1);
    _data[_length++] = v;
  }

  void _grow(int needed) {
    var capacity = _data.length * 2;
    while (capacity < needed) {
      capacity *= 2;
    }
    _data = Uint32List(capacity)..setRange(0, _length, _data);
  }

  Uint32List take() => Uint32List(_length)..setRange(0, _length, _data);
}

/// One group of a level to simplify. It shares nothing with other groups, so
/// they can run on several isolates.
class ClusterGroupJob {
  ClusterGroupJob({
    required this.positions,
    required this.indices,
    required this.locked,
    required this.cornerAttributes,
    required this.attributeSize,
    required this.seams,
    required this.targetTriangles,
    required this.maxError,
    required this.mergeRadius,
    required this.maxTrianglesPerCluster,
    required this.memberError,
  });

  final Float32List positions;
  final Uint32List indices;
  final Uint8List locked;
  final Float32List cornerAttributes;
  final int attributeSize;
  final Uint8List seams;
  final int targetTriangles;
  final double maxError;
  final double mergeRadius;
  final int maxTrianglesPerCluster;

  /// The largest error the group's clusters already carry.
  final double memberError;
}

/// What [simplifyGroup] made of a group: its next level's mesh, the error
/// that level carries, and its triangles split into clusters.
typedef ClusterGroupResult = ({
  Float32List positions,
  Uint32List indices,
  Float32List attributes,
  double error,
  List<Uint32List> parts,
});

/// Simplifies one group to its next level and splits it into clusters.
///
/// Its error is the largest its members had plus the distance this step moved
/// the surface, which is measured because the quadric understates the worst
/// point.
ClusterGroupResult simplifyGroup(ClusterGroupJob job) {
  final simplified = simplifyLocked(
    job.positions,
    job.indices,
    job.locked,
    targetTriangles: job.targetTriangles,
    maxError: job.maxError,
    mergeRadius: job.mergeRadius,
    cornerAttributes: job.cornerAttributes.isEmpty
        ? null
        : job.cornerAttributes,
    attributeSize: job.attributeSize,
    seams: job.seams,
  );
  final shrank = simplified.indices.length < job.indices.length;
  final outPositions = shrank ? simplified.positions : job.positions;
  final outIndices = shrank ? simplified.indices : job.indices;
  final outAttributes = shrank
      ? simplified.cornerAttributes
      : job.cornerAttributes;
  final error = shrank
      ? job.memberError +
            math.max(
              simplified.error,
              surfaceDistance(
                job.positions,
                job.indices,
                outPositions,
                outIndices,
              ),
            )
      : job.memberError;
  final outGraph = TriangleGraph.of(outIndices, outPositions.length ~/ 3);
  final parts = partitionIntoClusters(
    outPositions,
    outIndices,
    outGraph,
    maxTriangles: job.maxTrianglesPerCluster,
  );
  return (
    positions: outPositions,
    indices: outIndices,
    attributes: outAttributes,
    error: error,
    parts: parts,
  );
}
