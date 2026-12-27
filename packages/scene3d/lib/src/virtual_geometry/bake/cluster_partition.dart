import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';

/// Cuts [indices] into connected, compact clusters of at most [maxTriangles]
/// triangles each, returning the triangle ids of each.
///
/// Deterministic: seeds are taken in Morton order of the triangle centroids,
/// and that order breaks every tie.
///
/// A cluster grows by the neighboring triangle that shares the most edges with
/// it, and of those the one nearest its centroid. That keeps boundaries short,
/// which matters because boundary edges may end up locked a level up.
///
/// When no neighbor is left, the nearest of the next unvisited triangles joins
/// if it lies within the cluster's own reach. Without that, loose triangles
/// would each become a cluster, and without the limit a cluster could span the
/// whole mesh.
List<Uint32List> partitionIntoClusters(
  Float32List positions,
  Uint32List indices,
  TriangleGraph graph, {
  int maxTriangles = 128,
}) {
  final triangleCount = indices.length ~/ 3;
  if (triangleCount == 0) return const [];

  final centroids = Float64List(triangleCount * 3);
  final sizes = Float64List(triangleCount);
  for (var t = 0; t < triangleCount; t++) {
    final a = indices[t * 3] * 3,
        b = indices[t * 3 + 1] * 3,
        c = indices[t * 3 + 2] * 3;
    for (var k = 0; k < 3; k++) {
      centroids[t * 3 + k] =
          (positions[a + k] + positions[b + k] + positions[c + k]) / 3;
    }
    var size = 0.0;
    for (final v in [a, b, c]) {
      final dx = positions[v] - centroids[t * 3];
      final dy = positions[v + 1] - centroids[t * 3 + 1];
      final dz = positions[v + 2] - centroids[t * 3 + 2];
      size = math.max(size, dx * dx + dy * dy + dz * dz);
    }
    sizes[t] = math.sqrt(size);
  }

  final order = _mortonOrder(centroids, triangleCount);
  final rank = Uint32List(triangleCount);
  for (var i = 0; i < triangleCount; i++) {
    rank[order[i]] = i;
  }

  final assigned = Uint8List(triangleCount);
  final inFrontier = Uint8List(triangleCount);
  final frontier = <int>[];
  final clusters = <Uint32List>[];
  final current = Uint32List(maxTriangles);
  var seedAt = 0;

  while (true) {
    while (seedAt < triangleCount && assigned[order[seedAt]] != 0) {
      seedAt++;
    }
    if (seedAt >= triangleCount) break;

    var size = 0;
    frontier.clear();
    final seed = order[seedAt];
    // The cluster's centroid as a running sum, and how far its members
    // reach from it.
    var sx = 0.0, sy = 0.0, sz = 0.0;
    var reach = 0.0;
    void add(int t) {
      _take(t, current, size++, assigned, frontier, inFrontier, graph);
      sx += centroids[t * 3];
      sy += centroids[t * 3 + 1];
      sz += centroids[t * 3 + 2];
      final dx = centroids[t * 3] - sx / size;
      final dy = centroids[t * 3 + 1] - sy / size;
      final dz = centroids[t * 3 + 2] - sz / size;
      reach = math.max(
        reach,
        math.sqrt(dx * dx + dy * dy + dz * dz) + sizes[t],
      );
    }

    add(seed);

    while (size < maxTriangles) {
      final mx = sx / size, my = sy / size, mz = sz / size;
      if (frontier.isEmpty) {
        while (seedAt < triangleCount && assigned[order[seedAt]] != 0) {
          seedAt++;
        }
        // The nearest of the next few unvisited triangles, if it lies within
        // twice what the cluster already spans.
        var best = -1;
        var bestDistance = double.infinity;
        var looked = 0;
        for (var i = seedAt; i < triangleCount && looked < 32; i++) {
          final t = order[i];
          if (assigned[t] != 0) continue;
          looked++;
          final dx = centroids[t * 3] - mx;
          final dy = centroids[t * 3 + 1] - my;
          final dz = centroids[t * 3 + 2] - mz;
          final d = dx * dx + dy * dy + dz * dz;
          if (d < bestDistance) {
            bestDistance = d;
            best = t;
          }
        }
        if (best < 0) break;
        final limit = 2 * reach + 2 * sizes[best];
        if (bestDistance > limit * limit) break;
        add(best);
        continue;
      }
      var bestAt = 0;
      var bestShared = -1;
      var bestDistance = double.infinity;
      var bestRank = 0xffffffff;
      for (var i = 0; i < frontier.length; i++) {
        final t = frontier[i];
        var shared = 0;
        for (var k = 0; k < 3; k++) {
          final other = graph.across(graph.triEdges[t * 3 + k], t);
          if (other >= 0 && assigned[other] != 0) shared++;
        }
        final dx = centroids[t * 3] - mx;
        final dy = centroids[t * 3 + 1] - my;
        final dz = centroids[t * 3 + 2] - mz;
        final d = dx * dx + dy * dy + dz * dz;
        final r = rank[t];
        if (shared > bestShared ||
            (shared == bestShared &&
                (d < bestDistance || (d == bestDistance && r < bestRank)))) {
          bestAt = i;
          bestShared = shared;
          bestDistance = d;
          bestRank = r;
        }
      }
      final chosen = frontier[bestAt];
      frontier[bestAt] = frontier.last;
      frontier.removeLast();
      inFrontier[chosen] = 0;
      add(chosen);
    }

    for (final t in frontier) {
      inFrontier[t] = 0;
    }
    clusters.add(Uint32List(size)..setRange(0, size, current));
  }
  return _mergeScraps(clusters, graph, triangleCount, maxTriangles);
}

/// Folds each cluster of only a few triangles into the neighbor it shares the
/// most edges with, where that one has room.
List<Uint32List> _mergeScraps(
  List<Uint32List> clusters,
  TriangleGraph graph,
  int triangleCount,
  int maxTriangles,
) {
  final scrap = maxTriangles ~/ 8;
  if (!clusters.any((c) => c.length <= scrap)) return clusters;
  final clusterOf = Int32List(triangleCount);
  for (var c = 0; c < clusters.length; c++) {
    for (final t in clusters[c]) {
      clusterOf[t] = c;
    }
  }
  final members = [for (final c in clusters) c.toList()];
  // Smallest first, ties by id, so the result is the same on every run.
  final order = [for (var c = 0; c < clusters.length; c++) c]
    ..sort((a, b) {
      final d = clusters[a].length - clusters[b].length;
      return d != 0 ? d : a - b;
    });
  for (final c in order) {
    final own = members[c];
    if (own.isEmpty || own.length > scrap) continue;
    final shared = <int, int>{};
    for (final t in own) {
      for (var k = 0; k < 3; k++) {
        final other = graph.across(graph.triEdges[t * 3 + k], t);
        if (other < 0) continue;
        final oc = clusterOf[other];
        if (oc == c) continue;
        shared[oc] = (shared[oc] ?? 0) + 1;
      }
    }
    var best = -1;
    var bestShared = 0;
    for (final MapEntry(key: oc, value: n) in shared.entries) {
      if (members[oc].length + own.length > maxTriangles) continue;
      if (n > bestShared || (n == bestShared && oc < best)) {
        best = oc;
        bestShared = n;
      }
    }
    if (best < 0) continue;
    for (final t in own) {
      clusterOf[t] = best;
    }
    members[best].addAll(own);
    own.clear();
  }
  return [
    for (final m in members)
      if (m.isNotEmpty) Uint32List.fromList(m),
  ];
}

void _take(
  int triangle,
  Uint32List current,
  int at,
  Uint8List assigned,
  List<int> frontier,
  Uint8List inFrontier,
  TriangleGraph graph,
) {
  current[at] = triangle;
  assigned[triangle] = 1;
  inFrontier[triangle] = 0;
  for (var k = 0; k < 3; k++) {
    final other = graph.across(graph.triEdges[triangle * 3 + k], triangle);
    if (other < 0 || assigned[other] != 0 || inFrontier[other] != 0) continue;
    inFrontier[other] = 1;
    frontier.add(other);
  }
}

/// Triangle ids sorted by the Morton code of their centroid.
Uint32List _mortonOrder(Float64List centroids, int triangleCount) {
  var minX = double.infinity, minY = double.infinity, minZ = double.infinity;
  var maxX = -double.infinity, maxY = -double.infinity, maxZ = -double.infinity;
  for (var t = 0; t < triangleCount; t++) {
    final x = centroids[t * 3],
        y = centroids[t * 3 + 1],
        z = centroids[t * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  final sx = maxX > minX ? 1023.0 / (maxX - minX) : 0.0;
  final sy = maxY > minY ? 1023.0 / (maxY - minY) : 0.0;
  final sz = maxZ > minZ ? 1023.0 / (maxZ - minZ) : 0.0;

  final keys = Uint32List(triangleCount);
  for (var t = 0; t < triangleCount; t++) {
    keys[t] =
        (_spread(((centroids[t * 3] - minX) * sx).round()) << 2) |
        (_spread(((centroids[t * 3 + 1] - minY) * sy).round()) << 1) |
        _spread(((centroids[t * 3 + 2] - minZ) * sz).round());
  }
  final order = Uint32List(triangleCount);
  for (var t = 0; t < triangleCount; t++) {
    order[t] = t;
  }
  // Sorting a typed list of ids by key, tie-broken by id, so the order is a
  // total order and the result cannot drift between runs or platforms.
  final list = order.toList(growable: false)
    ..sort((a, b) => keys[a] != keys[b] ? keys[a] - keys[b] : a - b);
  return Uint32List.fromList(list);
}

/// Spreads ten bits so they can be interleaved three ways.
int _spread(int v) {
  var x = v & 0x3ff;
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  x = (x | (x << 2)) & 0x09249249;
  return x;
}
