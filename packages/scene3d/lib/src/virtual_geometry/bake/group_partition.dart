import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';

/// Gathers clusters into groups of at most [maxClusters], preferring clusters
/// that share the most boundary, and returns the cluster ids of each group.
///
/// A group is simplified as a unit: edges inside it are free and edges that
/// leave it are locked. A cluster left alone could hardly simplify, so it joins
/// the neighboring group it shares the most edges with, even past
/// [maxClusters].
///
/// With the [positions] and [indices] of the level, a tie goes to the cluster
/// whose center is nearest the group's, which keeps groups round. Otherwise it
/// goes to the lower id.
List<Uint32List> partitionIntoGroups(
  List<Uint32List> clusters,
  TriangleGraph graph,
  Uint32List clusterOfTriangle, {
  int maxClusters = 8,
  Float32List? positions,
  Uint32List? indices,
}) {
  final n = clusters.length;
  if (n == 0) return const [];
  if (n == 1) {
    return [
      Uint32List.fromList(const [0]),
    ];
  }

  // --- Cluster adjacency, weighted by shared edges ---------------------------
  final neighbors = List.generate(n, (_) => <int>[], growable: false);
  final weights = List.generate(n, (_) => <int>[], growable: false);
  for (var e = 0; e < graph.edgeCount; e++) {
    if (graph.isLocked(e)) continue;
    final ca = clusterOfTriangle[graph.edgeTri0[e]];
    final cb = clusterOfTriangle[graph.edgeTri1[e]];
    if (ca == cb) continue;
    _bump(neighbors[ca], weights[ca], cb);
    _bump(neighbors[cb], weights[cb], ca);
  }

  // --- Cluster centers ---------------------------------------------------------
  Float64List? centers;
  if (positions != null && indices != null) {
    centers = Float64List(n * 3);
    for (var c = 0; c < n; c++) {
      var x = 0.0, y = 0.0, z = 0.0;
      for (final t in clusters[c]) {
        for (var k = 0; k < 3; k++) {
          final v = indices[t * 3 + k] * 3;
          x += positions[v];
          y += positions[v + 1];
          z += positions[v + 2];
        }
      }
      final count = math.max(1, clusters[c].length * 3);
      centers[c * 3] = x / count;
      centers[c * 3 + 1] = y / count;
      centers[c * 3 + 2] = z / count;
    }
  }

  // --- Greedy growth ---------------------------------------------------------
  final groupOf = Int32List(n)..fillRange(0, n, -1);
  final groups = <List<int>>[];
  final pending = Int32List(n); // candidate -> accumulated shared edges
  final candidates = <int>[];

  for (var seed = 0; seed < n; seed++) {
    if (groupOf[seed] >= 0) continue;
    final group = <int>[seed];
    groupOf[seed] = groups.length;
    candidates.clear();
    _offer(seed, neighbors, weights, groupOf, pending, candidates);
    var gx = 0.0, gy = 0.0, gz = 0.0;
    if (centers != null) {
      gx = centers[seed * 3];
      gy = centers[seed * 3 + 1];
      gz = centers[seed * 3 + 2];
    }

    while (group.length < maxClusters && candidates.isNotEmpty) {
      var bestAt = -1;
      var bestWeight = -1;
      var bestDistance = double.infinity;
      final mx = gx / group.length,
          my = gy / group.length,
          mz = gz / group.length;
      for (var i = 0; i < candidates.length; i++) {
        final c = candidates[i];
        if (groupOf[c] >= 0) continue;
        final w = pending[c];
        var d = 0.0;
        if (centers != null) {
          final dx = centers[c * 3] - mx;
          final dy = centers[c * 3 + 1] - my;
          final dz = centers[c * 3 + 2] - mz;
          d = dx * dx + dy * dy + dz * dz;
        }
        if (w > bestWeight ||
            (w == bestWeight &&
                bestAt >= 0 &&
                (d < bestDistance ||
                    (d == bestDistance && c < candidates[bestAt])))) {
          bestAt = i;
          bestWeight = w;
          bestDistance = d;
        }
      }
      if (bestAt < 0) break;
      final chosen = candidates[bestAt];
      candidates.removeAt(bestAt);
      groupOf[chosen] = groups.length;
      group.add(chosen);
      if (centers != null) {
        gx += centers[chosen * 3];
        gy += centers[chosen * 3 + 1];
        gz += centers[chosen * 3 + 2];
      }
      _offer(chosen, neighbors, weights, groupOf, pending, candidates);
    }
    for (final c in candidates) {
      pending[c] = 0;
    }
    groups.add(group);
  }

  // --- Fold singletons into the neighbor they share most with ---------------
  for (var g = 0; g < groups.length; g++) {
    final group = groups[g];
    if (group.length != 1) continue;
    final c = group.first;
    var bestGroup = -1;
    var bestWeight = 0;
    for (var i = 0; i < neighbors[c].length; i++) {
      final other = neighbors[c][i];
      final og = groupOf[other];
      if (og == g || og < 0 || groups[og].isEmpty) continue;
      final w = weights[c][i];
      if (w > bestWeight || (w == bestWeight && bestGroup > og)) {
        bestGroup = og;
        bestWeight = w;
      }
    }
    if (bestGroup < 0) continue;
    groups[bestGroup].add(c);
    groupOf[c] = bestGroup;
    group.clear();
  }

  return [
    for (final g in groups)
      if (g.isNotEmpty) Uint32List.fromList(g..sort()),
  ];
}

void _bump(List<int> neighbors, List<int> weights, int other) {
  for (var i = 0; i < neighbors.length; i++) {
    if (neighbors[i] == other) {
      weights[i]++;
      return;
    }
  }
  neighbors.add(other);
  weights.add(1);
}

void _offer(
  int cluster,
  List<List<int>> neighbors,
  List<List<int>> weights,
  Int32List groupOf,
  Int32List pending,
  List<int> candidates,
) {
  final ns = neighbors[cluster];
  for (var i = 0; i < ns.length; i++) {
    final other = ns[i];
    if (groupOf[other] >= 0) continue;
    if (pending[other] == 0 && !candidates.contains(other)) {
      candidates.add(other);
    }
    pending[other] += weights[cluster][i];
  }
}
