import 'package:scene3d/src/virtual_geometry/bake/cluster_partition.dart';
import 'package:scene3d/src/virtual_geometry/bake/group_partition.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';
import 'dart:typed_data';

void main() {
  test('every triangle lands in exactly one cluster, none over the cap', () {
    final sphere = icosphere(4); // 5120 triangles
    final graph = TriangleGraph.of(
      sphere.indices,
      sphere.positions.length ~/ 3,
    );
    final clusters = partitionIntoClusters(
      sphere.positions,
      sphere.indices,
      graph,
    );

    final seen = <int>{};
    for (final c in clusters) {
      expect(c.length, lessThanOrEqualTo(128));
      expect(c, isNotEmpty);
      for (final t in c) {
        expect(seen.add(t), isTrue, reason: 'triangle $t is in two clusters');
      }
    }
    expect(seen.length, sphere.indices.length ~/ 3);
    // 5120 triangles at 128 a cluster is 40 if nothing is wasted.
    expect(clusters.length, lessThanOrEqualTo(45));
  });

  test('clusters are connected runs, not scattered triangles', () {
    final sphere = icosphere(4);
    final graph = TriangleGraph.of(
      sphere.indices,
      sphere.positions.length ~/ 3,
    );
    final clusters = partitionIntoClusters(
      sphere.positions,
      sphere.indices,
      graph,
    );
    // A compact cluster of 128 triangles has a perimeter of about 40 edges, a
    // scattered one nearer 384.
    final clusterOf = Uint32List(sphere.indices.length ~/ 3);
    for (var c = 0; c < clusters.length; c++) {
      for (final t in clusters[c]) {
        clusterOf[t] = c;
      }
    }
    var boundary = 0;
    for (var e = 0; e < graph.edgeCount; e++) {
      if (graph.isOpen(e)) continue;
      if (clusterOf[graph.edgeTri0[e]] != clusterOf[graph.edgeTri1[e]]) {
        boundary++;
      }
    }
    expect(boundary / clusters.length, lessThan(90));
  });

  test('groups gather neighbors, and no cluster is left alone', () {
    final sphere = icosphere(4);
    final graph = TriangleGraph.of(
      sphere.indices,
      sphere.positions.length ~/ 3,
    );
    final clusters = partitionIntoClusters(
      sphere.positions,
      sphere.indices,
      graph,
    );
    final clusterOf = Uint32List(sphere.indices.length ~/ 3);
    for (var c = 0; c < clusters.length; c++) {
      for (final t in clusters[c]) {
        clusterOf[t] = c;
      }
    }
    final groups = partitionIntoGroups(clusters, graph, clusterOf);

    final seen = <int>{};
    for (final g in groups) {
      expect(g.length, greaterThan(1), reason: 'a group of one cannot shrink');
      for (final c in g) {
        expect(seen.add(c), isTrue, reason: 'cluster $c is in two groups');
      }
    }
    expect(seen.length, clusters.length);
  });
}
