import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'package:scene3d/src/virtual_geometry/bake/weld_soup.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // A mesh without its finest levels still has to draw a complete surface from
  // every camera.
  final mesh = bakeClusterMesh(
    icosphere(4, radius: 3).positions,
    icosphere(4).indices,
  ).mesh;

  test('a half-loaded asset still draws a watertight surface', () {
    for (final resident in [0, 1, 2, 3]) {
      mesh.residentLevel = resident;
      for (final distance in const [4.0, 9.0, 40.0]) {
        final cut = ClusterCutSelector(
          mesh,
        ).select(eyeX: distance, eyeY: 0, eyeZ: 0, projectionScale: 1200);
        final where = 'resident $resident, eye $distance';
        expect(cut.length, greaterThan(0), reason: where);

        // The same crack test as always, over the truncated DAG.
        final indices = Uint32List(cut.indexCount);
        writeCutIndices(mesh, cut, indices);
        final positions = Float32List(indices.length * 3);
        for (var i = 0; i < indices.length; i++) {
          final v = indices[i];
          positions[i * 3] = mesh.positions[v * 3];
          positions[i * 3 + 1] = mesh.positions[v * 3 + 1];
          positions[i * 3 + 2] = mesh.positions[v * 3 + 2];
        }
        final welded = weldSoup(
          positions,
          Uint32List.fromList([for (var i = 0; i < indices.length; i++) i]),
          epsilon: 1e-5,
        );
        final graph = TriangleGraph.of(
          welded.indices,
          welded.positions.length ~/ 3,
        );
        var open = 0;
        for (var e = 0; e < graph.edgeCount; e++) {
          if (graph.isOpen(e)) open++;
        }
        expect(open, 0, reason: 'a hole at $where');
      }
    }
    mesh.residentLevel = 0;
  });

  test('a coarser residency draws fewer triangles, never more', () {
    var previous = 1 << 30;
    for (final resident in [0, 1, 2, 3, 4]) {
      mesh.residentLevel = resident;
      final cut = ClusterCutSelector(
        mesh,
      ).select(eyeX: 4, eyeY: 0, eyeZ: 0, projectionScale: 1200);
      expect(cut.triangleCount, lessThanOrEqualTo(previous));
      previous = cut.triangleCount;
    }
    mesh.residentLevel = 0;
  });

  test('a fully loaded asset is unchanged by the rule', () {
    mesh.residentLevel = 0;
    final complete = ClusterCutSelector(
      mesh,
    ).select(eyeX: 6, eyeY: 0, eyeZ: 0, projectionScale: 1200);
    expect(mesh.isComplete, isTrue);
    expect(complete.length, greaterThan(0));
    // Every level in the cut is one the asset holds.
    for (var i = 0; i < complete.length; i++) {
      expect(
        mesh.clusters.level[complete.clusters[i]],
        greaterThanOrEqualTo(0),
      );
    }
  });

  test('the cut asks for the level it is missing', () {
    // What a loader listens to: the cut is clamped, so the asset is being
    // drawn coarser than the budget asked for, and the next level down is
    // what would fix it.
    mesh.residentLevel = 3;
    final clamped = ClusterCutSelector(
      mesh,
    ).select(eyeX: 3.2, eyeY: 0, eyeZ: 0, projectionScale: 2000);
    var atLeaf = 0;
    for (var i = 0; i < clamped.length; i++) {
      if (mesh.clusters.level[clamped.clusters[i]] == 3) atLeaf++;
    }
    expect(
      atLeaf,
      greaterThan(0),
      reason: 'nothing was clamped, so nothing would be asked for',
    );
    mesh.residentLevel = 0;
  });
}
