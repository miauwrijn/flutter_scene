import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'package:scene3d/src/virtual_geometry/bake/weld_soup.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final full = bakeClusterMesh(
    icosphere(4, radius: 2).positions,
    icosphere(4).indices,
  ).mesh;

  test('a trimmed asset is the coarse half of the same DAG', () {
    final trimmed = trimToLevel(full, 3);
    expect(trimmed.residentLevel, 3);
    expect(trimmed.isComplete, isFalse);
    expect(trimmed.levels, full.levels - 3);
    expect(trimmed.vertexCount, lessThan(full.vertexCount));
    expect(trimmed.indices.length, lessThan(full.indices.length));
    expect(trimmed.contentHash, full.contentHash);

    // Level by level it is the same geometry, just renumbered.
    for (var l = 0; l < trimmed.levels; l++) {
      expect(
        trimmed.levelTriangleCount(l),
        full.levelTriangleCount(l + 3),
        reason: 'level $l',
      );
    }
  });

  test('it draws the same surface, watertight', () {
    final trimmed = trimToLevel(full, 2);
    for (final distance in const [3.0, 10.0, 60.0]) {
      final cut = ClusterCutSelector(
        trimmed,
      ).select(eyeX: distance, eyeY: 0, eyeZ: 0, projectionScale: 1200);
      expect(cut.length, greaterThan(0));
      final indices = Uint32List(cut.indexCount);
      writeCutIndices(trimmed, cut, indices);
      final positions = Float32List(indices.length * 3);
      for (var i = 0; i < indices.length; i++) {
        final v = indices[i];
        positions[i * 3] = trimmed.positions[v * 3];
        positions[i * 3 + 1] = trimmed.positions[v * 3 + 1];
        positions[i * 3 + 2] = trimmed.positions[v * 3 + 2];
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
      for (var e = 0; e < graph.edgeCount; e++) {
        expect(graph.isOpen(e), isFalse, reason: 'a hole at $distance m');
      }
    }
  });

  test('the same cut, whether the fine levels are there or not', () {
    // Far enough away that the cut never wanted them: trimming is then
    // invisible, which is the whole promise.
    final trimmed = trimToLevel(full, 2);
    final near = ClusterCutSelector(
      full,
    ).select(eyeX: 300, eyeY: 0, eyeZ: 0, projectionScale: 1000);
    final far = ClusterCutSelector(
      trimmed,
    ).select(eyeX: 300, eyeY: 0, eyeZ: 0, projectionScale: 1000);
    expect(far.triangleCount, near.triangleCount);
  });

  test('trimming to nothing or past the end is a no-op', () {
    expect(identical(trimToLevel(full, 0), full), isTrue);
    expect(identical(trimToLevel(full, full.levels), full), isTrue);
  });
}
