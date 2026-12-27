import 'dart:math' as math;

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  void expectSpheresHold(ClusterMesh mesh, String what) {
    final c = mesh.clusters;
    for (var k = 0; k < c.length; k++) {
      final cx = c.bounds[k * 4], cy = c.bounds[k * 4 + 1];
      final cz = c.bounds[k * 4 + 2], r = c.bounds[k * 4 + 3];
      final first = c.firstIndex[k];
      for (var i = first; i < first + c.indexCount[k]; i++) {
        final v = mesh.indices[i];
        final dx = mesh.positions[v * 3] - cx;
        final dy = mesh.positions[v * 3 + 1] - cy;
        final dz = mesh.positions[v * 3 + 2] - cz;
        expect(
          math.sqrt(dx * dx + dy * dy + dz * dz),
          lessThanOrEqualTo(r * 1.0001 + 1e-6),
          reason: '$what: cluster $k (level ${c.level[k]}) misses a vertex',
        );
      }
    }
  }

  test('every cluster sphere holds its triangles', () {
    final g = grid(65, size: 10, amplitude: 1);
    expectSpheresHold(bakeClusterMesh(g.positions, g.indices).mesh, 'plain');
  });

  test('and with texture coordinates riding through the bake', () {
    final t = texturedGrid(65, size: 10, height: 1);
    expectSpheresHold(
      bakeClusterMesh(t.positions, t.indices, uvs: t.uvs).mesh,
      'textured',
    );
  });
}
