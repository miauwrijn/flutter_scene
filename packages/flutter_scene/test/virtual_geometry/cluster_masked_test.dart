import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/mesh_content_hash.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // Separate cards, each a quad of two triangles.
  ({Float32List p, Uint32List i}) cards(int n) {
    final rnd = math.Random(7);
    final p = <double>[], ix = <int>[];
    for (var k = 0; k < n; k++) {
      final x = rnd.nextDouble() * 2, y = rnd.nextDouble() * 2;
      final z = rnd.nextDouble() * 2, a = rnd.nextDouble() * math.pi;
      final dx = math.cos(a) * 0.1, dy = math.sin(a) * 0.1;
      final b = p.length ~/ 3;
      p.addAll([
        x,
        y,
        z,
        x + dx,
        y + dy,
        z,
        x + dx,
        y + dy,
        z + 0.15,
        x,
        y,
        z + 0.15,
      ]);
      ix.addAll([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    return (p: Float32List.fromList(p), i: Uint32List.fromList(ix));
  }

  double area(ClusterMesh mesh, int level) {
    final ix = mesh.levelIndices(level);
    final p = mesh.positions;
    var total = 0.0;
    for (var t = 0; t < ix.length; t += 3) {
      final a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      final ux = p[b] - p[a],
          uy = p[b + 1] - p[a + 1],
          uz = p[b + 2] - p[a + 2];
      final vx = p[c] - p[a],
          vy = p[c + 1] - p[a + 1],
          vz = p[c + 2] - p[a + 2];
      final cx = uy * vz - uz * vy,
          cy = uz * vx - ux * vz,
          cz = ux * vy - uy * vx;
      total += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz);
    }
    return total;
  }

  test('a masked bake keeps every card whole at every level', () {
    final c = cards(600);
    final mesh = bakeClusterMesh(c.p, c.i, lockOpenEdges: true).mesh;
    final full = area(mesh, 0);
    for (var l = 1; l < mesh.levels; l++) {
      expect(area(mesh, l), closeTo(full, full * 1e-4), reason: 'level $l');
    }
  });

  // Every bake locks its open edges by default since bake version 9 (a
  // mesh's rim meets the next mesh); an unlocked one is still its own bake.
  test('and is a different bake from an unlocked one of the same geometry', () {
    final c = cards(50);
    final masked = bakeClusterMesh(c.p, c.i).mesh;
    final opaque = bakeClusterMesh(c.p, c.i, lockOpenEdges: false).mesh;
    expect(masked.contentHash, isNot(opaque.contentHash));
    expect(masked.contentHash, meshContentHash(c.p, c.i, variant: 1));
  });
}
