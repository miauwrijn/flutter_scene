import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/surface_distance.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // Two nearly parallel sheets give the error quadric a minimum that slides
  // along them at almost no cost, which can throw vertices far outside the
  // solid while the level claims a small error.
  final sheet = plate(
    90,
    120,
    cell: 0.02,
    thickness: 0.003,
    height: (x, y) => 0.06 * math.sin(x * 21) * (0.6 + 0.2 * y),
  );
  final mesh = bakeClusterMesh(sheet.positions, sheet.indices).mesh;

  test('no level strays from the sheet further than its error says', () {
    final b = mesh.bounds;
    double outside(double q, double lo, double hi) =>
        q < lo ? lo - q : (q > hi ? q - hi : 0.0);
    for (var l = 1; l < mesh.levels; l++) {
      final first = mesh.levelStart[l];
      var worst = 0.0;
      for (var c = first; c < first + mesh.levelCount[l]; c++) {
        final f = mesh.clusters.firstIndex[c];
        for (var i = f; i < f + mesh.clusters.indexCount[c]; i++) {
          final v = mesh.indices[i];
          final d = [
            outside(mesh.positions[v * 3], b.min.x, b.max.x),
            outside(mesh.positions[v * 3 + 1], b.min.y, b.max.y),
            outside(mesh.positions[v * 3 + 2], b.min.z, b.max.z),
          ].reduce((a, c) => a > c ? a : c);
          if (d > worst) worst = d;
        }
      }
      expect(
        worst,
        lessThanOrEqualTo(mesh.levelError[l] + 1e-3),
        reason:
            'level $l strays ${worst.toStringAsFixed(3)} m outside the '
            'sheet and claims ${mesh.levelError[l].toStringAsFixed(3)} m',
      );
    }
  });

  test('and it still simplifies', () {
    expect(
      mesh.levelTriangleCount(mesh.levels - 1),
      lessThan(mesh.sourceTriangleCount ~/ 20),
    );
  });

  test('every level claims at least the error it has', () {
    // Measured apart from the bake, from points of the fine surface to the
    // nearest point of each coarse level.
    final fine = mesh.levelIndices(0);
    final samples = [for (var k = 0; k < fine.length; k += 97) fine[k]];
    for (var l = 1; l < mesh.levels; l++) {
      final level = mesh.levelIndices(l);
      final p = mesh.positions;
      final points = Float32List(samples.length * 3);
      for (var k = 0; k < samples.length; k++) {
        for (var a = 0; a < 3; a++) {
          points[k * 3 + a] = p[samples[k] * 3 + a];
        }
      }
      final worst = distanceToSurface(points, p, level);
      expect(
        mesh.levelError[l] + 1e-3,
        greaterThanOrEqualTo(worst),
        reason:
            'level $l claims ${mesh.levelError[l].toStringAsFixed(3)} m '
            'and is ${worst.toStringAsFixed(3)} m off',
      );
    }
  });
}
