import 'dart:math' as math;

import 'package:vector_math/vector_math_64.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('a flat plate keeps even triangles at its coarse levels', () {
    // Collapses on a plane cost nothing, so without a preference for even
    // triangles the coarse levels turn into fans of slivers.
    // A square plate with a round opening, cut open along one radius so it is
    // a closed solid.
    final source = plate(
      96,
      24,
      cell: 1,
      thickness: 0.2,
      place: (x, y) {
        final angle = (0.01 + 0.98 * x / 96) * 2 * math.pi;
        final c = math.cos(angle), s = math.sin(angle);
        final edge = 1.5 / math.max(c.abs(), s.abs());
        final radius = 0.55 + (edge - 0.55) * y / 24;
        return (radius * c, -radius * s);
      },
    );
    final mesh = bakeClusterMesh(source.positions, source.indices).mesh;
    expect(mesh.levels, greaterThan(1));

    final p = mesh.positions;
    final coarsest = mesh.levelIndices(mesh.levels - 1);
    var smallest = 180.0;
    for (var t = 0; t < coarsest.length; t += 3) {
      final v = [
        for (var k = 0; k < 3; k++)
          Vector3(
            p[coarsest[t + k] * 3],
            p[coarsest[t + k] * 3 + 1],
            p[coarsest[t + k] * 3 + 2],
          ),
      ];
      final n = (v[1] - v[0]).cross(v[2] - v[0]);
      // Only the large face. The thin rim is strips at any level.
      if (n.length2 < 1e-18 || n.normalized().z < 0.99) continue;
      double angle(Vector3 o, Vector3 a, Vector3 b) {
        final x = a - o, y = b - o;
        return math.acos((x.dot(y) / (x.length * y.length)).clamp(-1.0, 1.0)) *
            180 /
            math.pi;
      }

      smallest = math.min(
        smallest,
        math.min(
          angle(v[0], v[1], v[2]),
          math.min(angle(v[1], v[2], v[0]), angle(v[2], v[0], v[1])),
        ),
      );
    }
    expect(smallest, greaterThan(5), reason: 'slivers at the coarsest level');
  });
}
