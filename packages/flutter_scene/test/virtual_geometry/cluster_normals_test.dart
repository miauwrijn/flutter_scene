import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // A twelve-sided column with smooth normals: 30 degrees between faces, past
  // the bake's crease angle.
  ({Float32List positions, Float32List normals, Uint32List indices}) column(
    int sides,
    int rings,
  ) {
    final p = <double>[], n = <double>[], ix = <int>[];
    for (var r = 0; r <= rings; r++) {
      for (var s = 0; s < sides; s++) {
        final a = s / sides * 2 * math.pi;
        p.addAll([math.cos(a), math.sin(a), r * 3 / rings]);
        n.addAll([math.cos(a), math.sin(a), 0]);
      }
    }
    for (var r = 0; r < rings; r++) {
      for (var s = 0; s < sides; s++) {
        final a = r * sides + s, b = r * sides + (s + 1) % sides;
        final c = a + sides, d = b + sides;
        ix.addAll([a, b, d, a, d, c]);
      }
    }
    return (
      positions: Float32List.fromList(p),
      normals: Float32List.fromList(n),
      indices: Uint32List.fromList(ix),
    );
  }

  test('level 0 shades with the normals it was given', () {
    final c = column(12, 40);
    final mesh = bakeClusterMesh(
      c.positions,
      c.indices,
      normals: c.normals,
    ).mesh;
    final start = mesh.levelStart[0];
    var checked = 0;
    for (var k = start; k < start + mesh.levelCount[0]; k++) {
      final first = mesh.clusters.firstIndex[k];
      for (var i = first; i < first + mesh.clusters.indexCount[k]; i++) {
        final v = mesh.indices[i];
        final x = mesh.positions[v * 3], y = mesh.positions[v * 3 + 1];
        final len = math.sqrt(x * x + y * y);
        // Smooth: the normal points straight out from the axis.
        expect(mesh.normals[v * 3], closeTo(x / len, 1e-4));
        expect(mesh.normals[v * 3 + 1], closeTo(y / len, 1e-4));
        expect(mesh.normals[v * 3 + 2], closeTo(0, 1e-4));
        checked++;
      }
    }
    expect(checked, greaterThan(0));
  });

  test('without them the crease angle decides, as before', () {
    final c = column(12, 40);
    final mesh = bakeClusterMesh(c.positions, c.indices).mesh;
    // Faceted: some vertex normal is off the radial direction.
    var faceted = false;
    for (var v = 0; v < mesh.vertexCount && !faceted; v++) {
      final x = mesh.positions[v * 3], y = mesh.positions[v * 3 + 1];
      final len = math.sqrt(x * x + y * y);
      if ((mesh.normals[v * 3] - x / len).abs() > 0.05) faceted = true;
    }
    expect(faceted, isTrue);
  });
}
