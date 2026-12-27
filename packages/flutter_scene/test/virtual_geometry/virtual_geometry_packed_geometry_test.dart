import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:flutter_test/flutter_test.dart';

/// VirtualGeometryTables's packed geometry: what its readers may count on.
void main() {
  // A strip of ground x0 .. x0 + 16, its heights a function of (x, y).
  double height(double x, double y) => 3.7 * math.sin(x * 0.31) + 0.013 * y;
  ClusterMesh tile(double x0) {
    const n = 16;
    final p = <double>[], ix = <int>[];
    for (var j = 0; j <= n; j++) {
      for (var i = 0; i <= n; i++) {
        final x = x0 + i * 1.0, y = 100.1 + j * 1.0;
        p.addAll([x, y, height(x, y)]);
      }
    }
    for (var j = 0; j < n; j++) {
      for (var i = 0; i < n; i++) {
        final a = j * (n + 1) + i;
        ix.addAll([a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]);
      }
    }
    return bakeClusterMesh(
      Float32List.fromList(p),
      Uint32List.fromList(ix),
    ).mesh;
  }

  Set<(double, double, double)> edge(
    VirtualGeometryTables s,
    int id,
    ClusterMesh m,
    double x,
  ) {
    final first = VirtualGeometryTables.unpackIndex(
      s.meshes[id * VirtualGeometryTables.meshTexels * 4 + 3],
    );
    return {
      // Level 0: the ground as it was given.
      for (var t = 0; t < m.sourceTriangleCount; t++)
        for (var k = 0; k < 3; k++)
          if ((s.cornerOf(id, first + t, k).x - x).abs() < 1e-3)
            (
              s.cornerOf(id, first + t, k).x,
              s.cornerOf(id, first + t, k).y,
              s.cornerOf(id, first + t, k).z,
            ),
    };
  }

  test('two meshes round the vertices they share alike', () {
    final a = tile(-700.3), b = tile(-684.3);
    final s = VirtualGeometryTables();
    final ia = s.addMesh(a), ib = s.addMesh(b);
    final ea = edge(s, ia, a, -684.3), eb = edge(s, ib, b, -684.3);
    expect(ea, hasLength(17));
    expect(eb, ea);
  });

  test('a position keeps to a thirtieth of a millimetre', () {
    final a = tile(-700.3);
    final s = VirtualGeometryTables();
    final id = s.addMesh(a);
    final first = VirtualGeometryTables.unpackIndex(
      s.meshes[id * VirtualGeometryTables.meshTexels * 4 + 3],
    );
    for (var i = 0; i < a.indices.length; i++) {
      final c = s.cornerOf(id, first + i ~/ 3, i % 3), v = a.indices[i] * 3;
      expect(c.x, closeTo(a.positions[v], 3.1e-5));
      expect(c.y, closeTo(a.positions[v + 1], 3.1e-5));
      expect(c.z, closeTo(a.positions[v + 2], 3.1e-5));
    }
  });

  test('reserved geometry moves the tables behind it', () {
    final plain = VirtualGeometryTables()..addMesh(tile(3));
    final s = VirtualGeometryTables()..addMesh(tile(3));
    final epoch = s.geometryEpoch;
    s.reserveGeometry(vertices: 100, triangles: 50);
    expect(s.geometryEpoch, isNot(epoch));
    plain.addMesh(tile(90));
    s.addMesh(tile(90));
    expect(s.vertices, plain.vertices);
    expect(s.triangles.length, plain.triangles.length);
    for (var i = 0; i < s.triangles.length; i++) {
      expect(s.triangles[i], plain.triangles[i] + (i.isEven ? 100 : 0));
    }
    for (final t in [0, 200, 600]) {
      expect(s.cornerOf(1, 50 + t, 1), plain.cornerOf(1, t, 1));
    }
    s.reserveGeometry(vertices: 0, triangles: 0);
    expect(s.vertices, plain.vertices);
    expect(s.triangles, plain.triangles);
    expect(s.clusters, plain.clusters);
  });
}
