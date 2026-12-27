import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/bake/displace_mesh.dart';
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';

// Waves over a map, flat in its left half.
SurfaceDisplacement _waves({double? error, int maxTriangles = 2000000}) =>
    SurfaceDisplacement(
      Float32List.fromList([
        for (var y = 0; y < 64; y++)
          for (var x = 0; x < 64; x++)
            x < 32 ? 0.5 : 0.5 + 0.5 * math.sin((x - 32) * math.pi / 8),
      ]),
      width: 64,
      height: 64,
      scale: 0.2,
      error: error,
      maxTriangles: maxTriangles,
    );

DisplacedMesh _quad(SurfaceDisplacement map) => displaceMesh(
  map,
  positions: Float32List.fromList([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]),
  normals: Float32List.fromList([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
  uvs: Float32List.fromList([0, 0, 1, 0, 1, 1, 0, 1]),
  indices: Uint32List.fromList([0, 2, 1, 0, 3, 2]),
);

// A cube whose faces have their own vertices, normals and coordinates.
DisplacedMesh _cube(SurfaceDisplacement map) {
  final positions = <double>[], normals = <double>[], uvs = <double>[];
  final indices = <int>[];
  for (var axis = 0; axis < 3; axis++) {
    for (final side in [-1.0, 1.0]) {
      final first = positions.length ~/ 3;
      for (final (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]) {
        final p = List.filled(3, 0.0);
        p[axis] = side;
        p[(axis + 1) % 3] = u * 2 - 1;
        p[(axis + 2) % 3] = v * 2 - 1;
        positions.addAll(p);
        normals.addAll([for (var k = 0; k < 3; k++) k == axis ? side : 0.0]);
        // Turned on one side, so that no edge has the same coordinates twice.
        uvs.addAll(side > 0 ? [u, v] : [v * 0.7, u]);
      }
      indices.addAll([
        for (final i in side > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2])
          first + i,
      ]);
    }
  }
  return displaceMesh(
    map,
    positions: Float32List.fromList(positions),
    normals: Float32List.fromList(normals),
    uvs: Float32List.fromList(uvs),
    indices: Uint32List.fromList(indices),
  );
}

void main() {
  test('follows the map as closely as asked', () {
    final map = _waves(error: 0.005);
    final mesh = _quad(map);
    var worst = 0.0;
    for (var t = 0; t < mesh.indices.length; t += 3) {
      final (a, b, c) = (
        mesh.indices[t],
        mesh.indices[t + 1],
        mesh.indices[t + 2],
      );
      for (final (wa, wb) in [(1.0, 0.0), (0.5, 0.5), (0.3, 0.3)]) {
        final wc = 1 - wa - wb;
        double at(Float32List from, int width, int k) =>
            from[a * width + k] * wa +
            from[b * width + k] * wb +
            from[c * width + k] * wc;
        final want = map.offsetAt(at(mesh.uvs, 2, 0), at(mesh.uvs, 2, 1));
        worst = math.max(worst, (at(mesh.positions, 3, 1) - want).abs());
      }
    }
    expect(worst, lessThan(0.0051));
  });

  test('splits only where the map needs it', () {
    final mesh = _quad(_waves());
    var flat = 0, wavy = 0;
    for (var t = 0; t < mesh.indices.length; t += 3) {
      final u =
          [
            for (var k = 0; k < 3; k++) mesh.uvs[mesh.indices[t + k] * 2],
          ].reduce((a, b) => a + b) /
          3;
      // The map repeats, so it is not flat at its left edge.
      if (u > 0.1 && u < 0.45) flat++;
      if (u > 0.55) wavy++;
    }
    expect(wavy, greaterThan(flat * 10));
  });

  test('leaves no gap, also between faces of their own', () {
    final mesh = _cube(_waves());
    expect(mesh.indices.length ~/ 3, greaterThan(500));
    (double, double, double) at(int v) => (
      mesh.positions[v * 3],
      mesh.positions[v * 3 + 1],
      mesh.positions[v * 3 + 2],
    );
    final edges = <Object, int>{};
    for (var t = 0; t < mesh.indices.length; t += 3) {
      for (var k = 0; k < 3; k++) {
        final a = at(mesh.indices[t + k]),
            b = at(mesh.indices[t + (k + 1) % 3]);
        edges[(a, b)] = (edges[(a, b)] ?? 0) + 1;
        edges[(b, a)] = (edges[(b, a)] ?? 0) - 1;
      }
    }
    expect(edges.values.where((count) => count != 0), isEmpty);
  });

  test('turns the normals with the surface', () {
    final mesh = _quad(_waves());
    var steepest = 1.0;
    for (var v = 0; v < mesh.normals.length; v += 3) {
      expect(mesh.normals[v + 1], greaterThan(0));
      steepest = math.min(steepest, mesh.normals[v + 1]);
    }
    expect(steepest, lessThan(0.7));
  });

  test('stops at the most triangles', () {
    final mesh = _quad(_waves(error: 1e-6, maxTriangles: 300));
    expect(mesh.indices.length ~/ 3, inInclusiveRange(20, 300));
  });

  test('bakes into clusters', () {
    final (mesh, _) = bakeClusterJob(
      ClusterBakeRequest(
        positions: Float32List.fromList([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]),
        normals: Float32List.fromList([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
        uvs: Float32List.fromList([0, 0, 1, 0, 1, 1, 0, 1]),
        indices: Uint32List.fromList([0, 2, 1, 0, 3, 2]),
        displacement: _waves(error: 0.001),
      ),
    );
    expect(mesh.sourceTriangleCount, greaterThan(1000));
    expect(mesh.levels, greaterThan(2));
    expect(mesh.bounds.max.y, closeTo(0.1, 0.01));
    expect(mesh.bounds.min.y, closeTo(-0.1, 0.01));
  });

  test('rejects what it cannot use', () {
    expect(
      () => SurfaceDisplacement(Float32List(3), width: 2, height: 2, scale: 1),
      throwsArgumentError,
    );
    expect(
      () => SurfaceDisplacement(
        Float32List(4),
        width: 2,
        height: 2,
        scale: 1,
        repeat: 0,
      ),
      throwsArgumentError,
    );
  });
}
