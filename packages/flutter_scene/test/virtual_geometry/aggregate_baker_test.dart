import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';
import 'cluster_cut.dart';
import 'package:flutter_test/flutter_test.dart';

/// Loose square leaves, two triangles each, inside a sphere.
({
  Float32List positions,
  Float32List normals,
  Float32List colors,
  Uint32List indices,
  Uint32List leafOf,
})
_cloud(int leaves) {
  final rng = math.Random(3);
  final p = <double>[], n = <double>[], c = <double>[];
  final idx = <int>[], leaf = <int>[];
  for (var l = 0; l < leaves; l++) {
    double x, y, z;
    do {
      x = rng.nextDouble() * 2 - 1;
      y = rng.nextDouble() * 2 - 1;
      z = rng.nextDouble() * 2 - 1;
    } while (x * x + y * y + z * z > 1);
    x *= 3;
    y *= 3;
    z = 6 + z * 3;
    final base = p.length ~/ 3;
    for (final (dx, dy) in const [
      (0.0, 0.0),
      (0.1, 0.0),
      (0.1, 0.1),
      (0.0, 0.1),
    ]) {
      p.addAll([x + dx, y + dy, z]);
      n.addAll([0, 0, 1]);
      c.addAll([0.2, 0.5 + 0.3 * rng.nextDouble(), 0.1, rng.nextDouble()]);
    }
    idx.addAll([base, base + 1, base + 2, base, base + 2, base + 3]);
    leaf.addAll([l, l]);
  }
  return (
    positions: Float32List.fromList(p),
    normals: Float32List.fromList(n),
    colors: Float32List.fromList(c),
    indices: Uint32List.fromList(idx),
    leafOf: Uint32List.fromList(leaf),
  );
}

double _area(ClusterMesh m, Uint32List indices) {
  var a = 0.0;
  final p = m.positions;
  for (var i = 0; i < indices.length; i += 3) {
    final i0 = indices[i] * 3, i1 = indices[i + 1] * 3, i2 = indices[i + 2] * 3;
    final ux = p[i1] - p[i0],
        uy = p[i1 + 1] - p[i0 + 1],
        uz = p[i1 + 2] - p[i0 + 2];
    final vx = p[i2] - p[i0],
        vy = p[i2 + 1] - p[i0 + 1],
        vz = p[i2 + 2] - p[i0 + 2];
    final cx = uy * vz - uz * vy,
        cy = uz * vx - ux * vz,
        cz = ux * vy - uy * vx;
    a += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz);
  }
  return a;
}

void main() {
  test('a cloud baked without its source is the trimmed bake', () {
    final c = _cloud(3000);
    ClusterMesh bake(bool drop) => bakeAggregateAssembly(
      positions: c.positions,
      normals: c.normals,
      indices: c.indices,
      leafOfTriangle: c.leafOf,
      colors: c.colors,
      voxelFromGrowth: 0,
      dropSource: drop,
    ).mesh;
    final whole = trimToLevel(bake(false), 1), dropped = bake(true);
    expect(dropped.levels, greaterThan(1));
    expect(
      ClusterMeshCodec.encode([dropped]),
      ClusterMeshCodec.encode([whole]),
    );
  });

  final cloud = _cloud(8000);
  final watch = Stopwatch()..start();
  final mesh = bakeAggregateMesh(
    positions: cloud.positions,
    normals: cloud.normals,
    indices: cloud.indices,
    leafOfTriangle: cloud.leafOf,
    colors: cloud.colors,
  );
  watch.stop();

  test('a cloud of leaves thins level by level, keeping its leaf area', () {
    // ignore: avoid_print
    print(
      'foliage bake: ${watch.elapsedMilliseconds} ms, ${mesh.levels} levels, '
      '${[for (var l = 0; l < mesh.levels; l++) mesh.levelTriangleCount(l)]} '
      'errors ${mesh.levelError.map((e) => e.toStringAsFixed(3)).toList()}',
    );
    expect(mesh.levels, greaterThanOrEqualTo(5));
    expect(mesh.levelTriangleCount(0), 16000);
    final area0 = _area(mesh, mesh.levelIndices(0));
    for (var l = 1; l < mesh.levels; l++) {
      // A leaf merges only with a neighbor within reach, so sparse levels lose
      // less than a dense one.
      final before = mesh.levelTriangleCount(l - 1);
      expect(
        mesh.levelTriangleCount(l),
        lessThan(l <= 2 ? before * 0.8 : before),
      );
      final area = _area(mesh, mesh.levelIndices(l));
      // Kept while the survivors grow (sqrt 2 a level, up to maxGrowth 2: two
      // levels); thinning past that, never growing.
      if (l <= 2) {
        expect(area, closeTo(area0, area0 * 0.02), reason: 'level $l');
      } else {
        expect(area, lessThanOrEqualTo(area0 * 1.02), reason: 'level $l');
        expect(area, greaterThan(area0 / math.pow(2, l - 1)), reason: '$l');
      }
      expect(mesh.levelError[l], greaterThanOrEqualTo(mesh.levelError[l - 1]));
    }
    expect(mesh.colors!.length, mesh.positions.length ~/ 3 * 4);
  });

  test('twigs leave at the first coarsening and never grow', () {
    final twig = Uint8List(cloud.leafOf.length);
    for (var t = 0; t < twig.length; t++) {
      if (cloud.leafOf[t] % 4 == 0) twig[t] = 1;
    }
    final m = bakeAggregateMesh(
      positions: cloud.positions,
      normals: cloud.normals,
      indices: cloud.indices,
      leafOfTriangle: cloud.leafOf,
      twigOfTriangle: twig,
    );
    // A quarter of the pieces are twigs, which are gone at level 1.
    expect(m.levelTriangleCount(1), lessThan(16000 * 3 / 4 * 0.7));
    expect(m.levelTriangleCount(1), greaterThan(16000 * 3 / 8 * 0.9));
  });

  test('the cut is the leaves near and few far, and never loses area', () {
    final selector = ClusterCutSelector(mesh);
    final area0 = _area(mesh, mesh.levelIndices(0));
    var previous = 1 << 30;
    for (final d in [2.0, 20.0, 80.0, 300.0]) {
      final cut = selector.select(
        eyeX: d,
        eyeY: 0,
        eyeZ: 6,
        projectionScale: 1000,
      );
      final indices = Uint32List(cut.indexCount);
      writeCutIndices(mesh, cut, indices);
      final tris = cut.triangleCount;
      expect(tris, lessThanOrEqualTo(previous));
      previous = tris;
      // Every leaf is stood for once, at its area while the others may still
      // grow.
      if (d <= 80) {
        expect(
          _area(mesh, indices),
          closeTo(area0, area0 * 0.03),
          reason: '$d m',
        );
      }
    }
    expect(previous, lessThanOrEqualTo(mesh.levelTriangleCount(0) ~/ 2));
    final loose = selector.select(
      eyeX: 300,
      eyeY: 0,
      eyeZ: 6,
      projectionScale: 1000,
      pixelError: 4,
    );
    expect(
      loose.triangleCount,
      lessThanOrEqualTo(mesh.levelTriangleCount(0) ~/ 8),
    );
  });
}
