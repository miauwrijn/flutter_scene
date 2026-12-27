import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // What a renderer swapping the flat geometry for a DAG has to be able to
  // assume: at the finest cut it is drawing *the same mesh*, corner for
  // corner and facing the same way. A winding flip or a normal sign error
  // here is a model rendered inside out, and it would not look like a
  // level-of-detail bug at all.
  test('the finest cut is the source mesh, triangle for triangle', () {
    final source = icosphere(3, radius: 3);
    final mesh = bakeClusterMesh(source.positions, source.indices).mesh;

    // the pixel error = 0 selects exactly level 0: every coarser cluster carries a positive
    // error, and only level 0 carries none.
    final cut = ClusterCutSelector(
      mesh,
    ).select(eyeX: 10, eyeY: 0, eyeZ: 0, projectionScale: 1000, pixelError: 0);
    for (var i = 0; i < cut.length; i++) {
      expect(mesh.clusters.level[cut.clusters[i]], 0);
    }
    expect(cut.triangleCount, source.indices.length ~/ 3);

    final indices = Uint32List(cut.indexCount);
    writeCutIndices(mesh, cut, indices);

    expect(
      _triangleKeys(mesh.positions, indices),
      _triangleKeys(source.positions, source.indices),
      reason: 'the finest cut is not the mesh it was baked from',
    );
  });

  test('shading normals still face outwards', () {
    final source = icosphere(3, radius: 3);
    final mesh = bakeClusterMesh(source.positions, source.indices).mesh;
    // On a sphere at the origin every normal is its own position, normalized,
    // which makes this the one shape where "outwards" is checkable without
    // trusting the thing being checked.
    for (var v = 0; v < mesh.vertexCount; v++) {
      final x = mesh.positions[v * 3];
      final y = mesh.positions[v * 3 + 1];
      final z = mesh.positions[v * 3 + 2];
      final length = math.sqrt(x * x + y * y + z * z);
      if (length < 1e-9) continue;
      final dot =
          (mesh.normals[v * 3] * x +
              mesh.normals[v * 3 + 1] * y +
              mesh.normals[v * 3 + 2] * z) /
          length;
      expect(dot, greaterThan(0.8), reason: 'vertex $v shades inward');
    }
  });

  test('winding survives every level', () {
    // A coarse level of a closed convex shape must still wind the same way:
    // the geometric normal of each triangle points away from the center.
    final mesh = bakeClusterMesh(
      icosphere(4, radius: 2).positions,
      icosphere(4).indices,
    ).mesh;
    for (var level = 0; level < mesh.levels; level++) {
      final indices = mesh.levelIndices(level);
      var inward = 0;
      for (var t = 0; t + 2 < indices.length; t += 3) {
        final a = indices[t], b = indices[t + 1], c = indices[t + 2];
        final ax = mesh.positions[a * 3],
            ay = mesh.positions[a * 3 + 1],
            az = mesh.positions[a * 3 + 2];
        final ux = mesh.positions[b * 3] - ax,
            uy = mesh.positions[b * 3 + 1] - ay,
            uz = mesh.positions[b * 3 + 2] - az;
        final vx = mesh.positions[c * 3] - ax,
            vy = mesh.positions[c * 3 + 1] - ay,
            vz = mesh.positions[c * 3 + 2] - az;
        final nx = uy * vz - uz * vy;
        final ny = uz * vx - ux * vz;
        final nz = ux * vy - uy * vx;
        if (nx * ax + ny * ay + nz * az < 0) inward++;
      }
      // A simplified level has a few triangles whose own plane tips inward on
      // a curved surface; a *flipped* level has half of them.
      expect(
        inward / (indices.length / 3),
        lessThan(0.1),
        reason: 'level $level is wound the other way',
      );
    }
  });
}

/// Every triangle as its three rounded corners, the smallest first, which keeps
/// the winding.
List<String> _triangleKeys(Float32List positions, Uint32List indices) {
  String corner(int v) =>
      '${(positions[v * 3] * 1e4).round()},'
      '${(positions[v * 3 + 1] * 1e4).round()},'
      '${(positions[v * 3 + 2] * 1e4).round()}';

  final keys = <String>[];
  for (var t = 0; t + 2 < indices.length; t += 3) {
    final corners = [
      corner(indices[t]),
      corner(indices[t + 1]),
      corner(indices[t + 2]),
    ];
    var at = 0;
    for (var i = 1; i < 3; i++) {
      if (corners[i].compareTo(corners[at]) < 0) at = i;
    }
    keys.add(
      '${corners[at]}|${corners[(at + 1) % 3]}|${corners[(at + 2) % 3]}',
    );
  }
  return keys..sort();
}
