import 'dart:math' as math;

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('builds a DAG that halves at every level', () {
    final sphere = icosphere(4); // 5120 triangles
    final baked = bakeClusterMesh(sphere.positions, sphere.indices);
    final report = baked.report;

    expect(report.levels, greaterThanOrEqualTo(4), reason: '$report');
    expect(report.trianglesPerLevel.first, 5120);
    for (var l = 1; l < report.levels; l++) {
      expect(
        report.trianglesPerLevel[l],
        lessThan(report.trianglesPerLevel[l - 1]),
        reason: 'level $l did not shrink\n$report',
      );
    }
    expect(report.coarsestShare, lessThan(0.2), reason: '$report');
  });

  test('every cluster is monotonic against the one that replaces it', () {
    final sphere = icosphere(4);
    final mesh = bakeClusterMesh(sphere.positions, sphere.indices).mesh;
    final c = mesh.clusters;

    for (var i = 0; i < c.length; i++) {
      expect(
        c.parentError[i],
        greaterThanOrEqualTo(c.lodError[i]),
        reason: 'cluster $i would be replaced by something finer than itself',
      );
      if (!c.parentError[i].isFinite) continue;
      // The parent's sphere has to contain the child's, or the projected
      // error is not monotonic and the cut can pick two levels at once.
      final dx = c.parentSphere[i * 4] - c.lodSphere[i * 4];
      final dy = c.parentSphere[i * 4 + 1] - c.lodSphere[i * 4 + 1];
      final dz = c.parentSphere[i * 4 + 2] - c.lodSphere[i * 4 + 2];
      final distance = math.sqrt(dx * dx + dy * dy + dz * dz);
      expect(
        distance + c.lodSphere[i * 4 + 3],
        lessThanOrEqualTo(c.parentSphere[i * 4 + 3] + 1e-4),
        reason: 'cluster $i sticks out of its parent',
      );
    }
  });

  test('level 0 is the source mesh, cluster for cluster', () {
    final sphere = icosphere(3);
    final mesh = bakeClusterMesh(sphere.positions, sphere.indices).mesh;

    expect(mesh.levelTriangleCount(0), sphere.indices.length ~/ 3);
    expect(mesh.levels, mesh.levelStart.length);
    for (
      var c = mesh.levelStart[0];
      c < mesh.levelStart[0] + mesh.levelCount[0];
      c++
    ) {
      expect(mesh.clusters.level[c], 0);
      expect(mesh.clusters.lodError[c], 0);
      expect(mesh.clusters.triangleCountOf(c), lessThanOrEqualTo(128));
    }
    // The root level is drawable on its own: nothing can replace it.
    final last = mesh.levels - 1;
    for (
      var c = mesh.levelStart[last];
      c < mesh.levelStart[last] + mesh.levelCount[last];
      c++
    ) {
      expect(mesh.clusters.parentError[c], double.infinity);
    }
  });

  test('a coarse level is still the same shape', () {
    final sphere = icosphere(4, radius: 2);
    final mesh = bakeClusterMesh(sphere.positions, sphere.indices).mesh;
    final level = mesh.levels - 1;
    final indices = mesh.levelIndices(level);

    expect(indices, isNotEmpty);
    for (final v in indices) {
      final x = mesh.positions[v * 3];
      final y = mesh.positions[v * 3 + 1];
      final z = mesh.positions[v * 3 + 2];
      expect(math.sqrt(x * x + y * y + z * z), closeTo(2, 0.25));
    }
  });

  test('is deterministic, and says so in the report', () {
    final sphere = icosphere(3);
    final a = bakeClusterMesh(sphere.positions, sphere.indices);
    final b = bakeClusterMesh(sphere.positions, sphere.indices);
    expect(a.mesh.positions, b.mesh.positions);
    expect(a.mesh.indices, b.mesh.indices);
    expect(a.report.trianglesPerLevel, b.report.trianglesPerLevel);
    expect(a.report.stalled, isFalse);
  });

  test('soup that cannot simplify stops instead of spinning', () {
    // Loose triangles with no shared edges at all: every edge is open, so
    // every vertex is locked and nothing can collapse.
    final loose = unweld(icosphere(2), drift: 0.01);
    final baked = bakeClusterMesh(loose.positions, loose.indices);
    expect(baked.report.stalled, isTrue, reason: '${baked.report}');
    expect(baked.mesh.levels, greaterThanOrEqualTo(1));
  });
}
