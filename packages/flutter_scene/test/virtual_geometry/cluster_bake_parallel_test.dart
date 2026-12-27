import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // A drainer that takes the group jobs off the bake - as the parallel one
  // does on other isolates - must get exactly the bake the plain one does.
  test('a bake drained in batches by someone else is the same bake', () {
    final shape = grid(129, amplitude: 1.5);
    final plain = bakeClusterMesh(shape.positions, shape.indices).mesh;

    final bake = ClusterBake(positions: shape.positions, indices: shape.indices)
      ..groupBatch = 64;
    var batches = 0;
    for (final _ in bake.steps()) {
      final jobs = bake.pendingJobs;
      if (jobs == null) continue;
      batches++;
      // Out of order, the way parallel lanes finish, then put back.
      final results = List<ClusterGroupResult?>.filled(jobs.length, null);
      for (var k = jobs.length - 1; k >= 0; k--) {
        results[k] = simplifyGroup(jobs[k]);
      }
      bake.pendingResults = results.cast<ClusterGroupResult>();
    }
    final drained = bake.result.mesh;
    expect(batches, greaterThan(0));
    expect(drained.contentHash, plain.contentHash);
    expect(drained.positions, plain.positions);
    expect(drained.indices, plain.indices);
    expect(drained.levelError, plain.levelError);
  });
}
