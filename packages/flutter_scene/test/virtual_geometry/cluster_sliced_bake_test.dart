import 'package:scene3d/src/virtual_geometry/bake/time_slice.dart';
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('a sliced bake is the same bake, in pieces', () async {
    final source = icosphere(3);
    final straight = bakeClusterMesh(source.positions, source.indices);
    // A zero budget yields after every step, which is the harshest slicing
    // there is and the one that would expose any state the generator carries
    // across a suspension.
    final slice = TimeSlice(budget: Duration.zero);
    final sliced = await bakeClusterMeshSliced(
      source.positions,
      source.indices,
      slice: slice,
    );

    expect(slice.yields, greaterThan(4), reason: 'it did not actually slice');
    expect(sliced.mesh.positions, straight.mesh.positions);
    expect(sliced.mesh.normals, straight.mesh.normals);
    expect(sliced.mesh.indices, straight.mesh.indices);
    expect(sliced.mesh.clusters.lodError, straight.mesh.clusters.lodError);
    expect(sliced.mesh.contentHash, straight.mesh.contentHash);
    expect(sliced.report.trianglesPerLevel, straight.report.trianglesPerLevel);
  });

  test('an empty mesh finishes rather than hanging', () async {
    final result = await bakeClusterMeshSliced(Float32List(0), Uint32List(0));
    expect(result.mesh.levels, 0);
    expect(result.report.levels, 0);
  });
}
