import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('a bundle survives the round trip, array for array', () {
    final a = bakeClusterMesh(
      icosphere(3).positions,
      icosphere(3).indices,
    ).mesh;
    final b = bakeClusterMesh(grid(33).positions, grid(33).indices).mesh;

    final bytes = ClusterMeshCodec.encode([a, b]);
    final back = ClusterMeshCodec.decode(bytes);

    expect(back, hasLength(2));
    for (final (original, restored) in [(a, back[0]), (b, back[1])]) {
      expect(restored.positions, original.positions);
      expect(restored.normals, original.normals);
      expect(restored.indices, original.indices);
      expect(restored.clusters.firstIndex, original.clusters.firstIndex);
      expect(restored.clusters.indexCount, original.clusters.indexCount);
      expect(restored.clusters.lodError, original.clusters.lodError);
      expect(restored.clusters.parentError, original.clusters.parentError);
      expect(restored.clusters.lodSphere, original.clusters.lodSphere);
      expect(restored.clusters.parentSphere, original.clusters.parentSphere);
      expect(restored.clusters.level, original.clusters.level);
      expect(restored.groups.clusters, original.groups.clusters);
      expect(restored.groups.outputs, original.groups.outputs);
      expect(restored.levelStart, original.levelStart);
      expect(restored.levelCount, original.levelCount);
      expect(restored.bounds.min, original.bounds.min);
      expect(restored.bounds.max, original.bounds.max);
    }
  });

  test('a restored asset selects the same cut', () {
    final mesh = bakeClusterMesh(
      icosphere(4).positions,
      icosphere(4).indices,
    ).mesh;
    final restored = ClusterMeshCodec.decode(
      ClusterMeshCodec.encode([mesh]),
    ).single;

    final before = ClusterCutSelector(
      mesh,
    ).select(eyeX: 4, eyeY: 1, eyeZ: 0, projectionScale: 1000);
    final after = ClusterCutSelector(
      restored,
    ).select(eyeX: 4, eyeY: 1, eyeZ: 0, projectionScale: 1000);
    expect(after.length, before.length);
    expect(
      after.clusters.sublist(0, after.length),
      before.clusters.sublist(0, before.length),
    );
  });

  test('a blob from somewhere else is refused, not misread', () {
    expect(
      () => ClusterMeshCodec.decode(Uint8List.fromList(const [1, 2, 3, 4])),
      throwsA(isA<Object>()),
    );
    // Right container, wrong magic.
    final bogus = ClusterMeshCodec.encode([]);
    final corrupt = Uint8List.fromList(bogus)..[0] = bogus[0] ^ 0xff;
    expect(() => ClusterMeshCodec.decode(corrupt), throwsA(isA<Object>()));
  });
}
