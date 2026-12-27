import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final mesh = VirtualGeometryTestScenes.foliage(3000, voxels: true);
  final bricks = mesh.bricks!;

  test('every voxel cluster has bricks; no other cluster has any', () {
    var voxelClusters = 0;
    for (var c = 0; c < mesh.clusters.length; c++) {
      final first = mesh.clusters.firstIndex[c];
      final n = mesh.clusters.indexCount[c];
      // Every corner of a voxel is its one vertex.
      var voxels = true;
      for (var i = first; i < first + n; i += 3) {
        if (mesh.indices[i] != mesh.indices[i + 1]) voxels = false;
      }
      if (voxels) {
        voxelClusters++;
        expect(bricks.clusterCount[c], greaterThan(0), reason: 'cluster $c');
      } else {
        expect(bricks.clusterCount[c], 0, reason: 'cluster $c');
      }
    }
    expect(voxelClusters, greaterThan(0));
  });

  test('a brick names its cluster voxels in order, each in its cell', () {
    for (var c = 0; c < mesh.clusters.length; c++) {
      final count = bricks.clusterCount[c];
      if (count == 0) continue;
      final firstTri = mesh.clusters.firstIndex[c] ~/ 3;
      var expected = 0;
      for (
        var b = bricks.clusterFirst[c];
        b < bricks.clusterFirst[c] + count;
        b++
      ) {
        // Voxels follow on brick by brick.
        expect(bricks.firstVoxel[b], expected);
        final cell = bricks.origin[b * 4 + 3];
        for (var bit = 0; bit < 64; bit++) {
          if (!bricks.has(b, bit)) continue;
          final voxel = bricks.firstVoxel[b] + bricks.rankOf(b, bit);
          // Voxel i is triangles 2i and 2i + 1, with its vertex inside its
          // cell.
          final v = mesh.indices[(firstTri + voxel * 2) * 3];
          final x = bit & 3, y = (bit >> 2) & 3, z = bit >> 4;
          for (final (axis, at) in [(0, x), (1, y), (2, z)]) {
            final lo = bricks.origin[b * 4 + axis] + at * cell;
            final p = mesh.positions[v * 3 + axis];
            expect(p, greaterThanOrEqualTo(lo - 1e-4 * cell));
            expect(p, lessThanOrEqualTo(lo + cell + 1e-4 * cell));
          }
        }
        expected += bricks.voxelsOf(b);
      }
      // Every voxel of the cluster is in a brick.
      expect(expected * 6, mesh.clusters.indexCount[c]);
    }
  });

  test('a mesh of leaves has none', () {
    expect(VirtualGeometryTestScenes.foliage(500).bricks, isNull);
  });
}
