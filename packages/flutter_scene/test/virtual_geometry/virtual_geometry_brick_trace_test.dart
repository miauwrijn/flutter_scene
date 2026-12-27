import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/voxel_bricks.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:scene3d/src/virtual_geometry/runtime/voxel_brick_trace.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  /// Every set cell the ray passes through: (bit, where it enters, how
  /// long it stays), by testing every cube.
  List<(int, double, double)> passages(
    List<double> o,
    List<double> d,
    int lo,
    int hi,
  ) {
    final out = <(int, double, double)>[];
    for (var bit = 0; bit < 64; bit++) {
      final set = bit < 32 ? (lo >> bit) & 1 : (hi >> (bit - 32)) & 1;
      if (set == 0) continue;
      final c = [bit & 3, (bit >> 2) & 3, bit >> 4];
      var t0 = 0.0, t1 = double.infinity;
      var miss = false;
      for (var a = 0; a < 3; a++) {
        if (d[a].abs() < 1e-12) {
          if (o[a] < c[a] || o[a] > c[a] + 1) miss = true;
          continue;
        }
        var ta = (c[a] - o[a]) / d[a], tb = (c[a] + 1 - o[a]) / d[a];
        if (ta > tb) (ta, tb) = (tb, ta);
        t0 = math.max(t0, ta);
        t1 = math.min(t1, tb);
      }
      if (!miss && t1 >= t0) out.add((bit, t0, t1 - t0));
    }
    return out;
  }

  test('the DDA finds the nearest set cell a brute force finds', () {
    final r = math.Random(7);
    var hits = 0;
    for (var i = 0; i < 20000; i++) {
      final lo = r.nextInt(1 << 32) & r.nextInt(1 << 32);
      final hi = r.nextInt(1 << 32) & r.nextInt(1 << 32);
      // From outside the brick, aimed somewhere inside it.
      final o = [for (var a = 0; a < 3; a++) r.nextDouble() * 16 - 6];
      final aim = [for (var a = 0; a < 3; a++) r.nextDouble() * 4];
      final d = [for (var a = 0; a < 3; a++) aim[a] - o[a]];
      final l = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      for (var a = 0; a < 3; a++) {
        d[a] /= l;
      }
      final got = traceBrick(o[0], o[1], o[2], d[0], d[1], d[2], lo, hi);
      final all = passages(o, d, lo, hi);
      // A real passage (not a graze of an edge or a corner, which may count
      // either way).
      final real = [
        for (final p in all)
          if (p.$3 >= 1e-4) p,
      ];
      if (got == null) {
        expect(real, isEmpty, reason: 'ray $i');
        continue;
      }
      hits++;
      // What it names, the ray does pass through, entering there.
      final named = all.where((p) => p.$1 == got.$1);
      expect(named, isNotEmpty, reason: 'ray $i');
      expect(got.$2, closeTo(named.first.$2, 1e-4), reason: 'ray $i');
      // And nothing real comes before it.
      for (final p in real) {
        expect(p.$2, greaterThan(got.$2 - 1e-4), reason: 'ray $i');
      }
    }
    expect(hits, greaterThan(10000));
  });

  test('a passed-over cell lets the ray on to the next', () {
    // Two cells in a row along x; the first refused.
    final lo =
        (1 << VoxelBricks.bitOf(0, 1, 1)) | (1 << VoxelBricks.bitOf(2, 1, 1));
    final hit = traceBrick(
      -1,
      1.5,
      1.5,
      1,
      0,
      0,
      lo,
      0,
      accept: (bit) => bit != VoxelBricks.bitOf(0, 1, 1),
    );
    expect(hit!.$1, VoxelBricks.bitOf(2, 1, 1));
    expect(hit.$2, closeTo(3, 1e-9));
  });

  test('the scene lays a cloud\'s bricks after its triangles', () {
    final mesh = VirtualGeometryTestScenes.foliage(3000, voxels: true);
    final scene = VirtualGeometryTables();
    final mat = scene.addMaterial(
      const VirtualGeometryMaterial(doubleSided: true),
    );
    scene.addMesh(mesh, material: mat, finestIsLeaf: false);
    final bricks = mesh.bricks!;
    final tri = Float32List.sublistView(scene.triangles), cl = scene.clusters;
    var seen = 0;
    for (var c = 0; c < mesh.clusters.length; c++) {
      final o = (c * VirtualGeometryTables.clusterTexels + 4) * 4;
      if (bricks.clusterCount[c] == 0) {
        expect(cl[o + 3], lessThan(2.5));
        continue;
      }
      expect(cl[o + 3], VirtualGeometryTables.brickClusterMarker);
      expect(cl[o + 1], bricks.clusterCount[c]);
      final first = VirtualGeometryTables.unpackIndex(cl[o]);
      for (var k = 0; k < bricks.clusterCount[c]; k++) {
        final b = bricks.clusterFirst[c] + k,
            t = (first + VirtualGeometryTables.brickTriangles * k) * 2;
        expect(tri[t + 3], bricks.origin[b * 4 + 3]);
        final q = [for (var j = 0; j < 4; j++) tri[t + 4 + j].round()];
        expect((q[0] & 0xFFFF) | (q[1] & 0xFFFF) << 16, bricks.mask[b * 2]);
        expect(q[2] | (q[3] & 0xFFFF) << 16, bricks.mask[b * 2 + 1]);
        expect(q[3] >> 16, bricks.firstVoxel[b]);
        seen++;
      }
    }
    expect(seen, bricks.length);
  });
}
