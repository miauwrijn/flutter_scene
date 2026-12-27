import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'package:scene3d/src/virtual_geometry/bake/weld_soup.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final sphere = icosphere(4); // 5120 triangles, closed, no boundary at all
  final mesh = bakeClusterMesh(sphere.positions, sphere.indices).mesh;

  /// Every camera worth trying: inside the mesh, on its skin, a step away,
  /// and far enough that the whole thing is a few pixels.
  const cameras = <List<double>>[
    [0, 0, 0],
    [1.0, 0, 0],
    [1.4, 0.2, 0.1],
    [3, 0, 0],
    [12, 7, -5],
    [400, 0, 0],
  ];

  test('the cut is watertight from every distance', () {
    for (final eye in cameras) {
      for (final tau in const [0.25, 1.0, 4.0, 16.0]) {
        final selector = ClusterCutSelector(mesh);
        final cut = selector.select(
          eyeX: eye[0],
          eyeY: eye[1],
          eyeZ: eye[2],
          projectionScale: 1000,
          pixelError: tau,
        );
        final where = 'eye $eye, the pixel error $tau';
        expect(cut.length, greaterThan(0), reason: where);

        final drawn = _drawn(mesh, cut);
        final graph = TriangleGraph.of(drawn.indices, drawn.vertexCount);
        var open = 0;
        var nonManifold = 0;
        for (var e = 0; e < graph.edgeCount; e++) {
          if (graph.isOpen(e)) open++;
          if (graph.isNonManifold(e)) nonManifold++;
        }
        expect(open, 0, reason: 'cracks in the cut at $where');
        expect(nonManifold, 0, reason: 'overlapping cover at $where');
      }
    }
  });

  test('a low camera over a sheet mixes four levels in one cut', () {
    // The picture the whole scheme is for: fine under the eye, coarse at the
    // far corner, in a single draw. A sphere is too compact to show it - every
    // cluster of it is roughly the same distance away.
    final sheet = grid(129); // 32k triangles over ten units
    final sheetMesh = bakeClusterMesh(sheet.positions, sheet.indices).mesh;
    final cut = ClusterCutSelector(
      sheetMesh,
    ).select(eyeX: 0, eyeY: 0, eyeZ: 1, projectionScale: 1000, pixelError: 1);
    final levels = <int>{
      for (var i = 0; i < cut.length; i++)
        sheetMesh.clusters.level[cut.clusters[i]],
    };
    expect(levels.length, greaterThanOrEqualTo(3), reason: 'drew $levels');
    expect(cut.triangleCount, lessThan(sheetMesh.sourceTriangleCount ~/ 2));

    // And it is still watertight. An open mesh cannot be checked by counting
    // open edges - the rim itself simplifies, so a coarse cut has fewer and
    // longer ones than the source. What must hold is that every open edge in
    // the cut lies *on* the rim: an edge left open anywhere in the interior is
    // a tear between two clusters, which is the failure this is here to catch.
    final drawn = _drawn(sheetMesh, cut);
    final graph = TriangleGraph.of(drawn.indices, drawn.vertexCount);
    var interiorTears = 0;
    for (var e = 0; e < graph.edgeCount; e++) {
      if (!graph.isOpen(e)) continue;
      if (!_onRim(drawn.positions, graph.edgeA[e]) ||
          !_onRim(drawn.positions, graph.edgeB[e])) {
        interiorTears++;
      }
    }
    expect(interiorTears, 0, reason: 'the sheet\'s cut tore inside its rim');
  });

  test('distance picks coarser cuts, monotonically', () {
    var previous = 1 << 30;
    for (final distance in const [1.5, 3.0, 8.0, 30.0, 200.0]) {
      final selector = ClusterCutSelector(mesh);
      final cut = selector.select(
        eyeX: distance,
        eyeY: 0,
        eyeZ: 0,
        projectionScale: 1000,
        pixelError: 1,
      );
      expect(
        cut.triangleCount,
        lessThanOrEqualTo(previous),
        reason: 'stepping back to $distance drew more triangles',
      );
      previous = cut.triangleCount;
    }
    expect(previous, lessThan(mesh.sourceTriangleCount));
  });

  test('slack is honest: within it, the cut is identical', () {
    final selector = ClusterCutSelector(mesh);
    final first = selector.select(
      eyeX: 6,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1200,
      pixelError: 1,
    );
    final slack = first.slack;
    expect(slack, greaterThan(0));
    final before = Uint32List.fromList(first.clusters.sublist(0, first.length));

    expect(selector.needsUpdate(6 + slack * 0.5, 0, 0), isFalse);
    // Move by just under the slack in the worst direction and re-select: the
    // same clusters have to come back, or the promise is empty.
    final again = ClusterCutSelector(mesh).select(
      eyeX: 6 + slack * 0.99,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1200,
      pixelError: 1,
    );
    expect(again.clusters.sublist(0, again.length), before);
  });

  test('a cut no move can change is never stale', () {
    // A box is one cluster with no coarser level, so its cut is the same from
    // everywhere.
    final box = icosphere(0);
    final single = bakeClusterMesh(box.positions, box.indices).mesh;
    final selector = ClusterCutSelector(single);
    selector.select(
      eyeX: 3,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1000,
      pixelError: 1,
    );
    expect(selector.needsUpdate(3, 0, 0), isFalse);
    expect(selector.needsUpdate(300, 40, 0), isFalse);
  });

  test('a test held at the near clamp gives no false slack', () {
    // Standing inside a cluster's sphere, its projected error is taken at
    // the clamp distance, and moving about inside does not change it.
    final selector = ClusterCutSelector(mesh);
    final cut = selector.select(
      eyeX: 0,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1000,
      pixelError: 1,
    );
    expect(cut.slack, greaterThan(0));
  });

  test('the writer copies exactly the cut, and picking finds its way back', () {
    final selector = ClusterCutSelector(mesh);
    final cut = selector.select(
      eyeX: 5,
      eyeY: 1,
      eyeZ: 2,
      projectionScale: 900,
      pixelError: 1,
    );
    final out = Uint32List(cut.indexCount);
    expect(writeCutIndices(mesh, cut, out), cut.indexCount);

    // The first index of the second cluster's run is that cluster's first.
    final second = cut.clusters[1];
    expect(
      out[cut.outputStart[1]],
      mesh.indices[mesh.clusters.firstIndex[second]],
    );
    expect(cut.clusterAt(cut.outputStart[1]), second);
    expect(cut.clusterAt(cut.outputStart[1] + 2), second);
    expect(cut.clusterAt(0), cut.clusters[0]);
  });

  test('the frustum removes what is behind the camera', () {
    final selector = ClusterCutSelector(mesh);
    // A single plane through the origin facing +X, repeated: everything with
    // x < -r is outside.
    final frustum = Float64List.fromList([
      for (var p = 0; p < 6; p++) ...[1.0, 0.0, 0.0, 0.0],
    ]);
    final all = selector.select(
      eyeX: 3,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1000,
      pixelError: 0.05,
    );
    final culled = ClusterCutSelector(mesh).select(
      eyeX: 3,
      eyeY: 0,
      eyeZ: 0,
      projectionScale: 1000,
      pixelError: 0.05,
      frustum: frustum,
    );
    expect(culled.culled, greaterThan(0));
    expect(culled.length, lessThan(all.length));
  });
}

/// On the ten-metre sheet's outer edge, where an open edge is the rim rather
/// than a tear.
bool _onRim(Float32List positions, int v) {
  final x = positions[v * 3], y = positions[v * 3 + 1];
  const tolerance = 1e-3;
  return x <= tolerance ||
      y <= tolerance ||
      x >= 10 - tolerance ||
      y >= 10 - tolerance;
}

/// The cut as a plain triangle soup in its own vertex numbering - welded, so
/// two clusters that meet along a shared boundary come back as one surface and
/// a crack shows up as an open edge.
({Uint32List indices, int vertexCount, Float32List positions}) _drawn(
  ClusterMesh mesh,
  ClusterCut cut,
) {
  final out = Uint32List(cut.indexCount);
  writeCutIndices(mesh, cut, out);
  final positions = Float32List(out.length * 3);
  final indices = Uint32List(out.length);
  for (var i = 0; i < out.length; i++) {
    final v = out[i];
    positions[i * 3] = mesh.positions[v * 3];
    positions[i * 3 + 1] = mesh.positions[v * 3 + 1];
    positions[i * 3 + 2] = mesh.positions[v * 3 + 2];
    indices[i] = i;
  }
  final welded = weldSoup(positions, indices, epsilon: 1e-5);
  expect(welded.droppedTriangles, 0, reason: 'the cut drew a degenerate');
  return (
    indices: welded.indices,
    vertexCount: welded.positions.length ~/ 3,
    positions: welded.positions,
  );
}
