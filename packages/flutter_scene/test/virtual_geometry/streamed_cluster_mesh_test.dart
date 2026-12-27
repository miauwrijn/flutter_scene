import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

import 'virtual_geometry_test_scenes.dart';

const int _side = 96;

// A sheet of _side by _side, whose relief is too low to fold over.
ClusterMesh _sheet() {
  final positions = Float32List((_side + 1) * (_side + 1) * 3);
  final indices = <int>[];
  var o = 0;
  for (var y = 0; y <= _side; y++) {
    for (var x = 0; x <= _side; x++) {
      positions[o++] = x.toDouble();
      positions[o++] = y.toDouble();
      positions[o++] =
          0.6 * math.sin(x * 0.7) * math.cos(y * 0.5) + 0.2 * math.sin(x * y);
    }
  }
  for (var y = 0; y < _side; y++) {
    for (var x = 0; x < _side; x++) {
      final i = y * (_side + 1) + x;
      indices.addAll([i, i + 1, i + _side + 1]);
      indices.addAll([i + 1, i + _side + 2, i + _side + 1]);
    }
  }
  return bakeClusterMesh(positions, Uint32List.fromList(indices)).mesh;
}

void main() {
  final mesh = _sheet();
  final (mesh: streamed, :pages, pageOfPlacement: _) =
      StreamedClusterMesh.split(mesh, pageBytes: 8192);

  // The area that the clusters drawn cover from above.
  double coverage(Iterable<int> clusters) {
    final p = mesh.positions;
    var area = 0.0;
    for (final c in clusters) {
      final first = mesh.clusters.firstIndex[c];
      for (var i = first; i < first + mesh.clusters.indexCount[c]; i += 3) {
        final a = mesh.indices[i] * 3;
        final b = mesh.indices[i + 1] * 3, d = mesh.indices[i + 2] * 3;
        area +=
            ((p[b] - p[a]) * (p[d + 1] - p[a + 1]) -
                (p[b + 1] - p[a + 1]) * (p[d] - p[a])) /
            2;
      }
    }
    return area;
  }

  Set<int> drawn(VirtualGeometryTables tables, double height) {
    final view = VirtualGeometryTestScenes.view(
      [_side / 2, _side / 2 - 0.01, height],
      [_side / 2, _side / 2, 0],
      w: 640,
      h: 640,
    );
    // Without a raster, and with the clusters off screen, which cover too.
    return {
      for (final draw in VirtualGeometryReference(
        tables,
      ).run(view, raster: false).draws)
        draw.cluster,
    };
  }

  test('every cluster is in one page, whole groups together', () {
    expect(pages, hasLength(streamed.pages.length));
    expect(pages.length, greaterThan(8));
    for (var g = 0; g < mesh.groups.length; g++) {
      final first = mesh.groups.clusterStart[g];
      final members = [
        for (var i = 0; i < mesh.groups.clusterCount[g]; i++)
          mesh.groups.clusters[first + i],
      ];
      final page = streamed.pageOf[members.first];
      expect({for (final c in members) streamed.pageOf[c]}, {page});
      final out = mesh.groups.outputStart[g];
      for (var i = 0; i < mesh.groups.outputCount[g]; i++) {
        final output = mesh.groups.outputs[out + i];
        expect(streamed.finerPageOf[output], page);
        if (streamed.pageOf[output] != 0) {
          expect(
            streamed.pages[page].parents,
            contains(streamed.pageOf[output]),
          );
        }
      }
    }
    for (final (index, page) in streamed.pages.indexed) {
      expect(page.parents.every((parent) => parent < index), isTrue);
    }
    expect(streamed.pages.first.parents, isEmpty);
  });

  test('all pages together draw what the whole mesh does', () {
    final whole = VirtualGeometryTables();
    whole.addInstance(
      VirtualGeometryTestScenes.translate(0, 0, 0),
      mesh: whole.addMesh(mesh),
    );
    final tables = VirtualGeometryTables();
    tables
      ..addInstance(
        VirtualGeometryTestScenes.translate(0, 0, 0),
        mesh: tables.addStreamedMesh(streamed, firstPage: 0),
      )
      ..placePages({for (var p = 0; p < pages.length; p++) p: p * 1000});
    for (final height in [100.0, 400.0, 3000.0]) {
      expect(drawn(tables, height), drawn(whole, height));
    }
  });

  test('any pages with their parents cover the surface once', () {
    final random = math.Random(7);
    final tables = VirtualGeometryTables();
    tables
      ..addInstance(
        VirtualGeometryTestScenes.translate(0, 0, 0),
        mesh: tables.addStreamedMesh(streamed, firstPage: 40),
      )
      ..reserveGeometry(vertices: 10, triangles: 10);
    final held = <int>{};
    expect(drawn(tables, 150), isEmpty);
    for (var round = 0; round < 60; round++) {
      final moves = <int, int?>{40: 0};
      final share = random.nextDouble();
      final next = <int>{};
      for (var p = 1; p < pages.length; p++) {
        if (random.nextDouble() < share &&
            streamed.pages[p].parents.every(next.contains)) {
          next.add(p);
        }
      }
      for (final p in held.difference(next)) {
        moves[40 + p] = null;
      }
      for (final p in next.difference(held)) {
        moves[40 + p] = p * 1000;
      }
      held
        ..clear()
        ..addAll(next);
      tables.placePages(moves);
      if (round % 10 == 9) tables.compact();
      for (final height in [100.0, 250.0, 900.0]) {
        final clusters = drawn(tables, height);
        expect(
          clusters.every((c) {
            final page = streamed.pageOf[c];
            return page == 0 || held.contains(page);
          }),
          isTrue,
        );
        expect(
          coverage(clusters),
          closeTo(_side * _side, 0.01),
          reason: 'round $round from $height with ${held.length} pages',
        );
      }
    }
  });
}
