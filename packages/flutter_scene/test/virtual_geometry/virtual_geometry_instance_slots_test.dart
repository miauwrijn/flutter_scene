import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

const _floats = VirtualGeometryTables.instanceTexels * 4;

Float32List _block(int n, double tag) {
  final out = Float32List(n * _floats);
  final m = Float32List(16)
    ..[0] = 1
    ..[5] = 1
    ..[10] = 1
    ..[15] = 1;
  for (var i = 0; i < n; i++) {
    m[12] = tag + i / 1000;
    VirtualGeometryTables.packInstance(out, i, m, 0);
  }
  return out;
}

void main() {
  // What the GPU's copy relies on: writing only the runs reported gives the
  // whole table, and rows a frame in flight may read are not reused.
  test('the reported writes keep a copy equal through churn', () {
    final scene = VirtualGeometryTables();
    final rng = math.Random(7);
    final live = <int, ({int first, Float32List rows})>{};
    var copy = Float32List(0);
    final freedAt = <int, int>{}; // row -> frame
    var tag = 0;
    var longest = 0;
    for (var step = 0; step < 400; step++) {
      for (var k = 0; k < 3; k++) {
        if (live.length > 12 || (live.isNotEmpty && rng.nextDouble() < 0.4)) {
          final key = live.keys.elementAt(rng.nextInt(live.length));
          final b = live.remove(key)!;
          final n = b.rows.length ~/ _floats;
          scene.freeInstanceBlock(b.first, n);
          for (var i = 0; i < n; i++) {
            freedAt[b.first + i] = scene.instanceFrame;
          }
        } else {
          final rows = _block(1 + rng.nextInt(20), (++tag).toDouble());
          final first = scene.placeInstanceBlock(rows);
          for (var i = 0; i < rows.length ~/ _floats; i++) {
            final f = freedAt.remove(first + i);
            if (f != null) {
              expect(
                scene.instanceFrame - f,
                greaterThanOrEqualTo(VirtualGeometryTables.instanceCooling),
              );
            }
          }
          live[tag] = (first: first, rows: rows);
        }
      }
      final table = scene.instances;
      if (copy.length < table.length) {
        copy = Float32List(table.length)..setAll(0, copy);
      }
      for (final w in scene.takeInstanceWrites()) {
        final at = w.first * _floats, end = at + w.count * _floats;
        copy.setRange(at, end, table, at);
      }
      expect(copy, table);
      for (final b in live.values) {
        final at = b.first * _floats;
        expect(table.sublist(at, at + b.rows.length), b.rows);
      }
      final rows = live.values.fold(0, (n, b) => n + b.rows.length ~/ _floats);
      expect(scene.drawableCount, rows);
      expect(scene.instanceCount - scene.deadInstances, rows);
      longest = math.max(longest, scene.instanceCount);
      scene.instanceFrame++;
    }
    // Holes are filled, not only added to.
    expect(longest, lessThan(1200));
  });

  test('rows are written over in place', () {
    final scene = VirtualGeometryTables()
      ..placeInstanceBlock(_block(3, 1))
      ..takeInstanceWrites();
    final rows = _block(2, 9);
    scene.rewriteInstanceBlock(1, rows);
    expect(scene.instances.sublist(_floats), rows);
    expect(scene.drawableCount, 3);
    expect(scene.takeInstanceWrites(), [(first: 1, count: 2)]);
  });

  test('clearing starts another table', () {
    final scene = VirtualGeometryTables()..placeInstanceBlock(_block(3, 1));
    final epoch = scene.instanceEpoch;
    scene
      ..freeInstanceBlock(0, 3)
      ..clearInstances();
    expect(scene.instanceEpoch, isNot(epoch));
    expect(scene.deadInstances, 0);
    expect(scene.drawableCount, 0);
    expect(scene.takeInstanceWrites(), isEmpty);
  });

  test('the scene triangles are its instances at full detail', () {
    final source = grid(20);
    final mesh = bakeClusterMesh(source.positions, source.indices).mesh;
    final c = mesh.clusters;
    var full = 0;
    for (var k = 0; k < c.length; k++) {
      if (c.level[k] == 0) full += c.indexCount[k] ~/ 3;
    }
    expect(full, inExclusiveRange(0, mesh.indices.length ~/ 3 + 1));
    final scene = VirtualGeometryTables()..addMesh(mesh);
    final first = scene.placeInstanceBlock(_block(5, 1));
    expect(scene.instancedTriangles, 5 * full);
    scene.freeInstanceBlock(first, 2);
    expect(scene.instancedTriangles, 3 * full);
    scene.clearInstances();
    expect(scene.instancedTriangles, 0);
  });
}
