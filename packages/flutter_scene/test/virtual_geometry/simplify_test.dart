import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/simplify.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('halves a closed mesh and leaves it closed', () {
    final sphere = icosphere(3); // 1280 triangles
    final result = simplifyLocked(
      sphere.positions,
      sphere.indices,
      Uint8List(sphere.positions.length ~/ 3),
      targetTriangles: sphere.indices.length ~/ 6,
    );

    expect(result.indices.length ~/ 3, lessThanOrEqualTo(640));
    expect(result.indices.length ~/ 3, greaterThan(600));

    final graph = TriangleGraph.of(
      result.indices,
      result.positions.length ~/ 3,
    );
    for (var e = 0; e < graph.edgeCount; e++) {
      expect(graph.isOpen(e), isFalse, reason: 'edge $e was left open');
      expect(graph.isNonManifold(e), isFalse);
    }
    // A unit sphere whose triangles halved should still be a unit sphere to
    // well within a percent.
    expect(result.error, lessThan(0.02));
    for (var v = 0; v < result.positions.length ~/ 3; v++) {
      final x = result.positions[v * 3];
      final y = result.positions[v * 3 + 1];
      final z = result.positions[v * 3 + 2];
      expect((x * x + y * y + z * z), closeTo(1, 0.05));
    }
  });

  test('a locked vertex never moves and never disappears', () {
    final sheet = grid(17);
    final vertexCount = sheet.positions.length ~/ 3;
    final locked = Uint8List(vertexCount);
    final lockedPositions = <int, List<double>>{};
    for (var v = 0; v < vertexCount; v++) {
      final x = sheet.positions[v * 3], y = sheet.positions[v * 3 + 1];
      final onRim = x <= 0 || y <= 0 || x >= 10 - 1e-6 || y >= 10 - 1e-6;
      if (!onRim) continue;
      locked[v] = 1;
      lockedPositions[v] = [x, y, sheet.positions[v * 3 + 2]];
    }

    final result = simplifyLocked(
      sheet.positions,
      sheet.indices,
      locked,
      targetTriangles: sheet.indices.length ~/ 6,
    );

    // Every pinned position is still in the output, bit for bit. Anything
    // less and the neighboring group stops meeting this one.
    final survivors = <String>{
      for (var v = 0; v < result.positions.length ~/ 3; v++)
        '${result.positions[v * 3]}:${result.positions[v * 3 + 1]}:'
            '${result.positions[v * 3 + 2]}',
    };
    for (final p in lockedPositions.values) {
      expect(
        survivors,
        contains('${p[0]}:${p[1]}:${p[2]}'),
        reason: 'a locked rim vertex was moved or removed',
      );
    }
  });

  test('a fully locked group comes back untouched', () {
    final sheet = grid(5);
    final locked = Uint8List(sheet.positions.length ~/ 3)
      ..fillRange(0, sheet.positions.length ~/ 3, 1);
    final result = simplifyLocked(
      sheet.positions,
      sheet.indices,
      locked,
      targetTriangles: 2,
    );
    expect(result.indices.length, sheet.indices.length);
    expect(result.error, 0);
  });

  test('is deterministic', () {
    final sphere = icosphere(3);
    final a = simplifyLocked(
      sphere.positions,
      sphere.indices,
      Uint8List(sphere.positions.length ~/ 3),
      targetTriangles: 400,
    );
    final b = simplifyLocked(
      sphere.positions,
      sphere.indices,
      Uint8List(sphere.positions.length ~/ 3),
      targetTriangles: 400,
    );
    expect(a.indices, b.indices);
    expect(a.positions, b.positions);
    expect(a.error, b.error);
  });
}
