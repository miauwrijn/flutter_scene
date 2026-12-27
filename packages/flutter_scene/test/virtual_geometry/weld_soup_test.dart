import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';
import 'package:scene3d/src/virtual_geometry/bake/weld_soup.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('welds an exporter\'s soup back into a shared-vertex mesh', () {
    final source = icosphere(2);
    final soup = unweld(source);
    expect(soup.positions.length ~/ 3, source.indices.length);

    final welded = weldSoup(soup.positions, soup.indices);
    expect(welded.positions.length ~/ 3, source.positions.length ~/ 3);
    expect(welded.indices.length, source.indices.length);
    expect(welded.droppedTriangles, 0);
  });

  test('welds on position alone, so a hard edge is still one edge', () {
    // Two triangles meeting at 90 degrees, each with its own copy of the shared edge.
    final positions = Float32List.fromList([
      0, 0, 0, 1, 0, 0, 0, 1, 0, // floor
      0, 0, 0, 1, 0, 0, 0, 0, 1, // wall, sharing the x axis
    ]);
    final indices = Uint32List.fromList([0, 1, 2, 3, 4, 5]);
    final welded = weldSoup(positions, indices);

    expect(welded.positions.length ~/ 3, 4);
    final graph = TriangleGraph.of(welded.indices, 4);
    final shared = [
      for (var e = 0; e < graph.edgeCount; e++)
        if (!graph.isOpen(e)) e,
    ];
    expect(shared, hasLength(1), reason: 'the crease must read as one edge');
  });

  test('drops degenerates and says which triangles survived', () {
    final positions = Float32List.fromList([
      0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, //
    ]);
    final indices = Uint32List.fromList([
      0, 1, 2, // good
      0, 1, 1, // repeated corner
      0, 1, 3, // collinear
      2, 1, 0, // good
    ]);
    final welded = weldSoup(positions, indices);

    expect(welded.droppedTriangles, 2);
    expect(welded.indices.length ~/ 3, 2);
    expect(welded.keptTriangles, Uint32List.fromList([0, 3]));
  });
}
