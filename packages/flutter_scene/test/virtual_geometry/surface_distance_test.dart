import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/surface_distance.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  ({Float32List p, Uint32List i}) quad(double z, {double size = 1}) => (
    p: Float32List.fromList([0, 0, z, size, 0, z, size, size, z, 0, size, z]),
    i: Uint32List.fromList([0, 1, 2, 0, 2, 3]),
  );

  test('two parallel planes are their gap apart', () {
    final a = quad(0), b = quad(0.01);
    expect(surfaceDistance(a.p, a.i, b.p, b.i), closeTo(0.01, 1e-6));
  });

  test('a surface is no distance from itself', () {
    final g = grid(33, amplitude: 0.5);
    expect(
      surfaceDistance(g.positions, g.indices, g.positions, g.indices),
      closeTo(0, 1e-6),
    );
  });

  test('a spike on the coarse side is found', () {
    final fine = quad(0, size: 4);
    // The coarse version has one corner lifted 30 cm.
    final coarse = (
      p: Float32List.fromList([0, 0, 0, 4, 0, 0, 4, 4, 0.3, 0, 4, 0]),
      i: Uint32List.fromList([0, 1, 2, 0, 2, 3]),
    );
    expect(
      surfaceDistance(fine.p, fine.i, coarse.p, coarse.i),
      closeTo(0.3, 1e-6),
    );
  });

  test('a hole in the coarse side is found', () {
    final fine = grid(17, amplitude: 0, size: 4);
    // Coarse: only the lower-left half triangle of the square.
    final coarse = (
      p: Float32List.fromList([0, 0, 0, 4, 0, 0, 0, 4, 0]),
      i: Uint32List.fromList([0, 1, 2]),
    );
    final d = surfaceDistance(fine.positions, fine.indices, coarse.p, coarse.i);
    // The far corner (4, 4) is 2sqrt 2 from the diagonal.
    expect(d, greaterThan(2.5));
  });
}
