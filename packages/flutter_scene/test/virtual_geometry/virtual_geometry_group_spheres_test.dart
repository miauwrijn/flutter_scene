import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// virtualGeometry_common.glsl's GroupSphere.
List<double> unpack(double code, List<double> b) {
  final q = code.toInt();
  return [
    for (var k = 0; k < 3; k++)
      b[k] + (((q >> (6 * k)) & 63) / 31.5 - 1) * b[3],
    (q >> 18) / 62 * b[3],
  ];
}

void main() {
  test('a packed group sphere holds its points, and fits a float exactly', () {
    final random = math.Random(4);
    var held = 0;
    for (var round = 0; round < 500; round++) {
      final b = [
        for (var k = 0; k < 3; k++) random.nextDouble() * 200 - 100,
        0.1 + random.nextDouble() * 5,
      ];
      // A small cloud somewhere within the cluster.
      final at = [
        for (var k = 0; k < 3; k++) b[k] + (random.nextDouble() - .5) * b[3],
      ];
      final points = Float64List.fromList([
        for (var i = 0; i < 48; i++)
          for (var k = 0; k < 3; k++)
            at[k] + (random.nextDouble() - .5) * .5 * b[3],
      ]);
      final code = VirtualGeometryTables.packSphere(points, points.length, (
        b[0],
        b[1],
        b[2],
        b[3],
      ));
      if (code < 0) continue;
      held++;
      expect(code, lessThan(1 << 24));
      final s = unpack(code, b);
      for (var i = 0; i < points.length; i += 3) {
        final d = math.sqrt(
          math.pow(points[i] - s[0], 2) +
              math.pow(points[i + 1] - s[1], 2) +
              math.pow(points[i + 2] - s[2], 2),
        );
        expect(d, lessThanOrEqualTo(s[3]));
      }
    }
    expect(held, greaterThan(450));
  });

  test('points a cluster sphere cannot name have no group sphere', () {
    expect(
      VirtualGeometryTables.packSphere(Float64List.fromList([9, 0, 0]), 3, (
        0,
        0,
        0,
        1,
      )),
      -1,
    );
    expect(
      VirtualGeometryTables.packSphere(Float64List(3), 3, (0, 0, 0, 0)),
      -1,
    );
  });
}
