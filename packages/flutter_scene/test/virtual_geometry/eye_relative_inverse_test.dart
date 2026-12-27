import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:flutter_test/flutter_test.dart';

/// The pixels' rays far from the origin: what the resolve and the virtual
/// shadow map place every pixel's surface by.
void main() {
  for (final reversed in [false, true]) {
    test('neighboring pixels keep their own rays, kilometres out '
        '(${reversed ? 'reversed' : 'standard'} depth)', () {
      const near = 0.01, far = 80000.0, w = 1800;
      const ex = 4100.0, ey = -3700.0, ez = 2900.0;
      // Looking down -x -y -z a little, up z.
      final f = _unit([-0.6, 0.55, -0.5]);
      final r = _unit([f[1], -f[0], 0]);
      final u = [
        r[1] * f[2] - r[2] * f[1],
        r[2] * f[0] - r[0] * f[2],
        r[0] * f[1] - r[1] * f[0],
      ];
      final a = reversed ? -near / (far - near) : far / (far - near);
      final b = reversed ? near * far / (far - near) : -near * a;
      final eye = [ex, ey, ez];
      double at(List<double> v) =>
          -(v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2]);
      // Rounded to 32 bits, as the camera hands it over.
      final vp = Float64List.fromList(
        Float32List.fromList([
          for (var c = 0; c < 3; c++) ...[r[c], u[c], a * f[c], f[c]],
          at(r), at(u), a * at(f) + b, at(f), //
        ]),
      );
      // Read by the shader in 32 bits.
      final inv = Float32List.fromList(
        VirtualGeometryView.eyeRelativeInverse(vp, ex, ey, ez),
      );
      List<double> ray(int px) {
        final x = (px + 0.5) / w * 2 - 1, y = 0.31;
        final q = Float32List.fromList([
          for (var k = 0; k < 4; k++)
            inv[k] * x + inv[4 + k] * y + inv[8 + k] * 0.5 + inv[12 + k],
        ]);
        return _unit([q[0] / q[3], q[1] / q[3], q[2] / q[3]]);
      }

      for (var px = 0; px < w; px += 7) {
        final x = (px + 0.5) / w * 2 - 1;
        final want = _unit([
          for (var k = 0; k < 3; k++) f[k] + r[k] * x + u[k] * 0.31,
        ]);
        final got = ray(px);
        final d = math.sqrt(
          math.pow(got[0] - want[0], 2) +
              math.pow(got[1] - want[1], 2) +
              math.pow(got[2] - want[2], 2),
        );
        // A hundredth of a pixel's 2/w.
        expect(d, lessThan(2 / w / 100));
      }
    });
  }
}

List<double> _unit(List<double> v) {
  final l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
}
