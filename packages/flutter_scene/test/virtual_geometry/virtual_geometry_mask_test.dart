import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // virtualGeometry_raster_shared.glsl's MaskBit, on the packed table.
  bool gpuBit(Float32List table, int mask, double u, double v) {
    final offset = table[mask * 4].round(), side = table[mask * 4 + 1].round();
    if (side <= 0) return true;
    u *= table[mask * 4 + 2];
    v *= table[mask * 4 + 2];
    final x = ((u - u.floorToDouble()) * side).floor().clamp(0, side - 1);
    final y = ((v - v.floorToDouble()) * side).floor().clamp(0, side - 1);
    final bit = y * side + x;
    final texel = offset + (bit >> 6);
    final lane = (bit >> 4) & 3;
    final f = table[texel * 4 + lane].round();
    return ((f >> (bit & 15)) & 1) != 0;
  }

  // A [w]x[h] image, opaque where [solid] says.
  Uint8List image(int w, int h, bool Function(int x, int y) solid) {
    final out = Uint8List(w * h * 4);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        out[(y * w + x) * 4 + 3] = solid(x, y) ? 255 : 0;
      }
    }
    return out;
  }

  test('the packed bits read back as the image alpha, rows top first', () {
    final scene = VirtualGeometryTables();
    // Left half solid, and a solid band across the top quarter.
    final a = scene.addMask(
      image(64, 64, (x, y) => x < 32 || y < 16),
      64,
      64,
      side: 64,
    );
    final table = scene.maskTable;
    for (final (u, v, want) in [
      (0.1, 0.9, true), // left half
      (0.9, 0.1, true), // top band
      (0.9, 0.9, false), // bottom right: cut
      (0.6, 0.5, false),
      (1.1, 0.9, true), // repeats
      (-0.1, 0.9, false), // fract(-0.1) = 0.9: right half
    ]) {
      expect(scene.maskAt(a, u, v), want, reason: 'maskAt($u, $v)');
      expect(gpuBit(table, a, u, v), want, reason: 'gpu($u, $v)');
    }
  });

  test('two masks share the table, each at its own offset', () {
    final scene = VirtualGeometryTables();
    final a = scene.addMask(image(8, 8, (x, y) => true), 8, 8, side: 32);
    final b = scene.addMask(
      image(256, 256, (x, y) => (x ~/ 32 + y ~/ 32).isEven),
      256,
      256,
      side: 128,
    );
    final table = scene.maskTable;
    for (var k = 0; k < 400; k++) {
      final u = (k * 0.6180339) % 1, v = (k * 0.4142135) % 1;
      expect(gpuBit(table, a, u, v), isTrue);
      expect(gpuBit(table, b, u, v), scene.maskAt(b, u, v));
    }
  });

  test('a mask texel is set by its box-filtered alpha', () {
    final scene = VirtualGeometryTables();
    // 4x4 source into 2x2: each texel averages a 2x2 block.
    final rgba = Uint8List(4 * 4 * 4);
    void alpha(int x, int y, int a) => rgba[(y * 4 + x) * 4 + 3] = a;
    // Top-left block: 3 of 4 opaque (0.75 >= 0.5): set.
    alpha(0, 0, 255);
    alpha(1, 0, 255);
    alpha(0, 1, 255);
    // Top-right block: 1 of 4 (0.25): cut.
    alpha(2, 0, 255);
    final m = scene.addMask(rgba, 4, 4, side: 2);
    expect(scene.maskAt(m, 0.25, 0.25), isTrue);
    expect(scene.maskAt(m, 0.75, 0.25), isFalse);
    expect(scene.maskAt(m, 0.25, 0.75), isFalse);
  });

  test('a uv scale repeats the mask over a tile (uvs in units)', () {
    final scene = VirtualGeometryTables();
    // The left half is set, and it repeats every 2 units.
    final m = scene.addMask(
      image(16, 16, (x, y) => x < 8),
      16,
      16,
      side: 16,
      uvScale: 0.5,
    );
    final table = scene.maskTable;
    for (final (u, want) in [(0.5, true), (1.5, false), (2.5, true)]) {
      expect(scene.maskAt(m, u, 0.3), want);
      expect(gpuBit(table, m, u, 0.3), want);
    }
  });

  test('a material names its mask', () {
    final scene = VirtualGeometryTables();
    final m = scene.addMask(image(4, 4, (x, y) => true), 4, 4, side: 4);
    final id = scene.addMaterial(VirtualGeometryMaterial(mask: m));
    final t = scene.materialTable;
    final o = id * VirtualGeometryTables.materialTexels * 4;
    expect(t[o], m);
    // The default material names none.
    expect(t[0], -1);
  });
}
