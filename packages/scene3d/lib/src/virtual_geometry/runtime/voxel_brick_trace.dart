import 'dart:math' as math;

/// The first set cell a ray enters in a brick, as `TraceBrick` in the shaders
/// finds it.
///
/// The ray is in cells, with the brick's min corner at 0. [lo] and [hi] are the
/// brick's mask. [accept] may pass over a set cell. Returns the cell's bit and
/// the ray's parameter where it enters, or null.
(int bit, double t)? traceBrick(
  double ox,
  double oy,
  double oz,
  double dx,
  double dy,
  double dz,
  int lo,
  int hi, {
  bool Function(int bit)? accept,
}) {
  // The slabs: where the ray is inside [0, 4]^3.
  var t0 = 0.0, t1 = double.infinity;
  final o = [ox, oy, oz], d = [dx, dy, dz];
  for (var a = 0; a < 3; a++) {
    if (d[a].abs() < 1e-12) {
      if (o[a] < 0 || o[a] > 4) return null;
      continue;
    }
    final inv = 1 / d[a];
    var ta = (0 - o[a]) * inv, tb = (4 - o[a]) * inv;
    if (ta > tb) (ta, tb) = (tb, ta);
    t0 = math.max(t0, ta);
    t1 = math.min(t1, tb);
  }
  if (t1 < t0) return null;
  // The first cell, from a point a hair inside.
  final cell = List<int>.filled(3, 0);
  final step = List<int>.filled(3, 0);
  final tMax = List<double>.filled(3, double.infinity);
  final tDelta = List<double>.filled(3, double.infinity);
  final tIn = t0 + 1e-5;
  for (var a = 0; a < 3; a++) {
    cell[a] = (o[a] + d[a] * tIn).floor().clamp(0, 3);
    if (d[a].abs() < 1e-12) continue;
    step[a] = d[a] > 0 ? 1 : -1;
    tDelta[a] = (1 / d[a]).abs();
    tMax[a] = ((cell[a] + (d[a] > 0 ? 1 : 0)) - o[a]) / d[a];
  }
  var t = t0;
  for (var i = 0; i < 12; i++) {
    final bit = cell[0] + 4 * cell[1] + 16 * cell[2];
    final set = bit < 32 ? (lo >> bit) & 1 : (hi >> (bit - 32)) & 1;
    if (set == 1 && (accept == null || accept(bit))) return (bit, t);
    // The nearest wall next.
    var a = 0;
    if (tMax[1] < tMax[a]) a = 1;
    if (tMax[2] < tMax[a]) a = 2;
    if (tMax[a] > t1) return null;
    t = tMax[a];
    cell[a] += step[a];
    if (cell[a] < 0 || cell[a] > 3) return null;
    tMax[a] += tDelta[a];
  }
  return null;
}
