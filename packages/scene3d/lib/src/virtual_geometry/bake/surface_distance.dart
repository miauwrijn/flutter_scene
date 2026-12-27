import 'dart:math' as math;
import 'dart:typed_data';

/// How far apart two meshes of the same surface are: the larger of the two
/// one-sided distances, taken from sample points on one to the nearest point of
/// the other.
///
/// The quadric's error is an average, so it understates the worst point of a
/// level. The samples are the vertices of [positionsA], the fine side, and the
/// vertices and triangle centers of [positionsB], the coarse one. A point
/// between them can be further off.
double surfaceDistance(
  Float32List positionsA,
  Uint32List indicesA,
  Float32List positionsB,
  Uint32List indicesB,
) {
  if (indicesA.isEmpty || indicesB.isEmpty) {
    return indicesA.isEmpty && indicesB.isEmpty ? 0 : double.infinity;
  }
  // A coarse triangle is large, so its middle can stand off the surface where
  // none of its corners do.
  return math.max(
    _oneSided(
      positionsA,
      indicesA,
      _TriangleGrid(positionsB, indicesB),
      centers: false,
    ),
    _oneSided(
      positionsB,
      indicesB,
      _TriangleGrid(positionsA, indicesA),
      centers: true,
    ),
  );
}

/// How far the farthest of [points], three floats each, is from the nearest
/// point of the mesh [positions]/[indices].
double distanceToSurface(
  Float32List points,
  Float32List positions,
  Uint32List indices,
) {
  if (indices.isEmpty) return double.infinity;
  final grid = _TriangleGrid(positions, indices);
  var worst = 0.0;
  for (var i = 0; i + 2 < points.length; i += 3) {
    final d = grid.distance(points[i], points[i + 1], points[i + 2]);
    if (d > worst) worst = d;
  }
  return worst;
}

// Enough for every vertex of a group of the default size.
const _fineSamples = 1024;
const _centerSamples = 384;

double _oneSided(
  Float32List p,
  Uint32List ix,
  _TriangleGrid to, {
  required bool centers,
}) {
  var worst = 0.0;
  // Vertices: only those a triangle uses.
  final used = Uint8List(p.length ~/ 3);
  final vertices = <int>[];
  for (final v in ix) {
    if (used[v] != 0) continue;
    used[v] = 1;
    vertices.add(v);
  }
  // The fine side at most [_fineSamples] vertices, evenly strided: it is
  // dense, and its neighbors say the same thing.
  final stride = centers
      ? 1
      : math.max(1, (vertices.length / _fineSamples).ceil());
  for (var k = 0; k < vertices.length; k += stride) {
    final v = vertices[k];
    final d = to.distance(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
    if (d > worst) worst = d;
  }
  if (!centers) return worst;
  // Centers: a flap of the coarse surface standing off the fine one shows
  // there before it shows at a vertex.
  // At most [_centerSamples] of them, evenly strided: every vertex is
  // checked above, and a flap large enough to matter spans many centers.
  final triangles = ix.length ~/ 3;
  final every = math.max(1, (triangles / _centerSamples).ceil()) * 3;
  for (var t = 0; t + 2 < ix.length; t += every) {
    final a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
    final d = to.distance(
      (p[a] + p[b] + p[c]) / 3,
      (p[a + 1] + p[b + 1] + p[c + 1]) / 3,
      (p[a + 2] + p[b + 2] + p[c + 2]) / 3,
    );
    if (d > worst) worst = d;
    // And its edges' midpoints: a coarse edge spans what the fine surface
    // folded between its ends, which neither the corners nor the center
    // see.
    for (final (u, w) in [(a, b), (b, c), (c, a)]) {
      final e = to.distance(
        (p[u] + p[w]) / 2,
        (p[u + 1] + p[w + 1]) / 2,
        (p[u + 2] + p[w + 2]) / 2,
      );
      if (e > worst) worst = e;
    }
  }
  return worst;
}

/// Triangles bucketed by their bounds on a uniform grid, for nearest-point
/// queries that look at a neighborhood rather than at every triangle.
class _TriangleGrid {
  _TriangleGrid(this.p, this.ix) {
    var minX = double.infinity, minY = double.infinity, minZ = double.infinity;
    var maxX = -double.infinity, maxY = -double.infinity;
    var maxZ = -double.infinity;
    var edges = 0.0;
    final count = ix.length ~/ 3;
    for (var t = 0; t < count; t++) {
      for (var k = 0; k < 3; k++) {
        final v = ix[t * 3 + k] * 3;
        minX = math.min(minX, p[v]);
        minY = math.min(minY, p[v + 1]);
        minZ = math.min(minZ, p[v + 2]);
        maxX = math.max(maxX, p[v]);
        maxY = math.max(maxY, p[v + 1]);
        maxZ = math.max(maxZ, p[v + 2]);
      }
      final a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3;
      final dx = p[a] - p[b],
          dy = p[a + 1] - p[b + 1],
          dz = p[a + 2] - p[b + 2];
      edges += math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    _x0 = minX;
    _y0 = minY;
    _z0 = minZ;
    final extent = math.max(maxX - minX, math.max(maxY - minY, maxZ - minZ));
    // About two edges a cell, and never more than 64 cells an axis.
    _cell = math.max(
      math.max(2 * edges / math.max(count, 1), extent / 64),
      1e-9,
    );
    _nx = ((maxX - minX) / _cell).floor() + 1;
    _ny = ((maxY - minY) / _cell).floor() + 1;
    _nz = ((maxZ - minZ) / _cell).floor() + 1;
    for (var t = 0; t < count; t++) {
      var lx = _nx, ly = _ny, lz = _nz, hx = 0, hy = 0, hz = 0;
      for (var k = 0; k < 3; k++) {
        final v = ix[t * 3 + k] * 3;
        final cx = _ix(p[v], _x0, _nx);
        final cy = _ix(p[v + 1], _y0, _ny);
        final cz = _ix(p[v + 2], _z0, _nz);
        lx = math.min(lx, cx);
        ly = math.min(ly, cy);
        lz = math.min(lz, cz);
        hx = math.max(hx, cx);
        hy = math.max(hy, cy);
        hz = math.max(hz, cz);
      }
      for (var z = lz; z <= hz; z++) {
        for (var y = ly; y <= hy; y++) {
          for (var x = lx; x <= hx; x++) {
            (_cells[(z * _ny + y) * _nx + x] ??= []).add(t);
          }
        }
      }
    }
  }

  final Float32List p;
  final Uint32List ix;
  late final double _x0, _y0, _z0, _cell;
  late final int _nx, _ny, _nz;
  final Map<int, List<int>> _cells = {};

  int _ix(double q, double origin, int n) =>
      ((q - origin) / _cell).floor().clamp(0, n - 1);

  /// The distance from (x, y, z) to the nearest triangle.
  double distance(double x, double y, double z) {
    final cx = _ix(x, _x0, _nx), cy = _ix(y, _y0, _ny), cz = _ix(z, _z0, _nz);
    // How far outside the grid the point is: rings start counting from the
    // grid's edge, not from the point.
    final ox = math.max(0.0, math.max(_x0 - x, x - (_x0 + _nx * _cell)));
    final oy = math.max(0.0, math.max(_y0 - y, y - (_y0 + _ny * _cell)));
    final oz = math.max(0.0, math.max(_z0 - z, z - (_z0 + _nz * _cell)));
    final outside = math.sqrt(ox * ox + oy * oy + oz * oz);
    // How far the point is from the nearest face of its own cell: after
    // ring r, nothing unsearched is nearer than r cells plus that.
    double face(double q, double origin, int c) {
      final lo = origin + c * _cell;
      return math.max(0.0, math.min(q - lo, lo + _cell - q));
    }

    final inCell = outside > 0
        ? 0.0
        : math.min(
            face(x, _x0, cx),
            math.min(face(y, _y0, cy), face(z, _z0, cz)),
          );
    var best = double.infinity;
    final maxRing = math.max(_nx, math.max(_ny, _nz));
    for (var r = 0; r <= maxRing; r++) {
      for (var dz = -r; dz <= r; dz++) {
        final z0 = cz + dz;
        if (z0 < 0 || z0 >= _nz) continue;
        for (var dy = -r; dy <= r; dy++) {
          final y0 = cy + dy;
          if (y0 < 0 || y0 >= _ny) continue;
          for (var dx = -r; dx <= r; dx++) {
            // Only the shell of the ring, since the inside was searched
            // already.
            if (dx.abs() != r && dy.abs() != r && dz.abs() != r) continue;
            final x0 = cx + dx;
            if (x0 < 0 || x0 >= _nx) continue;
            final list = _cells[(z0 * _ny + y0) * _nx + x0];
            if (list == null) continue;
            for (final t in list) {
              final d = _pointTriangle(x, y, z, t);
              if (d < best) best = d;
            }
          }
        }
      }
      // Everything within r cells of the point's cell has been seen; a
      // triangle further out is at least r cells and the way to this cell's
      // nearest face away.
      if (best <= outside + inCell + r * _cell) return best;
    }
    return best;
  }

  double _pointTriangle(double px, double py, double pz, int t) {
    final a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3, c = ix[t * 3 + 2] * 3;
    final ax = p[a], ay = p[a + 1], az = p[a + 2];
    final abx = p[b] - ax, aby = p[b + 1] - ay, abz = p[b + 2] - az;
    final acx = p[c] - ax, acy = p[c + 1] - ay, acz = p[c + 2] - az;
    final apx = px - ax, apy = py - ay, apz = pz - az;
    final d1 = abx * apx + aby * apy + abz * apz;
    final d2 = acx * apx + acy * apy + acz * apz;
    double qx, qy, qz;
    if (d1 <= 0 && d2 <= 0) {
      qx = ax;
      qy = ay;
      qz = az;
    } else {
      final bpx = px - p[b], bpy = py - p[b + 1], bpz = pz - p[b + 2];
      final d3 = abx * bpx + aby * bpy + abz * bpz;
      final d4 = acx * bpx + acy * bpy + acz * bpz;
      final cpx = px - p[c], cpy = py - p[c + 1], cpz = pz - p[c + 2];
      final d5 = abx * cpx + aby * cpy + abz * cpz;
      final d6 = acx * cpx + acy * cpy + acz * cpz;
      final vc = d1 * d4 - d3 * d2;
      final vb = d5 * d2 - d1 * d6;
      final va = d3 * d6 - d5 * d4;
      if (d3 >= 0 && d4 <= d3) {
        qx = p[b];
        qy = p[b + 1];
        qz = p[b + 2];
      } else if (d6 >= 0 && d5 <= d6) {
        qx = p[c];
        qy = p[c + 1];
        qz = p[c + 2];
      } else if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        final v = d1 / (d1 - d3);
        qx = ax + abx * v;
        qy = ay + aby * v;
        qz = az + abz * v;
      } else if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        final w = d2 / (d2 - d6);
        qx = ax + acx * w;
        qy = ay + acy * w;
        qz = az + acz * w;
      } else if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        final w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        qx = p[b] + (p[c] - p[b]) * w;
        qy = p[b + 1] + (p[c + 1] - p[b + 1]) * w;
        qz = p[b + 2] + (p[c + 2] - p[b + 2]) * w;
      } else {
        final den = 1 / (va + vb + vc);
        final v = vb * den, w = vc * den;
        qx = ax + abx * v + acx * w;
        qy = ay + aby * v + acy * w;
        qz = az + abz * v + acz * w;
      }
    }
    final dx = px - qx, dy = py - qy, dz = pz - qz;
    return math.sqrt(dx * dx + dy * dy + dz * dz);
  }
}
