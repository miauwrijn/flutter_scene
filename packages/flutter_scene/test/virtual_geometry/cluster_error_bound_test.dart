import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:flutter_test/flutter_test.dart';

// Whether each level keeps the shape its error promises. A group's error has to
// be at least every member's, its sphere has to enclose every member's, and the
// error has to cover how far the level really is from the finest one. That last
// is sampled far more densely than the bake does.

typedef _Mesh = ({Float32List p, Uint32List i, Float32List? n});

void main() {
  final shapes = <String, _Mesh>{
    'sphere': _sphere(48, 32),
    'noisy terrain': _terrain(64),
    'folded sheet': _foldedSheet(60),
    'chamfered prism': _prism(),
  };

  for (final entry in shapes.entries) {
    group(entry.key, () {
      final mesh = bakeClusterMesh(
        entry.value.p,
        entry.value.i,
        normals: entry.value.n,
      ).mesh;

      test('has coarse levels', () {
        expect(mesh.levels, greaterThan(1));
      });

      test('a group carries at least its members\' error', () {
        final g = mesh.groups;
        for (var k = 0; k < g.length; k++) {
          for (var j = 0; j < g.clusterCount[k]; j++) {
            final c = g.clusters[g.clusterStart[k] + j];
            expect(
              g.error[k],
              greaterThanOrEqualTo(mesh.clusters.lodError[c]),
              reason: 'group $k member $c',
            );
          }
        }
      });

      test('a group\'s sphere encloses its members\' spheres', () {
        final g = mesh.groups;
        final s = mesh.clusters.lodSphere;
        var worst = 0.0;
        for (var k = 0; k < g.length; k++) {
          final gx = g.sphere[k * 4], gy = g.sphere[k * 4 + 1];
          final gz = g.sphere[k * 4 + 2], gr = g.sphere[k * 4 + 3];
          for (var j = 0; j < g.clusterCount[k]; j++) {
            final c = g.clusters[g.clusterStart[k] + j];
            // Level-0 members have no LOD sphere of their own to enclose.
            if (mesh.clusters.level[c] == 0) continue;
            final dx = s[c * 4] - gx, dy = s[c * 4 + 1] - gy;
            final dz = s[c * 4 + 2] - gz;
            final out =
                math.sqrt(dx * dx + dy * dy + dz * dz) + s[c * 4 + 3] - gr;
            worst = math.max(worst, out);
          }
        }
        expect(worst, lessThan(1e-4), reason: 'member sphere outside by');
      });

      test('each level is within the error it claims', () {
        final fine = (p: mesh.positions, i: mesh.levelIndices(0));
        for (var level = 1; level < mesh.levels; level++) {
          final coarse = (p: mesh.positions, i: mesh.levelIndices(level));
          final claimed = _levelClaim(mesh, level);
          final real = math.max(
            _oneSided(coarse.p, coarse.i, fine.p, fine.i),
            _oneSided(fine.p, fine.i, coarse.p, coarse.i),
          );
          // The bake samples; allow a little over its own figure, and an
          // absolute floor for levels that claim (and keep) nothing.
          expect(
            real,
            lessThanOrEqualTo(claimed * 1.1 + 1e-4),
            reason: 'level $level: real $real against claimed $claimed',
          );
        }
      });
    });
  }
}

/// The largest error any cluster of [level] carries: what the cut assumes
/// that level is off by, at worst.
double _levelClaim(ClusterMesh mesh, int level) {
  var claim = 0.0;
  final start = mesh.levelStart[level];
  for (var c = start; c < start + mesh.levelCount[level]; c++) {
    claim = math.max(claim, mesh.clusters.lodError[c]);
  }
  return claim;
}

/// The farthest any sample of A lies from B's surface: every triangle's
/// corners, edge midpoints, center and three fixed random points.
double _oneSided(Float32List pa, Uint32List ia, Float32List pb, Uint32List ib) {
  final grid = _Grid(pb, ib);
  final rnd = math.Random(3);
  final bary = <List<double>>[
    [1, 0, 0], [0, 1, 0], [0, 0, 1], //
    [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], //
    [1 / 3, 1 / 3, 1 / 3],
    for (var k = 0; k < 3; k++)
      () {
        var u = rnd.nextDouble(), v = rnd.nextDouble();
        if (u + v > 1) {
          u = 1 - u;
          v = 1 - v;
        }
        return [u, v, 1 - u - v];
      }(),
  ];
  var worst = 0.0;
  for (var t = 0; t < ia.length; t += 3) {
    final a = ia[t] * 3, b = ia[t + 1] * 3, c = ia[t + 2] * 3;
    for (final w in bary) {
      final x = pa[a] * w[0] + pa[b] * w[1] + pa[c] * w[2];
      final y = pa[a + 1] * w[0] + pa[b + 1] * w[1] + pa[c + 1] * w[2];
      final z = pa[a + 2] * w[0] + pa[b + 2] * w[1] + pa[c + 2] * w[2];
      worst = math.max(worst, grid.distance(x, y, z));
    }
  }
  return worst;
}

/// Nearest-triangle lookup over a uniform grid, expanding ring by ring.
class _Grid {
  _Grid(this.p, this.ix) {
    var lo = [double.infinity, double.infinity, double.infinity];
    var hi = [-double.infinity, -double.infinity, -double.infinity];
    for (var v = 0; v < p.length ~/ 3; v++) {
      for (var k = 0; k < 3; k++) {
        lo[k] = math.min(lo[k], p[v * 3 + k]);
        hi[k] = math.max(hi[k], p[v * 3 + k]);
      }
    }
    final extent = [for (var k = 0; k < 3; k++) hi[k] - lo[k]];
    final big = extent.reduce(math.max);
    cell = math.max(big / 24, 1e-3);
    origin = lo;
    for (var t = 0; t < ix.length ~/ 3; t++) {
      final mn = [double.infinity, double.infinity, double.infinity];
      final mx = [-double.infinity, -double.infinity, -double.infinity];
      for (var k = 0; k < 3; k++) {
        final v = ix[t * 3 + k];
        for (var d = 0; d < 3; d++) {
          mn[d] = math.min(mn[d], p[v * 3 + d]);
          mx[d] = math.max(mx[d], p[v * 3 + d]);
        }
      }
      final a = [for (var d = 0; d < 3; d++) ((mn[d] - lo[d]) / cell).floor()];
      final b = [for (var d = 0; d < 3; d++) ((mx[d] - lo[d]) / cell).floor()];
      for (var x = a[0]; x <= b[0]; x++) {
        for (var y = a[1]; y <= b[1]; y++) {
          for (var z = a[2]; z <= b[2]; z++) {
            (cells[_key(x, y, z)] ??= []).add(t);
          }
        }
      }
    }
  }

  final Float32List p;
  final Uint32List ix;
  late final double cell;
  late final List<double> origin;
  final Map<int, List<int>> cells = {};

  static int _key(int x, int y, int z) =>
      (x + 1024) * 4194304 + (y + 1024) * 2048 + (z + 1024);

  double distance(double x, double y, double z) {
    final cx = ((x - origin[0]) / cell).floor();
    final cy = ((y - origin[1]) / cell).floor();
    final cz = ((z - origin[2]) / cell).floor();
    var best = double.infinity;
    for (var r = 0; r < 48; r++) {
      for (var dx = -r; dx <= r; dx++) {
        for (var dy = -r; dy <= r; dy++) {
          for (var dz = -r; dz <= r; dz++) {
            if (dx.abs() != r && dy.abs() != r && dz.abs() != r) continue;
            final list = cells[_key(cx + dx, cy + dy, cz + dz)];
            if (list == null) continue;
            for (final t in list) {
              best = math.min(best, _pointTriangle(x, y, z, t));
            }
          }
        }
      }
      // Anything in a ring further out is at least r cells away.
      if (best <= r * cell) break;
    }
    return best;
  }

  double _pointTriangle(double px, double py, double pz, int t) {
    final a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3, c = ix[t * 3 + 2] * 3;
    final q = _closest(
      [px, py, pz],
      [p[a], p[a + 1], p[a + 2]],
      [p[b], p[b + 1], p[b + 2]],
      [p[c], p[c + 1], p[c + 2]],
    );
    final dx = q[0] - px, dy = q[1] - py, dz = q[2] - pz;
    return math.sqrt(dx * dx + dy * dy + dz * dz);
  }
}

// Ericson, Real-Time Collision Detection 5.1.5.
List<double> _closest(
  List<double> p,
  List<double> a,
  List<double> b,
  List<double> c,
) {
  List<double> sub(List<double> u, List<double> v) => [
    u[0] - v[0],
    u[1] - v[1],
    u[2] - v[2],
  ];
  double dot(List<double> u, List<double> v) =>
      u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  List<double> add(List<double> u, List<double> v, double s) => [
    u[0] + v[0] * s,
    u[1] + v[1] * s,
    u[2] + v[2] * s,
  ];
  final ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  final d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;
  final bp = sub(p, b);
  final d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;
  final vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, ab, d1 / (d1 - d3));
  final cp = sub(p, c);
  final d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;
  final vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, ac, d2 / (d2 - d6));
  final va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    return add(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }
  final denom = 1 / (va + vb + vc);
  return add(add(a, ab, vb * denom), ac, vc * denom);
}

_Mesh _grid(int nx, int ny, List<double> Function(double u, double v) at) {
  final p = <double>[], ix = <int>[];
  for (var j = 0; j <= ny; j++) {
    for (var i = 0; i <= nx; i++) {
      p.addAll(at(i / nx, j / ny));
    }
  }
  for (var j = 0; j < ny; j++) {
    for (var i = 0; i < nx; i++) {
      final a = j * (nx + 1) + i;
      ix.addAll([a, a + 1, a + nx + 2, a, a + nx + 2, a + nx + 1]);
    }
  }
  return (p: Float32List.fromList(p), i: Uint32List.fromList(ix), n: null);
}

_Mesh _sphere(int seg, int rings) => _grid(seg, rings, (u, v) {
  final th = u * 2 * math.pi, ph = v * math.pi;
  return [
    math.sin(ph) * math.cos(th),
    math.sin(ph) * math.sin(th),
    math.cos(ph),
  ];
});

_Mesh _terrain(int n) {
  final rnd = math.Random(11);
  final h = List.generate((n + 1) * (n + 1), (_) => rnd.nextDouble() * 0.05);
  return _grid(n, n, (u, v) {
    final i = (u * n).round(), j = (v * n).round();
    return [
      u * 10,
      v * 10,
      math.sin(u * 6) * math.cos(v * 5) * 0.8 + h[j * (n + 1) + i],
    ];
  });
}

/// A sheet folded back on itself 3 mm apart: the curtain case the bake's
/// own comment names.
_Mesh _foldedSheet(int n) => _grid(n, 20, (u, v) {
  final s = u * 2;
  return s <= 1
      ? [s, v, math.sin(v * 9) * 0.05]
      : [2 - s, v, math.sin(v * 9) * 0.05 + 0.003];
});

_Mesh _prism() {
  final p = <double>[], n = <double>[], ix = <int>[];
  const half = 0.5, chamfer = 0.02, rings = 40, across = 10, length = 2.0;
  const c = half - chamfer;
  final profile = <List<double>>[
    [half, -c], [half, c], [c, half], [-c, half], //
    [-half, c], [-half, -c], [-c, -half], [c, -half],
  ];
  for (var f = 0; f < 8; f++) {
    final a = profile[f], b = profile[(f + 1) % 8];
    final ex = b[0] - a[0], ey = b[1] - a[1];
    final len = math.sqrt(ex * ex + ey * ey);
    final nx = ey / len, ny = -ex / len;
    final segments = f.isEven ? across : 1;
    final base = p.length ~/ 3;
    for (var r = 0; r <= rings; r++) {
      for (var s = 0; s <= segments; s++) {
        final t = s / segments;
        p.addAll([a[0] + ex * t, a[1] + ey * t, r * length / rings]);
        n.addAll([nx, ny, 0]);
      }
    }
    final row = segments + 1;
    for (var r = 0; r < rings; r++) {
      for (var s = 0; s < segments; s++) {
        final v0 = base + r * row + s;
        ix.addAll([v0, v0 + 1, v0 + row + 1, v0, v0 + row + 1, v0 + row]);
      }
    }
  }
  return (
    p: Float32List.fromList(p),
    i: Uint32List.fromList(ix),
    n: Float32List.fromList(n),
  );
}
