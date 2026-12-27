import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // A square prism with small chamfers on its four long edges, flat-shaded. A
  // coarse level must not borrow a chamfer's normal for the face beside it.
  ({Float32List positions, Float32List normals, Uint32List indices})
  chamferedPrism({
    double half = 0.5,
    double chamfer = 0.02,
    int rings = 60,
    int across = 12,
    double length = 2.0,
  }) {
    // The profile's eight corners, counter-clockwise, and the eight faces
    // between them: big faces on ±x/±y, chamfers on the diagonals.
    final c = half - chamfer;
    final profile = <List<double>>[
      [half, -c], [half, c], [c, half], [-c, half], //
      [-half, c], [-half, -c], [-c, -half], [c, -half],
    ];
    final p = <double>[], n = <double>[], ix = <int>[];
    for (var f = 0; f < 8; f++) {
      final a = profile[f], b = profile[(f + 1) % 8];
      final ex = b[0] - a[0], ey = b[1] - a[1];
      final len = math.sqrt(ex * ex + ey * ey);
      // Outward normal of a counter-clockwise edge.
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
          final v0 = base + r * row + s, v1 = v0 + 1;
          final v2 = v0 + row, v3 = v1 + row;
          ix.addAll([v0, v1, v3, v0, v3, v2]);
        }
      }
    }
    return (
      positions: Float32List.fromList(p),
      normals: Float32List.fromList(n),
      indices: Uint32List.fromList(ix),
    );
  }

  test('a coarse level keeps a flat face flat beside a chamfer', () {
    final prism = chamferedPrism();
    final mesh = bakeClusterMesh(
      prism.positions,
      prism.indices,
      normals: prism.normals,
    ).mesh;
    expect(mesh.levelStart.length, greaterThan(1), reason: 'no coarse level');
    const axes = [
      [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], //
    ];
    var checked = 0;
    var worst = 1.0;
    for (var level = 1; level < mesh.levelStart.length; level++) {
      final start = mesh.levelStart[level];
      for (var k = start; k < start + mesh.levelCount[level]; k++) {
        final first = mesh.clusters.firstIndex[k];
        final end = first + mesh.clusters.indexCount[k];
        for (var i = first; i < end; i += 3) {
          final a = mesh.indices[i], b = mesh.indices[i + 1];
          final c = mesh.indices[i + 2];
          double at(int v, int k) => mesh.positions[v * 3 + k];
          final ux = at(b, 0) - at(a, 0), uy = at(b, 1) - at(a, 1);
          final uz = at(b, 2) - at(a, 2);
          final vx = at(c, 0) - at(a, 0), vy = at(c, 1) - at(a, 1);
          final vz = at(c, 2) - at(a, 2);
          var fx = uy * vz - uz * vy, fy = uz * vx - ux * vz;
          final fz = ux * vy - uy * vx;
          final len = math.sqrt(fx * fx + fy * fy + fz * fz);
          if (len < 1e-9) continue;
          fx /= len;
          fy /= len;
          // Only triangles lying on one of the big faces.
          final axis = axes.where((ax) => ax[0] * fx + ax[1] * fy > 0.999);
          if (axis.isEmpty) continue;
          final ax = axis.first;
          for (final v in [a, b, c]) {
            final d =
                mesh.normals[v * 3] * ax[0] + mesh.normals[v * 3 + 1] * ax[1];
            worst = math.min(worst, d);
            checked++;
          }
        }
      }
    }
    expect(checked, greaterThan(0), reason: 'no big-face triangles coarse');
    // Within 5 degrees of the face's own normal at every corner.
    expect(worst, greaterThan(math.cos(5 * math.pi / 180)));
  });
}
