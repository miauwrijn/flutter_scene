import 'dart:typed_data';

/// The result of [weldSoup]: a mesh with shared vertices and no degenerates.
typedef WeldedSoup = ({
  Float32List positions,
  Uint32List indices,

  /// The vertex each input vertex became, for carrying attributes across.
  Uint32List remap,

  /// The source triangle each surviving triangle came from. Degenerates are
  /// dropped, so a caller holding a per-triangle table (which cluster a
  /// triangle belongs to, which part it came from) has to be able to follow
  /// them across.
  Uint32List keptTriangles,
  int droppedTriangles,
});

/// Welds vertices on position alone and drops degenerate triangles.
///
/// Normals are left out on purpose: two faces that meet at a crease share an
/// edge of one surface, and splitting it would read as an open boundary and be
/// locked. The normals are made again for each level.
///
/// [epsilon] is how far apart two positions may be and still weld.
WeldedSoup weldSoup(
  Float32List positions,
  Uint32List indices, {
  double epsilon = 1e-4,
}) {
  final count = positions.length ~/ 3;
  if (count == 0) {
    return (
      positions: Float32List(0),
      indices: Uint32List(0),
      remap: Uint32List(0),
      keptTriangles: Uint32List(0),
      droppedTriangles: indices.length ~/ 3,
    );
  }

  // A hash grid of cells [epsilon] wide, searched over a cell and its 26
  // neighbors, since two positions that belong together can fall on either side
  // of a cell boundary.
  final scale = 1 / epsilon;
  final epsilonSquared = epsilon * epsilon;
  final out = Float32List(positions.length);
  final remap = Uint32List(count);
  final cellX = Int32List(count);
  final cellY = Int32List(count);
  final cellZ = Int32List(count);

  var capacity = 16;
  while (capacity < count * 2) {
    capacity <<= 1;
  }
  final heads = Uint32List(capacity); // vertex + 1, 0 = empty
  final next = Uint32List(count);
  final mask = capacity - 1;
  var written = 0;

  for (var v = 0; v < count; v++) {
    final x = positions[v * 3];
    final y = positions[v * 3 + 1];
    final z = positions[v * 3 + 2];
    final qx = (x * scale).floor();
    final qy = (y * scale).floor();
    final qz = (z * scale).floor();

    var found = -1;
    for (var dz = -1; dz <= 1 && found < 0; dz++) {
      for (var dy = -1; dy <= 1 && found < 0; dy++) {
        for (var dx = -1; dx <= 1 && found < 0; dx++) {
          final cx = qx + dx, cy = qy + dy, cz = qz + dz;
          var at = heads[_slot(cx, cy, cz) & mask];
          while (at != 0) {
            final w = at - 1;
            if (cellX[w] == cx && cellY[w] == cy && cellZ[w] == cz) {
              final ex = out[w * 3] - x;
              final ey = out[w * 3 + 1] - y;
              final ez = out[w * 3 + 2] - z;
              if (ex * ex + ey * ey + ez * ez <= epsilonSquared) {
                found = w;
                break;
              }
            }
            at = next[w];
          }
        }
      }
    }
    if (found >= 0) {
      remap[v] = found;
      continue;
    }

    final at = written++;
    out[at * 3] = x;
    out[at * 3 + 1] = y;
    out[at * 3 + 2] = z;
    cellX[at] = qx;
    cellY[at] = qy;
    cellZ[at] = qz;
    final slot = _slot(qx, qy, qz) & mask;
    next[at] = heads[slot];
    heads[slot] = at + 1;
    remap[v] = at;
  }

  // Degenerates: a triangle whose corners are not three distinct welded
  // vertices, or whose area is zero anyway (three points on a line). Both
  // arrive from real exporters, both produce a zero-length normal, and a zero
  // normal poisons every quadric that touches it.
  final kept = Uint32List(indices.length);
  final keptTriangles = Uint32List(indices.length ~/ 3);
  var at = 0;
  var dropped = 0;
  for (var i = 0; i + 2 < indices.length; i += 3) {
    final a = remap[indices[i]];
    final b = remap[indices[i + 1]];
    final c = remap[indices[i + 2]];
    if (a == b || b == c || a == c || _isFlat(out, a, b, c)) {
      dropped++;
      continue;
    }
    keptTriangles[at ~/ 3] = i ~/ 3;
    kept[at++] = a;
    kept[at++] = b;
    kept[at++] = c;
  }

  final size = written * 3;
  return (
    // Copied to size rather than handed out as a view: a view keeps the
    // full-size buffer alive, and the saved share is the point of welding.
    positions: Float32List(size)..setRange(0, size, out),
    indices: Uint32List(at)..setRange(0, at, kept),
    remap: remap,
    keptTriangles: Uint32List(at ~/ 3)..setRange(0, at ~/ 3, keptTriangles),
    droppedTriangles: dropped,
  );
}

bool _isFlat(Float32List p, int a, int b, int c) {
  final ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
  final ux = p[b * 3] - ax, uy = p[b * 3 + 1] - ay, uz = p[b * 3 + 2] - az;
  final vx = p[c * 3] - ax, vy = p[c * 3 + 1] - ay, vz = p[c * 3 + 2] - az;
  final nx = uy * vz - uz * vy;
  final ny = uz * vx - ux * vz;
  final nz = ux * vy - uy * vx;
  // Twice the area, squared.
  return nx * nx + ny * ny + nz * nz < 1e-20;
}

/// Mixes a cell's coordinates. A collision only costs a longer chain.
int _slot(int x, int y, int z) {
  var h = 0x811c9dc5;
  h = (h ^ (x & 0xffffffff)) * 0x01000193 & 0x3fffffff;
  h = (h ^ (y & 0xffffffff)) * 0x01000193 & 0x3fffffff;
  h = (h ^ (z & 0xffffffff)) * 0x01000193 & 0x3fffffff;
  return h;
}
