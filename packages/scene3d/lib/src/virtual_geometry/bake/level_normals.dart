import 'dart:math' as math;
import 'dart:typed_data';

/// Shading normals per corner, nine floats per triangle, averaged over the
/// faces around each vertex that are within [creaseAngle] of it.
///
/// They are per corner because the bake welds on position alone (see
/// `weldSoup`), so a vertex on a crease needs several.
Float32List cornerNormals(
  Float32List positions,
  Uint32List indices, {
  double creaseAngle = 20 * math.pi / 180,
}) {
  final triangleCount = indices.length ~/ 3;
  final vertexCount = positions.length ~/ 3;
  final out = Float32List(triangleCount * 9);
  if (triangleCount == 0) return out;

  final faceX = Float64List(triangleCount);
  final faceY = Float64List(triangleCount);
  final faceZ = Float64List(triangleCount);
  final area = Float64List(triangleCount);
  for (var t = 0; t < triangleCount; t++) {
    final a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    final ax = positions[a * 3],
        ay = positions[a * 3 + 1],
        az = positions[a * 3 + 2];
    final ux = positions[b * 3] - ax,
        uy = positions[b * 3 + 1] - ay,
        uz = positions[b * 3 + 2] - az;
    final vx = positions[c * 3] - ax,
        vy = positions[c * 3 + 1] - ay,
        vz = positions[c * 3 + 2] - az;
    final nx = uy * vz - uz * vy;
    final ny = uz * vx - ux * vz;
    final nz = ux * vy - uy * vx;
    final len = math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len <= 0) continue;
    faceX[t] = nx / len;
    faceY[t] = ny / len;
    faceZ[t] = nz / len;
    area[t] = len * 0.5;
  }

  // The triangles at each vertex, as offsets into one list.
  final start = Uint32List(vertexCount + 1);
  for (var i = 0; i < indices.length; i++) {
    start[indices[i] + 1]++;
  }
  for (var v = 0; v < vertexCount; v++) {
    start[v + 1] += start[v];
  }
  final cursor = Uint32List(vertexCount)..setRange(0, vertexCount, start);
  final around = Uint32List(indices.length);
  for (var t = 0; t < triangleCount; t++) {
    for (var k = 0; k < 3; k++) {
      around[cursor[indices[t * 3 + k]]++] = t;
    }
  }

  final cosCrease = math.cos(creaseAngle);
  for (var t = 0; t < triangleCount; t++) {
    for (var k = 0; k < 3; k++) {
      final v = indices[t * 3 + k];
      var sx = 0.0, sy = 0.0, sz = 0.0;
      for (var i = start[v]; i < start[v + 1]; i++) {
        final f = around[i];
        final dot =
            faceX[f] * faceX[t] + faceY[f] * faceY[t] + faceZ[f] * faceZ[t];
        if (dot < cosCrease) continue;
        sx += faceX[f] * area[f];
        sy += faceY[f] * area[f];
        sz += faceZ[f] * area[f];
      }
      final len = math.sqrt(sx * sx + sy * sy + sz * sz);
      final at = t * 9 + k * 3;
      if (len <= 0) {
        out[at] = faceX[t];
        out[at + 1] = faceY[t];
        out[at + 2] = faceZ[t];
      } else {
        out[at] = sx / len;
        out[at + 1] = sy / len;
        out[at + 2] = sz / len;
      }
    }
  }
  return out;
}
