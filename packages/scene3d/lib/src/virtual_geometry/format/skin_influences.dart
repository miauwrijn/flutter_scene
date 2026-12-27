import 'dart:math' as math;
import 'dart:typed_data';

/// Which joints move each vertex, packed in [words] words a vertex: four joints
/// of 16 bits, then their weights of 8 bits, which add up to 255.
abstract final class SkinInfluences {
  static const int words = 3;

  /// Packs four [joints] and [weights] a vertex. A vertex without any weight
  /// follows its first joint.
  static Uint32List pack(List<int> joints, Float32List weights) {
    final count = weights.length ~/ 4;
    final out = Uint32List(count * words);
    final shares = List.filled(4, 0);
    for (var v = 0; v < count; v++) {
      var sum = 0.0;
      for (var k = 0; k < 4; k++) {
        sum += math.max(0.0, weights[v * 4 + k]);
      }
      var left = 255, largest = 0;
      for (var k = 0; k < 4; k++) {
        final weight = math.max(0.0, weights[v * 4 + k]);
        shares[k] = sum > 0.0 ? (weight / sum * 255).round() : 0;
        left -= shares[k];
        if (shares[k] > shares[largest]) largest = k;
      }
      shares[largest] += left;
      final o = v * words;
      out
        ..[o] = joints[v * 4] | joints[v * 4 + 1] << 16
        ..[o + 1] = joints[v * 4 + 2] | joints[v * 4 + 3] << 16
        ..[o + 2] =
            shares[0] | shares[1] << 8 | shares[2] << 16 | shares[3] << 24;
    }
    return out;
  }

  /// Joint [k] of vertex [v].
  static int jointOf(Uint32List influences, int v, int k) =>
      (influences[v * words + (k >> 1)] >> (16 * (k & 1))) & 0xFFFF;

  /// The weight of joint [k] of vertex [v], out of 255.
  static int weightOf(Uint32List influences, int v, int k) =>
      (influences[v * words + 2] >> (8 * k)) & 0xFF;

  /// The influences of the vertices of [source] that [vertices] names.
  static Uint32List gather(Uint32List source, Int32List vertices) {
    final out = Uint32List(vertices.length * words);
    for (var v = 0; v < vertices.length; v++) {
      out.setRange(v * words, (v + 1) * words, source, vertices[v] * words);
    }
    return out;
  }

  /// For each vertex of a simplified mesh the nearest one of the mesh it was
  /// made from.
  ///
  /// Vertices at the same place get the same one, so that no cracks open
  /// between clusters. Where the source has several at one place, such as
  /// between closed lips, the normal decides.
  static Int32List nearest(
    Float32List positions,
    Float32List normals, {
    required Float32List sourcePositions,
    required Float32List? sourceNormals,
  }) {
    final grid = _PointGrid(sourcePositions);
    return Int32List.fromList([
      for (var v = 0; v * 3 < positions.length; v++)
        grid.nearest(positions, normals, v, sourceNormals),
    ]);
  }
}

/// Finds the nearest of some points.
class _PointGrid {
  _PointGrid(this._points) {
    final count = _points.length ~/ 3;
    var extent = 0.0;
    for (var k = 0; k < 3; k++) {
      var low = double.infinity, high = double.negativeInfinity;
      for (var i = k; i < _points.length; i += 3) {
        low = math.min(low, _points[i]);
        high = math.max(high, _points[i]);
      }
      _low[k] = low;
      extent = math.max(extent, high - low);
    }
    // About one point a cell on a surface.
    _cell = math.max(extent / math.max(1.0, math.sqrt(count)), 1e-9);
    for (var i = 0; i < count; i++) {
      (_cells[_keyOf(
                _at(_points, i, 0),
                _at(_points, i, 1),
                _at(_points, i, 2),
              )] ??=
              [])
          .add(i);
    }
  }

  final Float32List _points;
  final Float64List _low = Float64List(3);
  late final double _cell;
  final Map<(int, int, int), List<int>> _cells = {};

  // The rings of cells searched before every point is.
  static const int _mostRings = 6;

  int _at(Float32List points, int i, int k) =>
      ((points[i * 3 + k] - _low[k]) / _cell).floor();

  static (int, int, int) _keyOf(int x, int y, int z) => (x, y, z);

  int nearest(
    Float32List points,
    Float32List normals,
    int v,
    Float32List? sourceNormals,
  ) {
    var best = -1;
    var bestDistance = double.infinity, bestFacing = -2.0;
    // Points this much closer or further, squared, count as the same.
    final same = _cell * _cell * 1e-6;

    void consider(int i) {
      final dx = _points[i * 3] - points[v * 3];
      final dy = _points[i * 3 + 1] - points[v * 3 + 1];
      final dz = _points[i * 3 + 2] - points[v * 3 + 2];
      final distance = dx * dx + dy * dy + dz * dz;
      if (distance > bestDistance + same) return;
      final facing = sourceNormals == null
          ? 0.0
          : sourceNormals[i * 3] * normals[v * 3] +
                sourceNormals[i * 3 + 1] * normals[v * 3 + 1] +
                sourceNormals[i * 3 + 2] * normals[v * 3 + 2];
      final isCloser = distance < bestDistance - same;
      if (!isCloser &&
          (facing < bestFacing || (facing == bestFacing && i > best))) {
        return;
      }
      best = i;
      bestFacing = facing;
      bestDistance = isCloser ? distance : math.min(distance, bestDistance);
    }

    final x = _at(points, v, 0), y = _at(points, v, 1), z = _at(points, v, 2);
    for (var ring = 0; ring <= _mostRings; ring++) {
      for (var dz = -ring; dz <= ring; dz++) {
        for (var dy = -ring; dy <= ring; dy++) {
          final isFace = dz.abs() == ring || dy.abs() == ring;
          final step = isFace || ring == 0 ? 1 : 2 * ring;
          for (var dx = -ring; dx <= ring; dx += step) {
            _cells[(x + dx, y + dy, z + dz)]?.forEach(consider);
          }
        }
      }
      // Nothing in the rings that follow is closer than this.
      if (best >= 0 && bestDistance <= ring * _cell * ring * _cell) return best;
    }
    for (var i = 0; i < _points.length ~/ 3; i++) {
      consider(i);
    }
    return best;
  }
}
