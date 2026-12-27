import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';

/// The arrays of a mesh, as `VirtualGeometry.bake` takes them.
typedef DisplacedMesh = ({
  Float32List positions,
  Uint32List indices,
  Float32List normals,
  Float32List uvs,
  Float32List? uvs1,
  Float32List? colors,
  Float32List? tangents,
});

/// Splits the triangles of a mesh where [displacement] needs more of them, and
/// moves its vertices.
///
/// Vertices at one place move together, whatever their normals and texture
/// coordinates, so that no edge opens.
DisplacedMesh displaceMesh(
  SurfaceDisplacement displacement, {
  required Float32List positions,
  required Uint32List indices,
  required Float32List normals,
  required Float32List uvs,
  Float32List? uvs1,
  Float32List? colors,
  Float32List? tangents,
}) {
  final work = _Displacer(displacement, [
    (positions, 3),
    (normals, 3),
    (uvs, 2),
    if (uvs1 != null) (uvs1, 2),
    if (colors != null) (colors, 4),
    if (tangents != null) (tangents, 4),
  ], indices);
  work.split();
  work.move();
  final out = [for (var i = 0; i < work.attributes.length; i++) work.take(i)];
  var next = 3;
  return (
    positions: out[0],
    indices: Uint32List.fromList(work.indices),
    normals: out[1],
    uvs: out[2],
    uvs1: uvs1 == null ? null : out[next++],
    colors: colors == null ? null : out[next++],
    tangents: tangents == null ? null : out[next++],
  );
}

class _Displacer {
  _Displacer(this.map, List<(Float32List, int)> source, List<int> indices)
    : attributes = [for (final (values, _) in source) List.of(values)],
      widths = [for (final (_, width) in source) width],
      indices = List.of(indices),
      error = map.error ?? math.max(map.scale.abs() / 50, 1e-9) {
    for (var v = 0; v < _positions.length ~/ 3; v++) {
      _addPlace(v);
    }
  }

  // The triangles span at most this many pixels, or a detail could be missed.
  static const double _mostPixels = 32;
  static const int _mostPasses = 24;

  final SurfaceDisplacement map;
  final double error;

  /// The positions, the normals, the texture coordinates, and the others.
  final List<List<double>> attributes;
  final List<int> widths;
  List<int> indices;

  List<double> get _positions => attributes[0];
  List<double> get _normals => attributes[1];
  List<double> get _uvs => attributes[2];

  // An id for each vertex, shared by those at one place.
  final Map<(double, double, double), int> _placeIds = {};
  final List<int> _places = [];

  void _addPlace(int v) => _places.add(
    _placeIds.putIfAbsent((
      _positions[v * 3],
      _positions[v * 3 + 1],
      _positions[v * 3 + 2],
    ), () => _placeIds.length),
  );

  Float32List take(int attribute) =>
      Float32List.fromList(attributes[attribute]);

  double _offset(int v) => map.offsetAt(_uvs[v * 2], _uvs[v * 2 + 1]);

  double _pixels(int a, int b) => map.pixelsBetween(
    _uvs[a * 2] - _uvs[b * 2],
    _uvs[a * 2 + 1] - _uvs[b * 2 + 1],
  );

  double _length2(int a, int b) {
    var sum = 0.0;
    for (var k = 0; k < 3; k++) {
      final d = _positions[a * 3 + k] - _positions[b * 3 + k];
      sum += d * d;
    }
    return sum;
  }

  (int, int) _edge(int a, int b) {
    final p = _places[a], q = _places[b];
    return p < q ? (p, q) : (q, p);
  }

  void split() {
    var pending = List.generate(indices.length ~/ 3, (t) => t);
    for (var pass = 0; pass < _mostPasses && pending.isNotEmpty; pass++) {
      // An edge is split for every triangle on it or for none.
      final edges = <(int, int)>{};
      for (final t in pending) {
        final a = indices[t * 3], b = indices[t * 3 + 1];
        final c = indices[t * 3 + 2];
        if (_follows(a, b, c)) continue;
        final ab = _length2(a, b), bc = _length2(b, c), ca = _length2(c, a);
        edges.add(
          ab >= bc && ab >= ca
              ? _edge(a, b)
              : (bc >= ca ? _edge(b, c) : _edge(c, a)),
        );
      }
      if (edges.isEmpty) return;
      // Each edge adds at most a triangle to the two beside it.
      if (indices.length ~/ 3 + 2 * edges.length > map.maxTriangles) return;
      final middles = <(int, int), int>{};
      final out = <int>[], changed = <int>[];
      for (var t = 0; t < indices.length; t += 3) {
        final v = [indices[t], indices[t + 1], indices[t + 2]];
        final m = [
          for (var k = 0; k < 3; k++)
            edges.contains(_edge(v[k], v[(k + 1) % 3]))
                ? _middle(middles, v[k], v[(k + 1) % 3])
                : -1,
        ];
        final parts = _split(v, m);
        if (parts.length > 3) {
          for (var i = 0; i < parts.length; i += 3) {
            changed.add((out.length + i) ~/ 3);
          }
        }
        out.addAll(parts);
      }
      indices = out;
      pending = changed;
    }
  }

  // The triangles that replace one with vertices [v] and the middles [m] of its
  // edges, -1 where an edge stays whole.
  static List<int> _split(List<int> v, List<int> m) {
    final count = m.where((middle) => middle >= 0).length;
    if (count == 0) return v;
    if (count == 3) {
      return [
        v[0], m[0], m[2], m[0], v[1], m[1], //
        m[2], m[1], v[2], m[0], m[1], m[2],
      ];
    }
    // Turned so that the first edge is the only one split, or the last is the
    // only one whole.
    final first = count == 1
        ? m.indexWhere((middle) => middle >= 0)
        : (m.indexWhere((middle) => middle < 0) + 1) % 3;
    final a = v[first], b = v[(first + 1) % 3], c = v[(first + 2) % 3];
    final ab = m[first], bc = m[(first + 1) % 3];
    return count == 1 ? [a, ab, c, ab, b, c] : [a, ab, bc, ab, b, bc, a, bc, c];
  }

  int _middle(Map<(int, int), int> middles, int a, int b) =>
      middles.putIfAbsent(a < b ? (a, b) : (b, a), () {
        final at = _places.length;
        for (var i = 0; i < attributes.length; i++) {
          final values = attributes[i], width = widths[i];
          for (var k = 0; k < width; k++) {
            // Rounded as the arrays are, whichever way the edge is read.
            _rounded[0] = (values[a * width + k] + values[b * width + k]) / 2;
            values.add(_rounded[0]);
          }
        }
        _normalize(at);
        _addPlace(at);
        return at;
      });

  static final Float32List _rounded = Float32List(1);

  void _normalize(int v) {
    final x = _normals[v * 3], y = _normals[v * 3 + 1];
    final z = _normals[v * 3 + 2];
    final length = math.sqrt(x * x + y * y + z * z);
    if (length < 1e-9) return;
    _normals[v * 3] = x / length;
    _normals[v * 3 + 1] = y / length;
    _normals[v * 3 + 2] = z / length;
  }

  // Whether a flat triangle lies near enough to the map everywhere.
  bool _follows(int a, int b, int c) {
    final pixels = math.max(
      _pixels(a, b),
      math.max(_pixels(b, c), _pixels(c, a)),
    );
    // The map bends in the middle of its pixels, so nothing is left to find
    // within half of one.
    if (pixels <= 0.5) return true;
    if (pixels > _mostPixels) return false;
    final steps = math.max(2, (2 * pixels).ceil());
    final ha = _offset(a), hb = _offset(b), hc = _offset(c);
    for (var i = 0; i <= steps; i++) {
      for (var j = 0; j <= steps - i; j++) {
        final wa = i / steps, wb = j / steps, wc = 1 - wa - wb;
        final height = map.offsetAt(
          _uvs[a * 2] * wa + _uvs[b * 2] * wb + _uvs[c * 2] * wc,
          _uvs[a * 2 + 1] * wa + _uvs[b * 2 + 1] * wb + _uvs[c * 2 + 1] * wc,
        );
        if ((height - ha * wa - hb * wb - hc * wc).abs() > error) return false;
      }
    }
    return true;
  }

  void move() {
    // Each place moves by the mean of what its vertices would.
    final moves = Float64List(_placeIds.length * 3);
    final counts = Int32List(_placeIds.length);
    for (var v = 0; v < _places.length; v++) {
      final place = _places[v], offset = _offset(v);
      counts[place]++;
      for (var k = 0; k < 3; k++) {
        moves[place * 3 + k] += _normals[v * 3 + k] * offset;
      }
    }
    // Vertices at one place with one normal stay smooth, and others creased.
    final smooth = <(int, double, double, double), int>{};
    final groups = [
      for (var v = 0; v < _places.length; v++)
        smooth.putIfAbsent((
          _places[v],
          _normals[v * 3],
          _normals[v * 3 + 1],
          _normals[v * 3 + 2],
        ), () => smooth.length),
    ];
    for (var v = 0; v < _places.length; v++) {
      final place = _places[v];
      for (var k = 0; k < 3; k++) {
        _positions[v * 3 + k] += moves[place * 3 + k] / counts[place];
      }
    }
    final sums = Float64List(smooth.length * 3);
    for (var t = 0; t < indices.length; t += 3) {
      final a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
      final p = _positions;
      final ux = p[b] - p[a], uy = p[b + 1] - p[a + 1];
      final uz = p[b + 2] - p[a + 2];
      final vx = p[c] - p[a], vy = p[c + 1] - p[a + 1];
      final vz = p[c + 2] - p[a + 2];
      final n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (final v in [indices[t], indices[t + 1], indices[t + 2]]) {
        for (var k = 0; k < 3; k++) {
          sums[groups[v] * 3 + k] += n[k];
        }
      }
    }
    for (var v = 0; v < _places.length; v++) {
      final o = groups[v] * 3;
      final length = math.sqrt(
        sums[o] * sums[o] +
            sums[o + 1] * sums[o + 1] +
            sums[o + 2] * sums[o + 2],
      );
      if (length < 1e-20) continue;
      for (var k = 0; k < 3; k++) {
        _normals[v * 3 + k] = sums[o + k] / length;
      }
    }
  }
}
