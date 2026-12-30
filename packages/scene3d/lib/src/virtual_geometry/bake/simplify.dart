import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/quadric.dart';
import 'package:scene3d/src/virtual_geometry/bake/triangle_graph.dart';

/// What [simplifyLocked] produced: a mesh in its own vertex numbering, and the
/// object-space distance the worst surviving collapse moved the surface.
typedef SimplifiedMesh = ({
  Float32List positions,
  Uint32List indices,

  /// The attributes of each surviving triangle's corners when the caller
  /// supplied them, else empty. They are per corner because a point on a seam
  /// has two places in the texture.
  Float32List cornerAttributes,
  double error,
});

/// Simplifies a mesh by quadric edge contraction without moving a locked
/// vertex.
///
/// A group is simplified while its neighbors are not, so its border must stay
/// exactly where it is or the surface would crack. A vertex may still collapse
/// into a locked one.
///
/// [targetTriangles] is a goal. A group whose every edge is locked returns
/// unchanged with error 0.
///
/// [seams] marks the vertices where the texture is cut. Nothing collapses into
/// one, since the arriving face would have to pick one of the charts that meet
/// there.
///
/// [cornerAttributes] holds [attributeSize] floats for each corner, which are
/// interpolated as vertices move.
///
/// [mergeRadius] also lets vertices that are close but not connected contract
/// into each other, which lets many small closed solids become fewer. Zero
/// keeps collapses on edges.
SimplifiedMesh simplifyLocked(
  Float32List positions,
  Uint32List indices,
  Uint8List locked, {
  required int targetTriangles,
  double maxError = double.infinity,
  double mergeRadius = 0,
  Float32List? cornerAttributes,
  int attributeSize = 2,
  Uint8List? seams,
}) => _Simplifier(
  positions,
  indices,
  locked,
  mergeRadius,
  cornerAttributes,
  attributeSize,
  seams,
).run(targetTriangles, maxError);

class _Simplifier {
  _Simplifier(
    Float32List positions,
    Uint32List indices,
    this.locked,
    this.mergeRadius,
    Float32List? cornerAttributes,
    this.attributeSize,
    Uint8List? seams,
  ) : seam = seams ?? Uint8List(positions.length ~/ 3),
      attributes = cornerAttributes == null
          ? null
          : (Float32List(cornerAttributes.length)..setAll(0, cornerAttributes)),
      vertexCount = positions.length ~/ 3,
      triangleCount = indices.length ~/ 3,
      pos = Float64List(positions.length),
      tri = Int32List(indices.length) {
    for (var i = 0; i < positions.length; i++) {
      pos[i] = positions[i];
    }
    for (var i = 0; i < indices.length; i++) {
      tri[i] = indices[i];
    }
    alive = Uint8List(triangleCount)..fillRange(0, triangleCount, 1);
    dead = Uint8List(vertexCount);
    version = Int32List(vertexCount);
    quadrics = Quadrics.forVertices(vertexCount);
    weights = Float64List(vertexCount);
    vertTris = List.generate(vertexCount, (_) => <int>{}, growable: false);
    vertNbr = List.generate(vertexCount, (_) => <int>{}, growable: false);
  }

  final int vertexCount;
  final int triangleCount;
  final Float64List pos;
  final Int32List tri;
  final Uint8List locked;

  /// Vertices nothing may collapse into; see [simplifyLocked].
  final Uint8List seam;
  final double mergeRadius;

  /// [attributeSize] floats per corner, mutated in place as corners are
  /// re-pointed. Null when the mesh carries none.
  final Float32List? attributes;
  final int attributeSize;

  late final Uint8List alive;
  late final Uint8List dead;
  late final Int32List version;
  late final Float64List quadrics;

  /// The plane weight each vertex's quadric accumulated. Dividing by it turns
  /// the quadric's value into a squared distance.
  late final Float64List weights;
  late final List<Set<int>> vertTris;
  late final List<Set<int>> vertNbr;

  final Float64List _merged = Float64List(Quadrics.stride);
  final Float64List _target = Float64List(3);
  final List<_Candidate> _heap = [];

  int _live = 0;
  double _worst = 0;
  bool _relaxed = false;

  SimplifiedMesh run(int targetTriangles, double maxError) {
    _live = triangleCount;
    _buildTopology();
    _buildQuadrics();
    _seedCandidates();

    final errorCap = maxError * maxError;
    _drain(targetTriangles, errorCap);
    // Surfaces that only stand near each other join after every edge collapse
    // is taken. Merging them removes no triangles, and doing it first makes the
    // flip and fold checks reject the edge collapses that would.
    if (_live > targetTriangles && mergeRadius > 0) {
      _seedVirtualPairs();
      _drain(targetTriangles, errorCap);
    }
    // Last, the same collapses without the flip and fold checks. A small closed
    // solid cannot lose a triangle while those hold, and where such a level is
    // drawn the solid is a few pixels wide. Only for a group that hardly
    // shrank, since a sheet with a long locked border would fold over.
    if (_live > targetTriangles && _live > triangleCount * 0.8) {
      _relaxed = true;
      _reseed();
      _drain(targetTriangles, errorCap);
    }
    return _compact();
  }

  void _drain(int targetTriangles, double errorCap) {
    while (_live > targetTriangles && _heap.isNotEmpty) {
      final c = _pop();
      if (dead[c.u] != 0 || dead[c.v] != 0) continue;
      if (c.stamp != version[c.u] + version[c.v]) {
        final fresh = _evaluate(c.u, c.v);
        if (fresh != null) _push(fresh);
        continue;
      }
      // The heap is in [priority] order, which is the cost and a sliver of
      // shape: a collapse over the cap is passed over, and once even the
      // priorities are past it, nothing left is cheap enough.
      if (c.cost > errorCap) {
        if (c.priority > 2 * errorCap) break;
        continue;
      }
      if (!_collapse(c)) continue;
      // How far the surface moved, and not how far it turned. Coarse levels
      // borrow the fine surface's normals, which keeps their shading right.
      final moved = math.sqrt(c.cost);
      if (moved > _worst) _worst = moved;
    }
  }

  // --- Setup -----------------------------------------------------------------

  void _buildTopology() {
    for (var t = 0; t < triangleCount; t++) {
      final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
      vertTris[a].add(t);
      vertTris[b].add(t);
      vertTris[c].add(t);
      vertNbr[a]
        ..add(b)
        ..add(c);
      vertNbr[b]
        ..add(a)
        ..add(c);
      vertNbr[c]
        ..add(a)
        ..add(b);
    }
  }

  void _buildQuadrics() {
    for (var t = 0; t < triangleCount; t++) {
      final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
      final ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
      final ux = pos[b * 3] - ax,
          uy = pos[b * 3 + 1] - ay,
          uz = pos[b * 3 + 2] - az;
      final vx = pos[c * 3] - ax,
          vy = pos[c * 3 + 1] - ay,
          vz = pos[c * 3 + 2] - az;
      var nx = uy * vz - uz * vy;
      var ny = uz * vx - ux * vz;
      var nz = ux * vy - uy * vx;
      final len = math.sqrt(nx * nx + ny * ny + nz * nz);
      if (len <= 0) continue;
      nx /= len;
      ny /= len;
      nz /= len;
      final d = -(nx * ax + ny * ay + nz * az);
      final area = len * 0.5;
      Quadrics.addPlane(quadrics, a, nx, ny, nz, d, area);
      Quadrics.addPlane(quadrics, b, nx, ny, nz, d, area);
      Quadrics.addPlane(quadrics, c, nx, ny, nz, d, area);
      weights[a] += area;
      weights[b] += area;
      weights[c] += area;
    }

    // An open edge gets a plane through it, perpendicular to its face. Without
    // it the outline of an open mesh pulls inward.
    final graph = TriangleGraph.of(
      Uint32List(tri.length)..setRange(0, tri.length, tri),
      vertexCount,
    );
    for (var e = 0; e < graph.edgeCount; e++) {
      if (!graph.isOpen(e)) continue;
      final a = graph.edgeA[e], b = graph.edgeB[e];
      final t = graph.edgeTri0[e];
      final fx = _faceNormalX(t), fy = _faceNormalY(t), fz = _faceNormalZ(t);
      var ex = pos[b * 3] - pos[a * 3];
      var ey = pos[b * 3 + 1] - pos[a * 3 + 1];
      var ez = pos[b * 3 + 2] - pos[a * 3 + 2];
      final elen = math.sqrt(ex * ex + ey * ey + ez * ez);
      if (elen <= 0) continue;
      ex /= elen;
      ey /= elen;
      ez /= elen;
      var nx = ey * fz - ez * fy;
      var ny = ez * fx - ex * fz;
      var nz = ex * fy - ey * fx;
      final nlen = math.sqrt(nx * nx + ny * ny + nz * nz);
      if (nlen <= 0) continue;
      nx /= nlen;
      ny /= nlen;
      nz /= nlen;
      final d = -(nx * pos[a * 3] + ny * pos[a * 3 + 1] + nz * pos[a * 3 + 2]);
      final w = elen * elen;
      Quadrics.addPlane(quadrics, a, nx, ny, nz, d, w);
      Quadrics.addPlane(quadrics, b, nx, ny, nz, d, w);
      weights[a] += w;
      weights[b] += w;
    }
  }

  void _seedCandidates() {
    for (var v = 0; v < vertexCount; v++) {
      for (final n in vertNbr[v]) {
        if (n <= v) continue;
        final c = _evaluate(v, n);
        if (c != null) _push(c);
      }
    }
  }

  /// Offers every surviving edge again, for a pass under different rules.
  void _reseed() {
    for (var v = 0; v < vertexCount; v++) {
      if (dead[v] != 0) continue;
      for (final n in vertNbr[v]) {
        if (n <= v || dead[n] != 0) continue;
        final c = _evaluate(v, n);
        if (c != null) _push(c);
      }
    }
  }

  /// Adds contractions between vertices that are near each other but share no
  /// edge. They pay their quadric cost like any other.
  void _seedVirtualPairs() {
    final cell = mergeRadius;
    final radiusSquared = mergeRadius * mergeRadius;
    final grid = <int, List<int>>{};
    for (var v = 0; v < vertexCount; v++) {
      grid
          .putIfAbsent(
            _cellKey(
              (pos[v * 3] / cell).floor(),
              (pos[v * 3 + 1] / cell).floor(),
              (pos[v * 3 + 2] / cell).floor(),
            ),
            () => <int>[],
          )
          .add(v);
    }
    for (var v = 0; v < vertexCount; v++) {
      final cx = (pos[v * 3] / cell).floor();
      final cy = (pos[v * 3 + 1] / cell).floor();
      final cz = (pos[v * 3 + 2] / cell).floor();
      for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
          for (var dx = -1; dx <= 1; dx++) {
            final bucket = grid[_cellKey(cx + dx, cy + dy, cz + dz)];
            if (bucket == null) continue;
            for (final w in bucket) {
              if (w <= v || vertNbr[v].contains(w)) continue;
              final ex = pos[w * 3] - pos[v * 3];
              final ey = pos[w * 3 + 1] - pos[v * 3 + 1];
              final ez = pos[w * 3 + 2] - pos[v * 3 + 2];
              if (ex * ex + ey * ey + ez * ez > radiusSquared) continue;
              final c = _evaluate(v, w);
              if (c != null) _push(c);
            }
          }
        }
      }
    }
  }

  // A product, as the web shifts 32 bits only.
  static int _cellKey(int x, int y, int z) =>
      ((z & 0x1ff) * 0x200000 + (y & 0x1fffff)) * 0x200000 + (x & 0x1fffff);

  // --- The collapse ----------------------------------------------------------

  /// Whether the quadric's minimum [t] lies within the sphere around the edge.
  ///
  /// On a thin solid the planes are nearly parallel, and the minimum can slide
  /// far along them at almost no cost.
  bool _nearEdge(int u, int v, Float64List t) {
    final ux = pos[u * 3], uy = pos[u * 3 + 1], uz = pos[u * 3 + 2];
    final vx = pos[v * 3], vy = pos[v * 3 + 1], vz = pos[v * 3 + 2];
    final mx = (ux + vx) * 0.5, my = (uy + vy) * 0.5, mz = (uz + vz) * 0.5;
    final ex = vx - ux, ey = vy - uy, ez = vz - uz;
    final half2 = (ex * ex + ey * ey + ez * ez) * 0.25;
    final dx = t[0] - mx, dy = t[1] - my, dz = t[2] - mz;
    return dx * dx + dy * dy + dz * dz <= half2;
  }

  /// The cost of contracting `u`-`v`, and which way round. Null when the pair
  /// cannot be contracted at all (both ends pinned).
  _Candidate? _evaluate(int u, int v) {
    // A seam is not a candidate at either end: the coordinate a face would
    // have to take at one is genuinely ambiguous.
    if (seam[u] != 0 || seam[v] != 0) return null;
    final lockedU = locked[u] != 0;
    final lockedV = locked[v] != 0;
    if (lockedU && lockedV) return null;

    for (var i = 0; i < Quadrics.stride; i++) {
      _merged[i] =
          quadrics[u * Quadrics.stride + i] + quadrics[v * Quadrics.stride + i];
    }

    final int keep, die;
    double x, y, z;
    if (lockedU || lockedV) {
      keep = lockedU ? u : v;
      die = lockedU ? v : u;
      x = pos[keep * 3];
      y = pos[keep * 3 + 1];
      z = pos[keep * 3 + 2];
    } else {
      keep = u;
      die = v;
      if (Quadrics.solve(_merged, 0, _target) && _nearEdge(u, v, _target)) {
        x = _target[0];
        y = _target[1];
        z = _target[2];
      } else {
        // Degenerate solve: take the best of the three obvious answers
        // rather than the point at infinity the inverse would have given.
        final mx = (pos[u * 3] + pos[v * 3]) * 0.5;
        final my = (pos[u * 3 + 1] + pos[v * 3 + 1]) * 0.5;
        final mz = (pos[u * 3 + 2] + pos[v * 3 + 2]) * 0.5;
        final eu = Quadrics.error(
          _merged,
          0,
          pos[u * 3],
          pos[u * 3 + 1],
          pos[u * 3 + 2],
        );
        final ev = Quadrics.error(
          _merged,
          0,
          pos[v * 3],
          pos[v * 3 + 1],
          pos[v * 3 + 2],
        );
        final em = Quadrics.error(_merged, 0, mx, my, mz);
        if (eu <= ev && eu <= em) {
          x = pos[u * 3];
          y = pos[u * 3 + 1];
          z = pos[u * 3 + 2];
        } else if (ev <= em) {
          x = pos[v * 3];
          y = pos[v * 3 + 1];
          z = pos[v * 3 + 2];
        } else {
          x = mx;
          y = my;
          z = mz;
        }
      }
    }
    // Divided by the accumulated weight, so [cost] is a squared distance.
    final weight = weights[u] + weights[v];
    final raw = Quadrics.error(_merged, 0, x, y, z);
    final cost = weight > 0 ? raw / weight : raw;
    return _Candidate(
      u: u,
      v: v,
      keep: keep,
      die: die,
      x: x,
      y: y,
      z: z,
      cost: cost,
      priority: cost + _shapePenalty(u, v, keep, die, x, y, z),
      stamp: version[u] + version[v],
    );
  }

  /// Orders collapses that move the surface alike: how far from equilateral the
  /// worst triangle left around the merged vertex is, as a squared distance of
  /// at most a ten-thousandth of the edge's length squared.
  ///
  /// On a flat surface every collapse costs nothing, and without this it ends
  /// in slivers.
  double _shapePenalty(
    int u,
    int v,
    int keep,
    int die,
    double x,
    double y,
    double z,
  ) {
    final ex = pos[u * 3] - pos[v * 3];
    final ey = pos[u * 3 + 1] - pos[v * 3 + 1];
    final ez = pos[u * 3 + 2] - pos[v * 3 + 2];
    final edge2 = ex * ex + ey * ey + ez * ez;
    var worst = 1.0;
    for (final set in [vertTris[die], vertTris[keep]]) {
      for (final t in set) {
        if (alive[t] == 0) continue;
        var ax = 0.0, ay = 0.0, az = 0.0;
        var bx = 0.0, by = 0.0, bz = 0.0;
        var cx = 0.0, cy = 0.0, cz = 0.0;
        var shared = 0;
        for (var k = 0; k < 3; k++) {
          final w = tri[t * 3 + k];
          final double px, py, pz;
          if (w == die || w == keep) {
            shared++;
            px = x;
            py = y;
            pz = z;
          } else {
            px = pos[w * 3];
            py = pos[w * 3 + 1];
            pz = pos[w * 3 + 2];
          }
          switch (k) {
            case 0:
              ax = px;
              ay = py;
              az = pz;
            case 1:
              bx = px;
              by = py;
              bz = pz;
            default:
              cx = px;
              cy = py;
              cz = pz;
          }
        }
        if (shared > 1) continue; // folds away
        final ux = bx - ax, uy = by - ay, uz = bz - az;
        final vx = cx - ax, vy = cy - ay, vz = cz - az;
        final wx = cx - bx, wy = cy - by, wz = cz - bz;
        final nx = uy * vz - uz * vy;
        final ny = uz * vx - ux * vz;
        final nz = ux * vy - uy * vx;
        final twiceArea = math.sqrt(nx * nx + ny * ny + nz * nz);
        final sum =
            ux * ux +
            uy * uy +
            uz * uz +
            vx * vx +
            vy * vy +
            vz * vz +
            wx * wx +
            wy * wy +
            wz * wz;
        if (sum <= 0) continue;
        // 1 for an equilateral triangle, 0 for a sliver.
        final quality = 2 * math.sqrt(3) * twiceArea / sum;
        if (quality < worst) worst = quality;
      }
    }
    return 1e-4 * edge2 * (1 - worst.clamp(0.0, 1.0));
  }

  bool _collapse(_Candidate c) {
    final keep = c.keep, die = c.die;
    if (!_linkCondition(keep, die)) return false;
    if (!_relaxed && _wouldFold(keep, die)) return false;
    if (_deviation(c, rejectFlips: !_relaxed) < 0) return false;

    // The attributes at the merged vertex's new position. A locked vertex does
    // not move and may sit in several charts, so its corners stay as they are
    // and the arriving ones take those of a triangle that had both ends (see
    // [_keptAttributes]).
    final merged = locked[keep] != 0
        ? _keptAttributes(keep, die)
        : _interpolatedAttributes(keep, die, c.x, c.y, c.z);

    pos[keep * 3] = c.x;
    pos[keep * 3 + 1] = c.y;
    pos[keep * 3 + 2] = c.z;
    Quadrics.add(quadrics, keep, die);
    weights[keep] += weights[die];

    for (final t in vertTris[die].toList()) {
      if (alive[t] == 0) continue;
      final a = tri[t * 3], b = tri[t * 3 + 1], cc = tri[t * 3 + 2];
      if (a == keep || b == keep || cc == keep) {
        // The triangle had both ends of the edge: it folds to a line.
        alive[t] = 0;
        _live--;
        vertTris[a].remove(t);
        vertTris[b].remove(t);
        vertTris[cc].remove(t);
        continue;
      }
      for (var k = 0; k < 3; k++) {
        if (tri[t * 3 + k] != die) continue;
        tri[t * 3 + k] = keep;
        if (attributes == null) continue;
        // Which of the kept vertex's attributes this face should use. A locked
        // vertex can sit in several charts, and the right ones are those
        // nearest the face's other two corners.
        final chosen =
            _attributesClosestTo(keep, t, (k + 1) % 3, (k + 2) % 3) ??
            merged ??
            _attributesAt(keep);
        if (chosen != null) _setAttributes(t, k, chosen);
      }
      vertTris[die].remove(t);
      vertTris[keep].add(t);
    }

    // A free vertex is on no seam, so every corner at it has the same
    // attributes.
    if (merged != null && locked[keep] == 0) {
      for (final t in vertTris[keep]) {
        if (alive[t] == 0) continue;
        for (var k = 0; k < 3; k++) {
          if (tri[t * 3 + k] == keep) _setAttributes(t, k, merged);
        }
      }
    }

    for (final n in vertNbr[die]) {
      if (n == keep || dead[n] != 0) continue;
      vertNbr[n].remove(die);
      vertNbr[n].add(keep);
      vertNbr[keep].add(n);
    }
    vertNbr[keep].remove(die);
    for (final n in vertNbr[die]) {
      vertNbr[n].remove(die);
    }
    vertNbr[die].clear();
    vertTris[die].clear();
    dead[die] = 1;
    version[keep]++;
    for (final n in vertNbr[keep]) {
      version[n]++;
    }

    for (final n in vertNbr[keep]) {
      final fresh = _evaluate(keep, n);
      if (fresh != null) _push(fresh);
    }
    return true;
  }

  void _setAttributes(int triangle, int corner, Float64List values) =>
      attributes!.setAll((triangle * 3 + corner) * attributeSize, values);

  Float64List _attributesOf(int triangle, int corner) {
    final at = (triangle * 3 + corner) * attributeSize;
    return Float64List(attributeSize)
      ..setRange(0, attributeSize, attributes!, at);
  }

  /// The attributes at the point the collapse lands on.
  Float64List? _interpolatedAttributes(
    int keep,
    int die,
    double x,
    double y,
    double z,
  ) {
    if (attributes == null) return null;
    // Read off a face rather than off the edge, since the minimum usually lies
    // beside the edge. Outside the triangle the same linear form extrapolates.
    for (final t in vertTris[die]) {
      if (alive[t] == 0) continue;
      final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
      if (a != keep && b != keep && c != keep) continue;
      final found = _attributesInTriangle(t, x, y, z);
      if (found != null) return found;
    }
    for (final t in vertTris[keep]) {
      if (alive[t] == 0) continue;
      final found = _attributesInTriangle(t, x, y, z);
      if (found != null) return found;
    }
    return _attributesAt(keep) ?? _attributesAt(die);
  }

  /// The attributes triangle [t]'s own mapping gives at a point, found by
  /// barycentric coordinates in its plane. Null when the triangle is too thin
  /// to solve.
  Float64List? _attributesInTriangle(int t, double x, double y, double z) {
    final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
    final ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    final ux = pos[b * 3] - ax, uy = pos[b * 3 + 1] - ay;
    final uz = pos[b * 3 + 2] - az;
    final vx = pos[c * 3] - ax, vy = pos[c * 3 + 1] - ay;
    final vz = pos[c * 3 + 2] - az;
    final wx = x - ax, wy = y - ay, wz = z - az;

    final uu = ux * ux + uy * uy + uz * uz;
    final vv = vx * vx + vy * vy + vz * vz;
    final uv = ux * vx + uy * vy + uz * vz;
    final denominator = uu * vv - uv * uv;
    if (denominator.abs() < 1e-18) return null;
    final wu = wx * ux + wy * uy + wz * uz;
    final wv = wx * vx + wy * vy + wz * vz;
    final beta = (vv * wu - uv * wv) / denominator;
    final gamma = (uu * wv - uv * wu) / denominator;
    final alpha = 1 - beta - gamma;
    final from = attributes!;
    final at = t * 3 * attributeSize;
    final out = Float64List(attributeSize);
    for (var i = 0; i < attributeSize; i++) {
      out[i] =
          alpha * from[at + i] +
          beta * from[at + attributeSize + i] +
          gamma * from[at + 2 * attributeSize + i];
    }
    return out;
  }

  /// The attributes any live corner at [v] carries.
  Float64List? _attributesAt(int v) {
    if (attributes == null) return null;
    for (final t in vertTris[v]) {
      if (alive[t] == 0) continue;
      for (var k = 0; k < 3; k++) {
        if (tri[t * 3 + k] == v) return _attributesOf(t, k);
      }
    }
    return null;
  }

  /// The attributes at [v] nearest to the middle of two corners of [triangle],
  /// over every chart that meets there.
  Float64List? _attributesClosestTo(int v, int triangle, int a, int b) {
    final from = attributes!;
    final atA = (triangle * 3 + a) * attributeSize;
    final atB = (triangle * 3 + b) * attributeSize;
    var best = -1;
    var bestDistance = double.infinity;
    for (final t in vertTris[v]) {
      // Not the face being re-pointed: it still carries the dying vertex's
      // attributes, so it would answer with the very values being replaced.
      if (t == triangle || alive[t] == 0) continue;
      for (var k = 0; k < 3; k++) {
        if (tri[t * 3 + k] != v) continue;
        final corner = t * 3 + k;
        var distance = 0.0;
        for (var i = 0; i < attributeSize; i++) {
          final d =
              from[corner * attributeSize + i] -
              (from[atA + i] + from[atB + i]) / 2;
          distance += d * d;
        }
        if (distance < bestDistance) {
          bestDistance = distance;
          best = corner;
        }
      }
    }
    return best < 0 ? null : _attributesOf(best ~/ 3, best % 3);
  }

  /// The attributes at [keep] as the triangles around [die] see it.
  Float64List? _keptAttributes(int keep, int die) {
    if (attributes == null) return null;
    for (final t in vertTris[die]) {
      if (alive[t] == 0) continue;
      for (var k = 0; k < 3; k++) {
        if (tri[t * 3 + k] == keep) return _attributesOf(t, k);
      }
    }
    // The two vertices share no triangle, so the keeper's own are as good as it
    // gets.
    return _attributesAt(keep);
  }

  /// The link condition: `u` and `v` may be merged only when every vertex
  /// adjacent to both of them is part of a triangle containing both. Break it
  /// and the contraction welds two sheets that only looked adjacent, which
  /// shows up later as a hole or a normal pointing into the model.
  bool _linkCondition(int u, int v) {
    var shared = 0;
    for (final n in vertNbr[u]) {
      if (vertNbr[v].contains(n)) shared++;
    }
    var both = 0;
    for (final t in vertTris[u]) {
      if (alive[t] == 0) continue;
      final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
      if (a == v || b == v || c == v) both++;
    }
    return shared == both;
  }

  /// Whether the contraction would leave an edge with three or more triangles
  /// on it. The link condition catches this for edges, but two vertices that
  /// share no edge share no neighbors either.
  bool _wouldFold(int keep, int die) {
    final around = <int, int>{};
    for (final set in [vertTris[keep], vertTris[die]]) {
      for (final t in set) {
        if (alive[t] == 0) continue;
        final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
        final hasKeep = a == keep || b == keep || c == keep;
        final hasDie = a == die || b == die || c == die;
        if (hasKeep && hasDie) continue; // this one folds away
        for (var k = 0; k < 3; k++) {
          var v = tri[t * 3 + k];
          if (v == die) v = keep;
          if (v == keep) continue;
          final count = (around[v] ?? 0) + 1;
          around[v] = count;
          if (count > 2) return true;
        }
      }
    }
    return false;
  }

  /// -1 when [rejectFlips] is set and a face touching either end of the edge
  /// would turn inside out or become a sliver, else the largest distance a
  /// face's turn moves its surface.
  double _deviation(_Candidate c, {required bool rejectFlips}) {
    var worst = 0.0;
    for (final set in [vertTris[c.die], vertTris[c.keep]]) {
      for (final t in set) {
        if (alive[t] == 0) continue;
        final a = tri[t * 3], b = tri[t * 3 + 1], cc = tri[t * 3 + 2];
        final hasKeep = a == c.keep || b == c.keep || cc == c.keep;
        final hasDie = a == c.die || b == c.die || cc == c.die;
        if (hasKeep && hasDie) continue; // folds away; nothing left to shade
        final turned = _turn(t, c);
        if (turned < 0) {
          if (rejectFlips) return -1;
          continue;
        }
        if (turned > worst) worst = turned;
      }
    }
    return worst;
  }

  /// How far triangle [t]'s surface appears to move because its normal turns,
  /// or -1 when it turns past a right angle.
  double _turn(int t, _Candidate c) {
    final ax = _nx(t, 0, c), ay = _nx(t, 1, c), az = _nx(t, 2, c);
    final bx = _nx(t, 3, c), by = _nx(t, 4, c), bz = _nx(t, 5, c);
    final cx = _nx(t, 6, c), cy = _nx(t, 7, c), cz = _nx(t, 8, c);
    final ux = bx - ax, uy = by - ay, uz = bz - az;
    final vx = cx - ax, vy = cy - ay, vz = cz - az;
    final nnx = uy * vz - uz * vy;
    final nny = uz * vx - ux * vz;
    final nnz = ux * vy - uy * vx;
    final newLength = math.sqrt(nnx * nnx + nny * nny + nnz * nnz);
    if (newLength < 1e-14) return -1; // a sliver
    final ox = _faceNormalX(t), oy = _faceNormalY(t), oz = _faceNormalZ(t);
    final oldLength = math.sqrt(ox * ox + oy * oy + oz * oz);
    if (oldLength < 1e-14) return 0;
    final cosine = (nnx * ox + nny * oy + nnz * oz) / (newLength * oldLength);
    if (cosine <= 0) return -1;
    // The sine of the turn, times the face's own size.
    final sine = math.sqrt((1 - cosine * cosine).clamp(0.0, 1.0));
    return sine * math.sqrt(newLength * 0.5);
  }

  /// Component [slot], 0 to 8 for three vertices of x, y, z, of triangle [t] as
  /// it would be after the collapse [c].
  double _nx(int t, int slot, _Candidate c) {
    final corner = slot ~/ 3;
    final axis = slot % 3;
    final v = tri[t * 3 + corner];
    if (v == c.die || v == c.keep) {
      return axis == 0 ? c.x : (axis == 1 ? c.y : c.z);
    }
    return pos[v * 3 + axis];
  }

  double _faceNormalX(int t) => _faceNormal(t, 0);
  double _faceNormalY(int t) => _faceNormal(t, 1);
  double _faceNormalZ(int t) => _faceNormal(t, 2);

  double _faceNormal(int t, int axis) {
    final a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
    final ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    final ux = pos[b * 3] - ax,
        uy = pos[b * 3 + 1] - ay,
        uz = pos[b * 3 + 2] - az;
    final vx = pos[c * 3] - ax,
        vy = pos[c * 3 + 1] - ay,
        vz = pos[c * 3 + 2] - az;
    switch (axis) {
      case 0:
        return uy * vz - uz * vy;
      case 1:
        return uz * vx - ux * vz;
      default:
        return ux * vy - uy * vx;
    }
  }

  // --- Output ----------------------------------------------------------------

  SimplifiedMesh _compact() {
    final remap = Int32List(vertexCount)..fillRange(0, vertexCount, -1);
    final outIndices = Uint32List(_live * 3);
    final from = attributes;
    final size = 3 * attributeSize;
    final outAttributes = Float32List(from == null ? 0 : _live * size);
    var at = 0;
    var kept = 0;
    for (var t = 0; t < triangleCount; t++) {
      if (alive[t] == 0) continue;
      if (from != null) {
        final to = at ~/ 3 * size;
        outAttributes.setRange(to, to + size, from, t * size);
      }
      for (var k = 0; k < 3; k++) {
        final v = tri[t * 3 + k];
        var to = remap[v];
        if (to < 0) {
          to = kept++;
          remap[v] = to;
        }
        outIndices[at++] = to;
      }
    }
    final outPositions = Float32List(kept * 3);
    for (var v = 0; v < vertexCount; v++) {
      final to = remap[v];
      if (to < 0) continue;
      outPositions[to * 3] = pos[v * 3];
      outPositions[to * 3 + 1] = pos[v * 3 + 1];
      outPositions[to * 3 + 2] = pos[v * 3 + 2];
    }
    return (
      positions: outPositions,
      indices: outIndices,
      cornerAttributes: outAttributes,
      error: _worst,
    );
  }

  // A binary heap of candidate collapses. A collapse leaves its neighbors'
  // costs stale, so each entry carries the versions of its two vertices and is
  // costed again when it comes up with old ones.

  void _push(_Candidate c) {
    _heap.add(c);
    var i = _heap.length - 1;
    while (i > 0) {
      final parent = (i - 1) >> 1;
      if (_heap[parent].priority <= _heap[i].priority) break;
      final tmp = _heap[parent];
      _heap[parent] = _heap[i];
      _heap[i] = tmp;
      i = parent;
    }
  }

  _Candidate _pop() {
    final top = _heap.first;
    final last = _heap.removeLast();
    if (_heap.isNotEmpty) {
      _heap[0] = last;
      var i = 0;
      while (true) {
        final l = i * 2 + 1, r = l + 1;
        var best = i;
        if (l < _heap.length && _heap[l].priority < _heap[best].priority) {
          best = l;
        }
        if (r < _heap.length && _heap[r].priority < _heap[best].priority) {
          best = r;
        }
        if (best == i) break;
        final tmp = _heap[best];
        _heap[best] = _heap[i];
        _heap[i] = tmp;
        i = best;
      }
    }
    return top;
  }
}

class _Candidate {
  const _Candidate({
    required this.u,
    required this.v,
    required this.keep,
    required this.die,
    required this.x,
    required this.y,
    required this.z,
    required this.cost,
    required this.priority,
    required this.stamp,
  });

  final int u;
  final int v;
  final int keep;
  final int die;
  final double x;
  final double y;
  final double z;
  final double cost;

  /// The order collapses are taken in: [cost] plus the [_shapePenalty].
  final double priority;
  final int stamp;
}
