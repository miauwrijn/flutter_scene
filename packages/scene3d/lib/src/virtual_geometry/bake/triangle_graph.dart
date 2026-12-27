import 'dart:typed_data';

/// Which triangles share which edges.
///
/// An edge with one triangle is an open boundary, and one with three or more is
/// non-manifold.
class TriangleGraph {
  TriangleGraph._({
    required this.triangleCount,
    required this.triEdges,
    required this.edgeA,
    required this.edgeB,
    required this.edgeTri0,
    required this.edgeTri1,
    required this.edgeFlags,
    required this.edgeUserStart,
    required this.edgeUsers,
  });

  /// Builds the graph of [indices] (three per triangle, vertices welded).
  factory TriangleGraph.of(Uint32List indices, int vertexCount) {
    final triangleCount = indices.length ~/ 3;
    final slots = triangleCount * 3;
    final triEdges = Uint32List(slots);
    final edgeA = Uint32List(slots);
    final edgeB = Uint32List(slots);
    final edgeTri0 = Int32List(slots)..fillRange(0, slots, -1);
    final edgeTri1 = Int32List(slots)..fillRange(0, slots, -1);
    final edgeFlags = Uint8List(slots);

    var capacity = 16;
    while (capacity < slots * 2) {
      capacity <<= 1;
    }
    final table = Uint32List(capacity); // edge id + 1, 0 = empty
    final mask = capacity - 1;
    var edgeCount = 0;

    for (var t = 0; t < triangleCount; t++) {
      for (var k = 0; k < 3; k++) {
        final v0 = indices[t * 3 + k];
        final v1 = indices[t * 3 + (k + 1) % 3];
        final a = v0 < v1 ? v0 : v1;
        final b = v0 < v1 ? v1 : v0;

        var h = 0x811c9dc5;
        h = (h ^ a) * 0x01000193 & 0x3fffffff;
        h = (h ^ b) * 0x01000193 & 0x3fffffff;
        var slot = h & mask;
        var edge = -1;
        while (true) {
          final entry = table[slot];
          if (entry == 0) break;
          final e = entry - 1;
          if (edgeA[e] == a && edgeB[e] == b) {
            edge = e;
            break;
          }
          slot = (slot + 1) & mask;
        }
        if (edge < 0) {
          edge = edgeCount++;
          edgeA[edge] = a;
          edgeB[edge] = b;
          table[slot] = edge + 1;
        }
        if (edgeTri0[edge] < 0) {
          edgeTri0[edge] = t;
        } else if (edgeTri1[edge] < 0) {
          edgeTri1[edge] = t;
        } else {
          edgeFlags[edge] = 1; // a third user: non-manifold, locked
        }
        triEdges[t * 3 + k] = edge;
      }
    }

    // Every user of every edge, not just the first two: whether an edge may be
    // simplified depends on all of them being in one group.
    final userStart = Uint32List(edgeCount + 1);
    for (var i = 0; i < triangleCount * 3; i++) {
      userStart[triEdges[i] + 1]++;
    }
    for (var e = 0; e < edgeCount; e++) {
      userStart[e + 1] += userStart[e];
    }
    final cursor = Uint32List(edgeCount)..setRange(0, edgeCount, userStart);
    final users = Uint32List(triangleCount * 3);
    for (var t = 0; t < triangleCount; t++) {
      for (var k = 0; k < 3; k++) {
        users[cursor[triEdges[t * 3 + k]]++] = t;
      }
    }

    return TriangleGraph._(
      triangleCount: triangleCount,
      triEdges: triEdges,
      edgeA: Uint32List.sublistView(edgeA, 0, edgeCount),
      edgeB: Uint32List.sublistView(edgeB, 0, edgeCount),
      edgeTri0: Int32List.sublistView(edgeTri0, 0, edgeCount),
      edgeTri1: Int32List.sublistView(edgeTri1, 0, edgeCount),
      edgeFlags: Uint8List.sublistView(edgeFlags, 0, edgeCount),
      edgeUserStart: userStart,
      edgeUsers: users,
    );
  }

  final int triangleCount;

  /// Three per triangle: the edge id of corner `k`, the edge from vertex `k`
  /// to vertex `k + 1`.
  final Uint32List triEdges;

  /// Per edge: its two vertices, `edgeA < edgeB`.
  final Uint32List edgeA;
  final Uint32List edgeB;

  /// Per edge: the (up to two) triangles using it; -1 for absent.
  final Int32List edgeTri0;
  final Int32List edgeTri1;

  /// Per edge: 1 when a third triangle wanted it.
  final Uint8List edgeFlags;

  /// Every triangle on every edge, as CSR: edge `e`'s users are
  /// `edgeUsers[edgeUserStart[e] .. edgeUserStart[e + 1])`.
  final Uint32List edgeUserStart;
  final Uint32List edgeUsers;

  int get edgeCount => edgeA.length;

  bool isOpen(int edge) => edgeTri1[edge] < 0;

  bool isNonManifold(int edge) => edgeFlags[edge] != 0;

  /// Whether the partitioner should ignore [edge], which has one side or more
  /// than two. The simplifier locks by group instead (see [isInterior]).
  bool isLocked(int edge) => isOpen(edge) || isNonManifold(edge);

  /// Whether every triangle on [edge] is inside the group, so that the
  /// simplifier may move its vertices.
  bool isInterior(int edge, Int32List groupOfTriangle, int group) {
    for (var i = edgeUserStart[edge]; i < edgeUserStart[edge + 1]; i++) {
      if (groupOfTriangle[edgeUsers[i]] != group) return false;
    }
    return true;
  }

  /// The triangle on the far side of [edge] from [triangle], or -1.
  int across(int edge, int triangle) {
    if (isNonManifold(edge)) return -1;
    final t0 = edgeTri0[edge];
    return t0 == triangle ? edgeTri1[edge] : t0;
  }
}
