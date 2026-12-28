import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:scene3d/src/render/gi_piece_tree.dart';
import 'package:vector_math/vector_math.dart';

/// Triangles strewn over a flat building, as a mesh merged by material is.
Float32List _strewn(math.Random random, int triangles) {
  final out = Float32List(triangles * 9);
  for (var t = 0; t < triangles; t++) {
    final middle = Vector3(
      random.nextDouble() * 80,
      random.nextDouble() * 60,
      random.nextDouble() * 12,
    );
    for (var k = 0; k < 3; k++) {
      out.setAll(
        t * 9 + k * 3,
        (middle + (Vector3.random(random) - Vector3.all(0.5)) * 4.0).storage,
      );
    }
  }
  return out;
}

bool _meets(Float32List nodes, int node, Vector3 o, Vector3 inverse) {
  var enter = 0.0, exit = 1e30;
  for (var axis = 0; axis < 3; axis++) {
    final a = (nodes[node * 8 + axis] - o[axis]) * inverse[axis];
    final b = (nodes[node * 8 + 4 + axis] - o[axis]) * inverse[axis];
    enter = math.max(enter, math.min(a, b));
    exit = math.min(exit, math.max(a, b));
  }
  return enter <= exit;
}

/// Visits the leaves of [nodes] below [root] whose boxes the ray meets, as the
/// shader does.
void _walk(
  Float32List nodes,
  int root,
  Vector3 o,
  Vector3 d,
  void Function(int first, int count) leaf,
) {
  final inverse = Vector3(1 / d.x, 1 / d.y, 1 / d.z);
  final end = nodes[root * 8 + 3].toInt();
  for (var node = root; node != end;) {
    if (_meets(nodes, node, o, inverse)) {
      final packed = nodes[node * 8 + 7].toInt();
      if (packed < 0) {
        node++;
        continue;
      }
      leaf(packed ~/ 8, packed % 8);
    }
    node = nodes[node * 8 + 3].toInt();
  }
}

double _hit(Float32List triangles, int t, Vector3 o, Vector3 d) {
  Vector3 at(int i) => Vector3.array(triangles, t * kGiTriangleStride + i);
  final e1 = at(4), e2 = at(8);
  final p = d.cross(e2);
  final det = e1.dot(p);
  if (det.abs() < 1e-12) return double.infinity;
  final s = o - at(0);
  final u = s.dot(p) / det;
  final q = s.cross(e1);
  final v = d.dot(q) / det;
  if (u < 0 || v < 0 || u + v > 1) return double.infinity;
  final far = e2.dot(q) / det;
  return far > 1e-5 ? far : double.infinity;
}

void main() {
  final random = math.Random(11);
  final meshes = [
    for (final triangles in [900, 1, 400, 40])
      buildGiBlas(GiBlasInput(positions: _strewn(random, triangles))),
  ];
  final worlds = [
    Matrix4.identity(),
    Matrix4.translationValues(5, -8, 2),
    Matrix4.rotationZ(0.7)..scaleByDouble(-1.5, 1.2, 1, 1),
    Matrix4.translationValues(-20, 10, 0)..rotateX(0.4),
  ];
  final pieces = [
    for (final (i, mesh) in meshes.indexed)
      GiPieces.cut(mesh.nodes, worlds[i], size: 8),
  ];

  test('pieces cover every triangle of a mesh once', () {
    expect(pieces.first.length, greaterThan(20));
    expect(pieces[1].length, 1);
    for (final (i, mesh) in meshes.indexed) {
      final seen = <int>[];
      for (final root in pieces[i].roots) {
        final end = mesh.nodes[root * 8 + 3].toInt();
        final last = end < 0 ? mesh.nodeCount : end;
        for (var node = root; node < last; node++) {
          final packed = mesh.nodes[node * 8 + 7].toInt();
          if (packed < 0) continue;
          seen.addAll([for (var k = 0; k < packed % 8; k++) packed ~/ 8 + k]);
        }
      }
      expect(seen..sort(), [for (var t = 0; t < mesh.triangleCount; t++) t]);
    }
  });

  test('a ray finds the same hits through pieces as through whole meshes', () {
    final tree = GiPieceTree(pieces);
    final owners = List.filled(tree.length, (0, 0));
    for (final (i, piece) in pieces.indexed) {
      for (var p = 0; p < piece.length; p++) {
        owners[tree.slotOf(i, p)] = (i, p);
      }
    }
    for (final removed in [null, 2]) {
      if (removed != null) tree.remove(removed);
      var hits = 0;
      for (var r = 0; r < 1200; r++) {
        final o = Vector3.random(random)..multiply(Vector3(80, 60, 14));
        final d = (Vector3.random(random) - Vector3.all(0.5)).normalized();
        double through(int mesh, int root) {
          final toObject = Matrix4.inverted(worlds[mesh]);
          final from = toObject.transformed3(o), way = toObject.rotated3(d);
          var best = double.infinity;
          _walk(meshes[mesh].nodes, root, from, way, (first, count) {
            for (var t = first; t < first + count; t++) {
              best = math.min(best, _hit(meshes[mesh].triangles, t, from, way));
            }
          });
          return best;
        }

        var whole = double.infinity;
        for (var i = 0; i < meshes.length; i++) {
          if (i != removed) whole = math.min(whole, through(i, 0));
        }
        var cut = double.infinity;
        _walk(tree.tree.nodes, 0, o, d, (first, count) {
          expect(count, 1);
          final (mesh, piece) = owners[first];
          expect(mesh, isNot(removed));
          cut = math.min(cut, through(mesh, pieces[mesh].roots[piece]));
        });
        expect(cut, whole);
        if (whole.isFinite) hits++;
      }
      expect(hits, greaterThan(100));
    }
  });
}
