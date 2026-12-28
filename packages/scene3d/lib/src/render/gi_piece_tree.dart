import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:vector_math/vector_math.dart';

/// The subtrees that a mesh is cut into, and their world-space boxes.
///
/// Meshes merged by material span a whole building, so their boxes all overlap
/// and a ray has to enter every one of them. The boxes of their subtrees are
/// compact, and sort well under one tree (partial re-braiding, Benthin et al.
/// 2017).
class GiPieces {
  GiPieces._(this.roots, this.boxes);

  /// Cuts the bottom level [nodes], placed at [world], until each piece is at
  /// most [size] across or has at most [minNodes] nodes.
  factory GiPieces.cut(
    Float32List nodes,
    Matrix4 world, {
    double size = 12.0,
    int minNodes = 24,
  }) {
    const stride = kGiBvhNodeStride;
    final count = nodes.length ~/ stride;
    final m = world.storage;
    final roots = <int>[];
    final boxes = <double>[];
    final box = Float64List(6);
    final open = [0];
    while (open.isNotEmpty) {
      final node = open.removeLast();
      final at = node * stride;
      var extent = 0.0;
      for (var row = 0; row < 3; row++) {
        var middle = m[12 + row], half = 0.0;
        for (var axis = 0; axis < 3; axis++) {
          final low = nodes[at + axis], high = nodes[at + 4 + axis];
          final scale = m[axis * 4 + row];
          middle += scale * (low + high) * 0.5;
          half += scale.abs() * (high - low) * 0.5;
        }
        box[row] = middle - half;
        box[3 + row] = middle + half;
        extent = math.max(extent, 2.0 * half);
      }
      final miss = nodes[at + 3].toInt();
      final end = miss < 0 ? count : miss;
      if (nodes[at + 7] < 0 && extent > size && end - node > minNodes) {
        final left = node + 1;
        // A left child is followed by its sibling.
        open
          ..add(nodes[left * stride + 3].toInt())
          ..add(left);
        continue;
      }
      roots.add(node);
      boxes.addAll(box);
    }
    return GiPieces._(Int32List.fromList(roots), Float32List.fromList(boxes));
  }

  /// The node each piece starts at, the mesh's own first.
  final Int32List roots;

  /// Six floats per piece, `min.xyz, max.xyz`.
  final Float32List boxes;

  int get length => roots.length;
}

/// One tree over the pieces of many meshes, from which meshes can be taken out
/// without sorting the rest again.
class GiPieceTree {
  factory GiPieceTree(List<GiPieces> meshes) =>
      GiPieceTree.sorted(meshes, sort(boxesOf(meshes)));

  /// Over [meshes], with [tree] from [sort] of their [boxesOf].
  factory GiPieceTree.sorted(List<GiPieces> meshes, GiBvhNodes tree) {
    final firsts = Int32List(meshes.length + 1);
    for (var i = 0; i < meshes.length; i++) {
      firsts[i + 1] = firsts[i] + meshes[i].length;
    }
    final leaves = Int32List(firsts.last);
    final slots = Int32List(firsts.last);
    for (var node = 0; node < tree.nodeCount; node++) {
      final leaf = tree.nodes[node * kGiBvhNodeStride + 7];
      if (leaf < 0) continue;
      final slot = leaf.toInt() ~/ 8;
      leaves[tree.order[slot]] = node;
      slots[tree.order[slot]] = slot;
    }
    return GiPieceTree._(tree, firsts, leaves, slots);
  }

  /// The boxes of every piece of [meshes], one after another.
  static Float32List boxesOf(List<GiPieces> meshes) {
    var count = 0;
    for (final mesh in meshes) {
      count += mesh.boxes.length;
    }
    final boxes = Float32List(count);
    var at = 0;
    for (final mesh in meshes) {
      boxes.setAll(at, mesh.boxes);
      at += mesh.boxes.length;
    }
    return boxes;
  }

  /// Sorts [boxes] into a tree with a piece in each leaf. This is most of the
  /// work, and can run on another isolate.
  static GiBvhNodes sort(Float32List boxes) =>
      GiBvhNodes.build(boxes, maxLeaf: 1);

  GiPieceTree._(this.tree, this._firsts, this._leaves, this._slots);

  final GiBvhNodes tree;
  final Int32List _firsts;
  final Int32List _leaves;
  final Int32List _slots;

  /// Pieces, those of removed meshes included.
  int get length => _slots.length;

  /// Where piece [piece] of mesh [mesh] is in leaf order.
  int slotOf(int mesh, int piece) => _slots[_firsts[mesh] + piece];

  /// Takes [mesh] out: no ray meets its leaves any more.
  void remove(int mesh) {
    for (var i = _firsts[mesh]; i < _firsts[mesh + 1]; i++) {
      final at = _leaves[i] * kGiBvhNodeStride;
      // A point far off, on no ray that starts in the scene.
      for (final (axis, far) in const [(0, 1e18), (1, 2.3e18), (2, -3.1e18)]) {
        tree.nodes[at + axis] = far;
        tree.nodes[at + 4 + axis] = far;
      }
    }
  }
}
