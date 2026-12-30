import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/off_heap.dart';

/// Floats per BVH node: `min.xyz, miss, max.xyz, leaf`.
///
/// Nodes are stored in depth-first preorder, so a hit inner node continues to
/// the next node (its first child) and anything else jumps to its miss link,
/// the first node after its subtree. `miss` is -1 past the last subtree and
/// `leaf` is -1 for an inner node or `first * 8 + count` for a leaf over
/// primitives `[first, first + count)` of the build order. Indices are local
/// to one tree, so trees can be packed into a shared buffer at any offset.
const int kGiBvhNodeStride = 8;

/// The most primitives one leaf holds. The leaf encoding allows up to 7.
const int kGiBvhMaxLeaf = 4;

/// Floats per BLAS triangle:
/// `v0.xyz, uv0.x, e1.xyz, uv0.y, e2.xyz, 0, uv1.xy, uv2.xy`, the edges from
/// `v0` the intersection test reads and the corner texture coordinates the
/// hit's material lookup interpolates.
const int kGiTriangleStride = 16;

/// A BVH over axis-aligned boxes, flattened into the threaded layout the GI
/// trace walks without a stack.
class GiBvhNodes {
  GiBvhNodes._(this.nodes, this.order, this.nodeCount, this.depths);

  /// [kGiBvhNodeStride] floats per node.
  final Float32List nodes;

  /// The input primitive at each leaf position, so leaves address
  /// `order[first]` through `order[first + count - 1]`.
  final Int32List order;

  final int nodeCount;

  /// Each node's depth below the root.
  final Int32List depths;

  /// A tree that [GiBvhNodes.build] made before, from its [nodes] and [order].
  factory GiBvhNodes.fromStored(
    Float32List nodes,
    Int32List order,
    int nodeCount,
  ) {
    // In preorder a node's subtree ends at its miss link, so the open subtrees
    // around a node are its ancestors.
    final depths = Int32List(nodeCount);
    final ends = <int>[];
    for (var n = 0; n < nodeCount; n++) {
      while (ends.isNotEmpty && ends.last <= n) {
        ends.removeLast();
      }
      depths[n] = ends.length;
      final miss = nodes[n * kGiBvhNodeStride + 3];
      ends.add(miss < 0 ? nodeCount : miss.toInt());
    }
    return GiBvhNodes._(nodes, order, nodeCount, depths);
  }

  /// Builds over [input], 6 floats (`min.xyz, max.xyz`) per primitive.
  ///
  /// Splits by binned surface area heuristic on the longest centroid axis,
  /// falling back to the median when every centroid shares a bin.
  factory GiBvhNodes.build(Float32List input, {int maxLeaf = kGiBvhMaxLeaf}) {
    assert(maxLeaf >= 1 && maxLeaf <= 7);
    final count = input.length ~/ 6;
    // A list made here, since the build reads it over and over: of one that may
    // be a view or outside the heap, every number read becomes an object.
    final boxes = Float32List(count * 6)..setRange(0, count * 6, input);
    final centroids = Float32List(count * 3);
    for (var p = 0; p < count; p++) {
      for (var axis = 0; axis < 3; axis++) {
        centroids[p * 3 + axis] =
            (boxes[p * 6 + axis] + boxes[p * 6 + 3 + axis]) * 0.5;
      }
    }
    final order = Int32List(count);
    for (var i = 0; i < count; i++) {
      order[i] = i;
    }
    final builder = _Builder(centroids, boxes, order, maxLeaf);
    if (count > 0) builder.split(0, count, 0);

    final nodeCount = builder.nodes.length ~/ kGiBvhNodeStride;
    final nodes = builder.nodes.take();
    // A subtree's preorder span ends where its miss link points.
    for (var n = 0; n < nodeCount; n++) {
      final end = builder.subtreeEnds[n];
      nodes[n * kGiBvhNodeStride + 3] = end >= nodeCount
          ? -1.0
          : end.toDouble();
    }
    return GiBvhNodes._(
      nodes,
      order,
      nodeCount,
      Int32List.fromList(builder.depths),
    );
  }
}

/// Joins [trees] under one top tree over their root boxes, without sorting
/// their contents again. Leaves of tree `t` address the primitives from
/// `primitiveBases[t]` on. No tree may be empty.
///
/// The nodes are written to [room], if given, until its next use.
({Float32List nodes, Int32List primitiveBases}) joinGiBvhs(
  List<GiBvhNodes> trees, {
  GiFloatRoom? room,
}) {
  const stride = kGiBvhNodeStride;
  final boxes = Float32List(trees.length * 6);
  for (var t = 0; t < trees.length; t++) {
    final root = trees[t].nodes;
    for (var axis = 0; axis < 3; axis++) {
      boxes[t * 6 + axis] = root[axis];
      boxes[t * 6 + 3 + axis] = root[4 + axis];
    }
  }
  final top = GiBvhNodes.build(boxes, maxLeaf: 1);

  // A top leaf gives way to its whole tree, which moves every node after it.
  GiBvhNodes? treeAt(int node) {
    final leaf = top.nodes[node * stride + 7];
    return leaf < 0 ? null : trees[top.order[leaf.toInt() ~/ 8]];
  }

  final starts = Int32List(top.nodeCount + 1);
  for (var n = 0; n < top.nodeCount; n++) {
    starts[n + 1] = starts[n] + (treeAt(n)?.nodeCount ?? 1);
  }
  final length = starts[top.nodeCount] * stride;
  final nodes = (room ?? GiFloatRoom()).atLeast(length);
  final primitiveBases = Int32List(trees.length);
  var primitiveBase = 0;
  for (var n = 0; n < top.nodeCount; n++) {
    final miss = top.nodes[n * stride + 3];
    final next = miss < 0 ? -1.0 : starts[miss.toInt()].toDouble();
    final tree = treeAt(n);
    final base = starts[n];
    if (tree == null) {
      nodes.setRange(base * stride, (base + 1) * stride, top.nodes, n * stride);
      nodes[base * stride + 3] = next;
      continue;
    }
    nodes.setAll(base * stride, tree.nodes);
    for (var i = 0; i < tree.nodeCount; i++) {
      final at = (base + i) * stride;
      nodes[at + 3] = nodes[at + 3] < 0 ? next : nodes[at + 3] + base;
      if (nodes[at + 7] >= 0) nodes[at + 7] += primitiveBase * 8;
    }
    final index = top.order[top.nodes[n * stride + 7].toInt() ~/ 8];
    primitiveBases[index] = primitiveBase;
    primitiveBase += tree.order.length;
  }
  return (
    nodes: nodes.length == length
        ? nodes
        : Float32List.sublistView(nodes, 0, length),
    primitiveBases: primitiveBases,
  );
}

/// A list that is filled again and again. The Dart heap has to be marked for
/// every byte that is asked of it, so a new long list holds a frame up by far
/// more than filling it takes.
class GiFloatRoom {
  Float32List _floats = Float32List(0);

  /// A list of [length] or longer, with whatever it held before.
  Float32List atLeast(int length) {
    if (_floats.length < length) {
      _floats = Float32List(_floats.isEmpty ? length : length + length ~/ 4);
    }
    return _floats;
  }
}

/// The input to [buildGiBlas], sendable to an isolate.
class GiBlasInput {
  const GiBlasInput({required this.positions, this.uvs, this.indices});

  /// Object-space vertex positions, three floats each.
  final Float32List positions;

  /// Texture coordinates, two floats each, or null for all zero.
  final Float32List? uvs;

  /// Triangle list indices, or null for a non-indexed mesh.
  final Int32List? indices;

  int get triangleCount => (indices?.length ?? positions.length ~/ 3) ~/ 3;
}

/// A bottom-level BVH over one mesh's triangles in object space.
class GiBlas {
  GiBlas._({
    required this.nodes,
    required this.triangles,
    required this.corners,
    required this.nodeCount,
    required this.triangleCount,
    required this.refitOrder,
    required this.levelStarts,
  });

  /// [kGiBvhNodeStride] floats per node, leaves addressing [triangles].
  final Float32List nodes;

  /// [kGiTriangleStride] floats per triangle, in leaf order.
  final Float32List triangles;

  /// Each triangle's three vertex indices, in leaf order, for rebuilding the
  /// triangles from deformed vertices.
  final Int32List corners;

  final int nodeCount;
  final int triangleCount;

  /// Node indices grouped by depth, deepest group first, so a refit can
  /// update one group per dispatch with every child already current.
  final Int32List refitOrder;

  /// Where each depth group starts in [refitOrder], plus a final entry equal
  /// to its length.
  final Int32List levelStarts;

  /// This tree with its large arrays outside the Dart heap, for the isolate that
  /// keeps it.
  GiBlas offHeap() => GiBlas._(
    nodes: float32OffHeap(nodes),
    triangles: float32OffHeap(triangles),
    corners: int32OffHeap(corners),
    nodeCount: nodeCount,
    triangleCount: triangleCount,
    refitOrder: int32OffHeap(refitOrder),
    levelStarts: levelStarts,
  );
}

/// Sorts the triangles of [input] into a tree, which is most of building a
/// bottom level.
GiBvhNodes sortGiTriangles(GiBlasInput input) {
  final positions = input.positions;
  final indices = input.indices;
  final count = input.triangleCount;
  int corner(int t, int k) => indices == null ? t * 3 + k : indices[t * 3 + k];

  final boxes = Float32List(count * 6);
  for (var t = 0; t < count; t++) {
    final a = corner(t, 0) * 3;
    final b = corner(t, 1) * 3;
    final c = corner(t, 2) * 3;
    for (var axis = 0; axis < 3; axis++) {
      final x = positions[a + axis];
      final y = positions[b + axis];
      final z = positions[c + axis];
      boxes[t * 6 + axis] = math.min(x, math.min(y, z));
      boxes[t * 6 + 3 + axis] = math.max(x, math.max(y, z));
    }
  }
  return GiBvhNodes.build(boxes);
}

/// Builds the BLAS for [input], over [tree] when its triangles are sorted
/// already. Top level so `compute` can run it on another isolate.
GiBlas buildGiBlas(GiBlasInput input, {GiBvhNodes? tree}) {
  tree ??= sortGiTriangles(input);
  final positions = input.positions;
  final uvs = input.uvs;
  final indices = input.indices;
  final count = input.triangleCount;
  int corner(int t, int k) => indices == null ? t * 3 + k : indices[t * 3 + k];

  final triangles = Float32List(count * kGiTriangleStride);
  final corners = Int32List(count * 3);
  for (var i = 0; i < count; i++) {
    final t = tree.order[i];
    final out = i * kGiTriangleStride;
    final v = [corner(t, 0), corner(t, 1), corner(t, 2)];
    corners
      ..[i * 3] = v[0]
      ..[i * 3 + 1] = v[1]
      ..[i * 3 + 2] = v[2];
    for (var axis = 0; axis < 3; axis++) {
      final v0 = positions[v[0] * 3 + axis];
      triangles[out + axis] = v0;
      triangles[out + 4 + axis] = positions[v[1] * 3 + axis] - v0;
      triangles[out + 8 + axis] = positions[v[2] * 3 + axis] - v0;
    }
    if (uvs != null) {
      triangles
        ..[out + 3] = uvs[v[0] * 2]
        ..[out + 7] = uvs[v[0] * 2 + 1]
        ..[out + 12] = uvs[v[1] * 2]
        ..[out + 13] = uvs[v[1] * 2 + 1]
        ..[out + 14] = uvs[v[2] * 2]
        ..[out + 15] = uvs[v[2] * 2 + 1];
    }
  }

  // Group nodes by depth, deepest first.
  var maxDepth = 0;
  for (final d in tree.depths) {
    maxDepth = math.max(maxDepth, d);
  }
  final levelCounts = Int32List(maxDepth + 1);
  for (final d in tree.depths) {
    levelCounts[d]++;
  }
  final levelStarts = Int32List(maxDepth + 2);
  for (var group = 0; group <= maxDepth; group++) {
    levelStarts[group + 1] = levelStarts[group] + levelCounts[maxDepth - group];
  }
  final fill = Int32List.fromList(levelStarts.sublist(0, maxDepth + 1));
  final refitOrder = Int32List(tree.nodeCount);
  for (var n = 0; n < tree.nodeCount; n++) {
    final group = maxDepth - tree.depths[n];
    refitOrder[fill[group]++] = n;
  }

  return GiBlas._(
    nodes: tree.nodes,
    triangles: triangles,
    corners: corners,
    nodeCount: tree.nodeCount,
    triangleCount: count,
    refitOrder: refitOrder,
    levelStarts: levelStarts,
  );
}

// The nodes of a tree while it is built.
class _FloatRows {
  Float32List _rows = Float32List(64 * kGiBvhNodeStride);
  int length = 0;

  /// Adds an inner node with [box], `min.xyz, max.xyz`.
  void add(Float64List box) {
    if (length == _rows.length) {
      _rows = Float32List(length * 2)..setRange(0, length, _rows);
    }
    final rows = _rows, at = length;
    for (var axis = 0; axis < 3; axis++) {
      rows[at + axis] = box[axis];
      rows[at + 4 + axis] = box[3 + axis];
    }
    rows[at + 7] = -1.0;
    length += kGiBvhNodeStride;
  }

  void setLeaf(int node, int leaf) =>
      _rows[node * kGiBvhNodeStride + 7] = leaf.toDouble();

  Float32List take() => Float32List(length)..setRange(0, length, _rows);
}

class _Builder {
  _Builder(this.centroids, this.boxes, this.order, this.maxLeaf);

  final Float32List centroids;
  final Float32List boxes;
  final Int32List order;
  final int maxLeaf;
  final _FloatRows nodes = _FloatRows();
  final List<int> subtreeEnds = [];
  final List<int> depths = [];

  static const int _bins = 12;

  // Scratch space, reused by every split.
  final Float64List _box = Float64List(6);
  final Int32List _binCounts = Int32List(_bins);
  final Float64List _binBoxes = Float64List(_bins * 6);
  // The cost of what lies right of each bin boundary.
  final Float64List _rightCosts = Float64List(_bins);

  void split(int start, int end, int depth) {
    final node = nodes.length ~/ kGiBvhNodeStride;
    _clear(_box, 0);
    for (var i = start; i < end; i++) {
      _grow(_box, 0, boxes, order[i] * 6);
    }
    nodes.add(_box);
    subtreeEnds.add(0);
    depths.add(depth);

    final count = end - start;
    final mid = count <= maxLeaf ? -1 : _partition(start, end);
    if (mid < 0) {
      nodes.setLeaf(node, start * 8 + count);
      subtreeEnds[node] = node + 1;
      return;
    }
    split(start, mid, depth + 1);
    split(mid, end, depth + 1);
    subtreeEnds[node] = nodes.length ~/ kGiBvhNodeStride;
  }

  // Reorders [start, end) around a split and returns the split index, or -1
  // to make a leaf.
  int _partition(int start, int end) {
    var axis = 0;
    var low = 0.0;
    var extent = double.negativeInfinity;
    for (var a = 0; a < 3; a++) {
      var lo = double.infinity;
      var hi = double.negativeInfinity;
      for (var i = start; i < end; i++) {
        final c = centroids[order[i] * 3 + a];
        if (c < lo) lo = c;
        if (c > hi) hi = c;
      }
      if (hi - lo > extent) {
        axis = a;
        low = lo;
        extent = hi - lo;
      }
    }
    final count = end - start;
    if (extent <= 0) {
      // Every centroid coincides, so only an arbitrary split is left, and a
      // big leaf would blow the encoding.
      return count > maxLeaf ? start + count ~/ 2 : -1;
    }

    // Bin the centroids, then pick the boundary with the lowest SAH cost.
    int binOf(int t) {
      final bin = ((centroids[t * 3 + axis] - low) / extent * _bins).floor();
      return bin < _bins ? bin : _bins - 1;
    }

    for (var b = 0; b < _bins; b++) {
      _binCounts[b] = 0;
      _clear(_binBoxes, b * 6);
    }
    for (var i = start; i < end; i++) {
      final t = order[i];
      final b = binOf(t);
      _binCounts[b]++;
      _grow(_binBoxes, b * 6, boxes, t * 6);
    }
    _clear(_box, 0);
    var rightCount = 0;
    for (var b = _bins - 1; b > 0; b--) {
      _join(_box, _binBoxes, b * 6);
      rightCount += _binCounts[b];
      _rightCosts[b] = rightCount == 0
          ? double.infinity
          : _area(_box) * rightCount;
    }
    _clear(_box, 0);
    var leftCount = 0;
    var bestCost = double.infinity;
    var bestBin = -1;
    for (var boundary = 1; boundary < _bins; boundary++) {
      _join(_box, _binBoxes, (boundary - 1) * 6);
      leftCount += _binCounts[boundary - 1];
      if (leftCount == 0) continue;
      final cost = _area(_box) * leftCount + _rightCosts[boundary];
      if (cost < bestCost) {
        bestCost = cost;
        bestBin = boundary;
      }
    }
    if (bestBin < 0) return start + count ~/ 2;

    // Partition in place around the chosen bin boundary.
    var i = start;
    var j = end - 1;
    while (i <= j) {
      if (binOf(order[i]) < bestBin) {
        i++;
      } else {
        final swap = order[i];
        order[i] = order[j];
        order[j] = swap;
        j--;
      }
    }
    if (i == start || i == end) return start + count ~/ 2;
    return i;
  }

  static void _clear(Float64List box, int at) {
    for (var axis = 0; axis < 3; axis++) {
      box[at + axis] = double.infinity;
      box[at + 3 + axis] = double.negativeInfinity;
    }
  }

  // Grows [box] to hold the one of [from] at [other].
  static void _join(Float64List box, Float64List from, int other) {
    for (var axis = 0; axis < 3; axis++) {
      final low = from[other + axis];
      final high = from[other + 3 + axis];
      if (low < box[axis]) box[axis] = low;
      if (high > box[3 + axis]) box[3 + axis] = high;
    }
  }

  // Grows the box at [at] to hold the box of [from] at [other].
  static void _grow(Float64List box, int at, Float32List from, int other) {
    for (var axis = 0; axis < 3; axis++) {
      final low = from[other + axis];
      final high = from[other + 3 + axis];
      if (low < box[at + axis]) box[at + axis] = low;
      if (high > box[at + 3 + axis]) box[at + 3 + axis] = high;
    }
  }

  static double _area(Float64List box) {
    final x = box[3] - box[0];
    final y = box[4] - box[1];
    final z = box[5] - box[2];
    if (x < 0 || y < 0 || z < 0) return 0;
    return x * y + y * z + z * x;
  }
}
