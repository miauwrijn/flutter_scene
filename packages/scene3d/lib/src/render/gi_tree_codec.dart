import 'dart:typed_data';

import 'package:scene3d/src/global_illumination.dart';
import 'package:scene3d/src/render/gi_bvh.dart';

/// Meshes of fewer triangles are sorted faster than they are read back.
const int kGiStoredTriangles = 2000;

// Raise it when the same mesh would be sorted or written differently.
const int _version = 1;

/// Builds the bottom level for a mesh, with its tree from the store when it is
/// kept there. Top level so `compute` can run it on another isolate.
Future<GiBlas> buildStoredGiBlas((GiBlasInput, TracedMeshStore?) work) async {
  final (input, store) = work;
  if (store == null || input.triangleCount < kGiStoredTriangles) {
    return buildGiBlas(input);
  }
  final key = giTreeKey(input);
  GiBvhNodes? tree;
  try {
    tree = decodeGiTree(await store.read(key), input.triangleCount);
  } catch (_) {
    // Built again.
  }
  if (tree != null) return buildGiBlas(input, tree: tree);
  tree = sortGiTriangles(input);
  try {
    await store.write(key, encodeGiTree(tree));
  } catch (_) {
    // Built again next time.
  }
  return buildGiBlas(input, tree: tree);
}

/// Names the tree over the triangles of [input] by what it is built from.
String giTreeKey(GiBlasInput input) {
  // Two hashes of 32 bits, which numbers on the web hold exactly.
  var a = 0x811c9dc5, b = 0x01000193;
  void addAll(TypedData? data) {
    final words = data == null ? Uint32List(0) : Uint32List.sublistView(data);
    for (final word in [words.length].followedBy(words)) {
      a = _multiply(a ^ word, 0x01000193);
      b = _multiply(b ^ word ^ (b >>> 15), 0x5bd1e995);
    }
  }

  addAll(input.positions);
  addAll(input.indices);
  String hex(int hash) => hash.toRadixString(16).padLeft(8, '0');
  return '$_version-${hex(a)}${hex(b)}';
}

int _multiply(int x, int y) {
  final low = (x & 0xffff) * y;
  final high = ((x >>> 16) & 0xffff) * (y & 0xffff);
  return (low + (high & 0xffff) * 0x10000) & 0xffffffff;
}

/// The node count, then the order and the nodes of [tree].
Uint8List encodeGiTree(GiBvhNodes tree) {
  final out = Uint8List(
    4 + tree.order.lengthInBytes + tree.nodes.lengthInBytes,
  );
  Uint32List.sublistView(out, 0, 4)[0] = tree.nodeCount;
  Int32List.sublistView(
    out,
    4,
    4 + tree.order.lengthInBytes,
  ).setAll(0, tree.order);
  Float32List.sublistView(
    out,
    4 + tree.order.lengthInBytes,
  ).setAll(0, tree.nodes);
  return out;
}

/// What [encodeGiTree] wrote for a mesh of [triangleCount], or null for
/// anything else.
GiBvhNodes? decodeGiTree(Uint8List? bytes, int triangleCount) {
  if (bytes == null || bytes.length < 4) return null;
  // The views below need whole words.
  final data = bytes.offsetInBytes % 4 == 0 ? bytes : Uint8List.fromList(bytes);
  final nodeCount = Uint32List.sublistView(data, 0, 4)[0];
  final nodesAt = 4 + triangleCount * 4;
  if (nodeCount == 0 ||
      data.length != nodesAt + nodeCount * kGiBvhNodeStride * 4) {
    return null;
  }
  final order = Int32List.sublistView(data, 4, nodesAt);
  for (final triangle in order) {
    if (triangle < 0 || triangle >= triangleCount) return null;
  }
  return GiBvhNodes.fromStored(
    Float32List.sublistView(data, nodesAt),
    order,
    nodeCount,
  );
}
