import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// What a [ClusterTree] holds: its id, the sphere to cull it by, and the sphere
/// and error that tell when it gives way to something coarser.
typedef ClusterTreeItem = ({
  int id,
  List<double> cull,
  List<double> errorSphere,
  double error,
});

/// A tree over clusters or placements, as rows of the node and item tables whose
/// ids count from 0. The last node is the root.
class ClusterTree {
  ClusterTree(this.nodes, this.items);

  /// Builds a tree in Morton order, with up to [VirtualGeometryTables.nodeWidth]
  /// children a node.
  factory ClusterTree.over(List<ClusterTreeItem> items) {
    if (items.isEmpty) return ClusterTree(_emptyNode, Float32List(0));
    const width = VirtualGeometryTables.nodeWidth;
    final sorted = _inMortonOrder(items);
    final nodes = <double>[];
    var level = <_Node>[];
    for (var i = 0; i < sorted.length; i += width) {
      final run = sorted.sublist(i, math.min(sorted.length, i + width));
      level.add(
        _Node.add(
          nodes,
          [for (final item in run) item.cull],
          [for (final item in run) item.errorSphere],
          [for (final item in run) item.error],
          first: i,
          isLeaf: true,
          items: (i, run.length),
          levels: 1,
        ),
      );
    }
    // The children of an inner node have consecutive ids.
    for (var levels = 2; level.length > 1; levels++) {
      final next = <_Node>[];
      for (var i = 0; i < level.length; i += width) {
        final run = level.sublist(i, math.min(level.length, i + width));
        final (first, _) = run.first.items;
        final (last, count) = run.last.items;
        next.add(
          _Node.add(
            nodes,
            [for (final node in run) node.cull],
            [for (final node in run) node.errorSphere],
            [for (final node in run) node.error],
            first: run.first.id,
            isLeaf: false,
            items: (first, last + count - first),
            levels: levels,
          ),
        );
      }
      level = next;
    }
    return ClusterTree(
      Float32List.fromList(nodes),
      Float32List.fromList([for (final item in sorted) item.id.toDouble()]),
    );
  }

  /// The tree over rows of the cluster table.
  factory ClusterTree.overClusters(Float32List rows) {
    const stride = VirtualGeometryTables.clusterTexels * 4;
    return ClusterTree.over([
      for (var o = 0; o < rows.length; o += stride)
        (
          id: o ~/ stride,
          cull: rows.sublist(o, o + 4),
          errorSphere: rows.sublist(o + 8, o + 12),
          error: rows[o + 13],
        ),
    ]);
  }

  static const int _stride = VirtualGeometryTables.nodeTexels * 4;
  static final Float32List _emptyNode = Float32List(_stride)
    ..[11] = 1
    ..[14] = 1;

  final Float32List nodes, items;

  int get nodeCount => nodes.length ~/ _stride;

  /// The nodes for tables that already have [firstNode] nodes and [firstItem]
  /// items, with errors multiplied by [errorScale].
  Float32List nodesFrom(int firstNode, int firstItem, double errorScale) {
    const infinite = VirtualGeometryTables.infiniteError;
    final out = Float32List.fromList(nodes);
    for (var o = 0; o < out.length; o += _stride) {
      if (out[o + 8] < infinite) {
        out[o + 8] = math.min(out[o + 8] * errorScale, infinite);
      }
      final isLeaf = out[o + 11] == 1;
      out[o + 9] += isLeaf ? firstItem : firstNode;
      out[o + 12] += firstItem;
    }
    return out;
  }

  static List<ClusterTreeItem> _inMortonOrder(List<ClusterTreeItem> items) {
    final low = List.filled(3, double.infinity);
    final high = List.filled(3, -double.infinity);
    for (final item in items) {
      for (var k = 0; k < 3; k++) {
        low[k] = math.min(low[k], item.cull[k]);
        high[k] = math.max(high[k], item.cull[k]);
      }
    }
    int codeOf(List<double> center) {
      var code = 0;
      final cell = [
        for (var k = 0; k < 3; k++)
          ((center[k] - low[k]) / math.max(high[k] - low[k], 1e-9) * 1023)
              .floor()
              .clamp(0, 1023),
      ];
      for (var bit = 9; bit >= 0; bit--) {
        for (var k = 0; k < 3; k++) {
          code = (code << 1) | ((cell[k] >> bit) & 1);
        }
      }
      return code;
    }

    final coded = [
      for (final (i, item) in items.indexed) (codeOf(item.cull), i),
    ];
    coded.sort((a, b) {
      final order = a.$1.compareTo(b.$1);
      return order != 0 ? order : a.$2.compareTo(b.$2);
    });
    return [for (final (_, i) in coded) items[i]];
  }
}

class _Node {
  _Node._(this.id, this.cull, this.errorSphere, this.error, this.items);

  /// Adds a node over the spheres and errors of its children to [nodes].
  factory _Node.add(
    List<double> nodes,
    List<List<double>> culls,
    List<List<double>> errorSpheres,
    List<double> errors, {
    required int first,
    required bool isLeaf,
    required (int, int) items,
    required int levels,
  }) {
    final node = _Node._(
      nodes.length ~/ ClusterTree._stride,
      _enclose(culls),
      _enclose(errorSpheres),
      math.min(errors.reduce(math.max), VirtualGeometryTables.infiniteError),
      items,
    );
    nodes
      ..addAll(node.cull)
      ..addAll(node.errorSphere)
      ..addAll([node.error, first.toDouble(), culls.length.toDouble()])
      ..add(isLeaf ? 1 : 0)
      ..addAll([items.$1.toDouble(), items.$2.toDouble(), levels.toDouble()])
      ..add(0);
    return node;
  }

  final int id;
  final List<double> cull, errorSphere;
  final double error;

  /// The first item under it, and how many there are.
  final (int, int) items;

  // The sphere around the middle of the box that holds all [spheres].
  static List<double> _enclose(List<List<double>> spheres) {
    final low = List.filled(3, double.infinity);
    final high = List.filled(3, -double.infinity);
    for (final s in spheres) {
      for (var k = 0; k < 3; k++) {
        low[k] = math.min(low[k], s[k] - s[3]);
        high[k] = math.max(high[k], s[k] + s[3]);
      }
    }
    final center = [for (var k = 0; k < 3; k++) (low[k] + high[k]) / 2];
    var radius = 0.0;
    for (final s in spheres) {
      final dx = s[0] - center[0], dy = s[1] - center[1], dz = s[2] - center[2];
      radius = math.max(radius, math.sqrt(dx * dx + dy * dy + dz * dz) + s[3]);
    }
    // A little more, since storing it as float32 must not cut anything off.
    return [...center, radius * 1.0001 + 1e-5];
  }
}
