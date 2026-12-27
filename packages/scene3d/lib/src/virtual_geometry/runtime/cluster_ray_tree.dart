import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:vector_math/vector_math.dart';

/// Finds what a ray may hit without looking at the rest.
class ClusterRayTree {
  ClusterRayTree._(this._tree);

  /// A tree over the clusters of [mesh] at full detail.
  factory ClusterRayTree.overClusters(ClusterMesh mesh) {
    return ClusterRayTree.overSpheres(
      Float32List.sublistView(mesh.clusters.bounds, mesh.levelStart[0] * 4),
      mesh.levelCount[0],
    );
  }

  /// A tree over [count] of [spheres], one every [stride] floats.
  factory ClusterRayTree.overSpheres(
    Float32List spheres,
    int count, {
    int stride = 4,
  }) {
    final boxes = Float32List(count * 6);
    for (var i = 0; i < count; i++) {
      _setSphere(boxes, i, spheres, i * stride);
    }
    return ClusterRayTree._(GiBvhNodes.build(boxes));
  }

  /// A tree over a part that lies in [bounds], placed at each matrix of
  /// [placements].
  factory ClusterRayTree.overPlacements(Float32List placements, Aabb3 bounds) {
    final count = placements.length ~/ 16;
    final boxes = Float32List(count * 6);
    for (var i = 0; i < count; i++) {
      final box = Aabb3.copy(bounds)
        ..transform(Matrix4.fromFloat32List(placementOf(placements, i)));
      boxes
        ..setAll(i * 6, box.min.storage)
        ..setAll(i * 6 + 3, box.max.storage);
    }
    return ClusterRayTree._(GiBvhNodes.build(boxes));
  }

  /// The column-major matrix of placement [i], a view of [placements].
  static Float32List placementOf(Float32List placements, int i) =>
      Float32List.sublistView(placements, i * 16, i * 16 + 16);

  final GiBvhNodes _tree;

  /// Calls [visit] with each entry whose box the ray meets up to [maxDistance],
  /// in no order.
  void visit(Ray ray, double maxDistance, void Function(int entry) visit) {
    final nodes = _tree.nodes, order = _tree.order;
    final origin = ray.origin.storage, direction = ray.direction.storage;
    var node = _tree.nodeCount == 0 ? -1 : 0;
    while (node >= 0) {
      final at = node * kGiBvhNodeStride;
      final next = nodes[at + 3].toInt();
      if (!_meets(nodes, at, origin, direction, maxDistance)) {
        node = next;
        continue;
      }
      final leaf = nodes[at + 7].toInt();
      if (leaf < 0) {
        node++;
        continue;
      }
      for (var i = leaf ~/ 8; i < leaf ~/ 8 + leaf % 8; i++) {
        visit(order[i]);
      }
      node = next;
    }
  }

  static bool _meets(
    Float32List nodes,
    int at,
    Float32List origin,
    Float32List direction,
    double maxDistance,
  ) {
    var near = 0.0, far = maxDistance;
    for (var axis = 0; axis < 3; axis++) {
      final low = nodes[at + axis] - origin[axis];
      final high = nodes[at + 4 + axis] - origin[axis];
      final d = direction[axis];
      if (d == 0.0) {
        if (low > 0.0 || high < 0.0) return false;
        continue;
      }
      near = math.max(near, math.min(low / d, high / d));
      far = math.min(far, math.max(low / d, high / d));
    }
    return near <= far;
  }

  static void _setSphere(Float32List boxes, int i, Float32List from, int at) {
    // A little more, so that float32 cuts nothing off.
    final radius = from[at + 3] * 1.0001 + 1e-6;
    for (var axis = 0; axis < 3; axis++) {
      final slack = radius + from[at + axis].abs() * 1e-6;
      boxes[i * 6 + axis] = from[at + axis] - slack;
      boxes[i * 6 + 3 + axis] = from[at + axis] + slack;
    }
  }
}
