import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:vector_math/vector_math.dart';

/// Where a pose takes the vertices of a [ClusterMesh].
///
/// Clusters are culled as if the whole mesh followed one joint, with their
/// bounds grown by how far the others take a vertex from there.
class ClusterSkin {
  ClusterSkin._(this._joints, this._boxes, this.mainJoint);

  /// Reads what [toParts] returned, for [count] joints.
  factory ClusterSkin.read(
    int count,
    int mainJoint,
    Uint32List Function(int count) words,
  ) {
    final joints = words(count);
    final boxes = Float32List.sublistView(words(count * 6));
    return ClusterSkin._(joints, [
      for (var i = 0; i < count; i++)
        Float32List.sublistView(boxes, i * 6, i * 6 + 6),
    ], mainJoint);
  }

  factory ClusterSkin.of(ClusterMesh mesh) {
    final influences = mesh.influences!, positions = mesh.positions;
    final boxes = <int, Float32List>{};
    final weights = <int, int>{};
    for (var v = 0; v < mesh.vertexCount; v++) {
      for (var k = 0; k < 4; k++) {
        final weight = SkinInfluences.weightOf(influences, v, k);
        if (weight == 0) continue;
        final joint = SkinInfluences.jointOf(influences, v, k);
        weights[joint] = (weights[joint] ?? 0) + weight;
        final box = boxes[joint] ??= Float32List(6)
          ..fillRange(0, 3, double.infinity)
          ..fillRange(3, 6, double.negativeInfinity);
        for (var axis = 0; axis < 3; axis++) {
          final at = positions[v * 3 + axis];
          box[axis] = math.min(box[axis], at);
          box[axis + 3] = math.max(box[axis + 3], at);
        }
      }
    }
    var main = 0, most = -1;
    weights.forEach((joint, weight) {
      if (weight > most) {
        main = joint;
        most = weight;
      }
    });
    return ClusterSkin._(boxes.keys.toList(), boxes.values.toList(), main);
  }

  // The joints with any weight, and the box around the vertices of each.
  final List<int> _joints;
  final List<Float32List> _boxes;

  /// The joint that moves the most of the mesh.
  final int mainJoint;

  /// How many joints a skin needs.
  late final int jointCount = _joints.fold(0, math.max) + 1;

  /// The joints with any weight and their boxes, for a file.
  List<TypedData> toParts() => [Uint32List.fromList(_joints), ..._boxes];

  /// How many joints [toParts] holds.
  int get weightedJoints => _joints.length;

  /// A column-major matrix for each joint that [measure] reads: the first
  /// [known] of [from], and rest for the others.
  Float32List matricesFrom(Float32List from, int known) {
    final out = Float32List(jointCount * 16);
    final floats = math.min(known, jointCount) * 16;
    out.setRange(0, floats, from);
    for (var o = floats; o < out.length; o += 16) {
      out[o] = out[o + 5] = out[o + 10] = out[o + 15] = 1;
    }
    return out;
  }

  /// The most that any joint of [matrices] stretches something.
  static double scaleOf(Float32List matrices) {
    var most = 0.0;
    for (var o = 0; o < matrices.length; o += 16) {
      // At least the largest scale, and exact without any shear.
      for (var a = 0; a < 12; a += 4) {
        var sum = 0.0;
        for (var b = 0; b < 12; b += 4) {
          var dot = 0.0;
          for (var r = 0; r < 3; r++) {
            dot += matrices[o + a + r] * matrices[o + b + r];
          }
          sum += dot.abs();
        }
        most = math.max(most, sum);
      }
    }
    return math.sqrt(most);
  }

  /// The furthest a vertex is from where [mainJoint] alone would take it, and a
  /// box around all of them.
  ///
  /// [matrices] holds a column-major matrix for each joint.
  ({double reach, Aabb3 bounds}) measure(Float32List matrices) {
    final m = matrices, main = mainJoint * 16;
    final low = Vector3.all(double.infinity);
    final high = Vector3.all(double.negativeInfinity);
    var reach = 0.0;
    final at = Float64List(3);
    for (var i = 0; i < _joints.length; i++) {
      final o = _joints[i] * 16, box = _boxes[i];
      // A weighted mean of points lies within the corners of their boxes.
      for (var corner = 0; corner < 8; corner++) {
        final x = box[(corner & 1) * 3];
        final y = box[1 + ((corner >> 1) & 1) * 3];
        final z = box[2 + (corner >> 2) * 3];
        var apart = 0.0;
        for (var r = 0; r < 3; r++) {
          at[r] =
              m[o + r] * x +
              m[o + 4 + r] * y +
              m[o + 8 + r] * z +
              m[o + 12 + r];
          final d =
              at[r] -
              (m[main + r] * x +
                  m[main + 4 + r] * y +
                  m[main + 8 + r] * z +
                  m[main + 12 + r]);
          apart += d * d;
          low[r] = math.min(low[r], at[r]);
          high[r] = math.max(high[r], at[r]);
        }
        reach = math.max(reach, apart);
      }
    }
    return (reach: math.sqrt(reach), bounds: Aabb3.minMax(low, high));
  }
}
