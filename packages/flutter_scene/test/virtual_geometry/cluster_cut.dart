import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';

/// The clusters chosen for one view.
class ClusterCut {
  Uint32List clusters = Uint32List(0);

  Uint32List outputStart = Uint32List(0);

  int length = 0;

  int indexCount = 0;

  int get triangleCount => indexCount ~/ 3;

  double slack = 0;

  int culled = 0;

  void reset(int capacity) {
    if (clusters.length < capacity) {
      clusters = Uint32List(capacity);
      outputStart = Uint32List(capacity);
    }
    length = 0;
    indexCount = 0;
    culled = 0;
    slack = double.infinity;
  }

  void add(int cluster, int indices) {
    clusters[length] = cluster;
    outputStart[length] = indexCount;
    length++;
    indexCount += indices;
  }

  int clusterAt(int indexPosition) {
    var lo = 0, hi = length - 1, found = -1;
    while (lo <= hi) {
      final mid = (lo + hi) >> 1;
      if (outputStart[mid] <= indexPosition) {
        found = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return found < 0 ? -1 : clusters[found];
  }
}

/// Chooses the clusters of a mesh on the CPU, by the rule in [MeshClusters].
class ClusterCutSelector {
  ClusterCutSelector(this.mesh);

  final ClusterMesh mesh;

  final ClusterCut cut = ClusterCut();

  double _eyeX = 0, _eyeY = 0, _eyeZ = 0;
  bool _selected = false;

  bool needsUpdate(double eyeX, double eyeY, double eyeZ) {
    if (!_selected) return true;
    final dx = eyeX - _eyeX, dy = eyeY - _eyeY, dz = eyeZ - _eyeZ;
    return math.sqrt(dx * dx + dy * dy + dz * dz) >= cut.slack;
  }

  ClusterCut select({
    required double eyeX,
    required double eyeY,
    required double eyeZ,
    required double projectionScale,
    double pixelError = 1,
    Float64List? frustum,
    double nearClamp = 0.01,
  }) {
    final c = mesh.clusters;
    final resident = mesh.residentLevel;
    cut.reset(c.length);
    _eyeX = eyeX;
    _eyeY = eyeY;
    _eyeZ = eyeZ;
    _selected = true;

    var slack = double.infinity;
    for (var i = 0; i < c.length; i++) {
      final parentPixels = _pixels(
        c.parentError[i],
        c.parentSphere,
        i,
        eyeX,
        eyeY,
        eyeZ,
        projectionScale,
        nearClamp,
      );
      final parentSlack = _slack(
        c.parentError[i],
        c.parentSphere,
        i,
        eyeX,
        eyeY,
        eyeZ,
        projectionScale,
        pixelError,
        nearClamp,
      );
      if (parentSlack < slack) slack = parentSlack;
      if (parentPixels <= pixelError) continue;

      if (c.level[i] < resident) continue;
      if (c.level[i] == resident && resident > 0) {
        if (frustum != null && _outside(frustum, c.bounds, i)) {
          cut.culled++;
          continue;
        }
        cut.add(i, c.indexCount[i]);
        continue;
      }

      final selfPixels = _pixels(
        c.lodError[i],
        c.lodSphere,
        i,
        eyeX,
        eyeY,
        eyeZ,
        projectionScale,
        nearClamp,
      );
      final selfSlack = _slack(
        c.lodError[i],
        c.lodSphere,
        i,
        eyeX,
        eyeY,
        eyeZ,
        projectionScale,
        pixelError,
        nearClamp,
      );
      if (selfSlack < slack) slack = selfSlack;
      if (selfPixels > pixelError) continue;

      if (frustum != null && _outside(frustum, c.bounds, i)) {
        cut.culled++;
        continue;
      }
      cut.add(i, c.indexCount[i]);
    }
    cut.slack = slack;
    return cut;
  }

  static double _pixels(
    double error,
    Float32List spheres,
    int i,
    double eyeX,
    double eyeY,
    double eyeZ,
    double projectionScale,
    double nearClamp,
  ) {
    if (error == 0) return 0;
    if (!error.isFinite) return double.infinity;
    final dx = spheres[i * 4] - eyeX;
    final dy = spheres[i * 4 + 1] - eyeY;
    final dz = spheres[i * 4 + 2] - eyeZ;
    final distance =
        math.sqrt(dx * dx + dy * dy + dz * dz) - spheres[i * 4 + 3];
    return error * projectionScale / math.max(distance, nearClamp);
  }

  static double _slack(
    double error,
    Float32List spheres,
    int i,
    double eyeX,
    double eyeY,
    double eyeZ,
    double projectionScale,
    double pixelError,
    double nearClamp,
  ) {
    if (error == 0 || !error.isFinite || pixelError <= 0) {
      return double.infinity; // a test that cannot flip
    }
    final dx = spheres[i * 4] - eyeX;
    final dy = spheres[i * 4 + 1] - eyeY;
    final dz = spheres[i * 4 + 2] - eyeZ;
    final distance =
        math.sqrt(dx * dx + dy * dy + dz * dz) - spheres[i * 4 + 3];
    final critical = error * projectionScale / pixelError;
    if (critical <= nearClamp) return double.infinity;
    return (math.max(distance, nearClamp) - critical).abs();
  }

  static bool _outside(Float64List frustum, Float32List spheres, int i) {
    final x = spheres[i * 4], y = spheres[i * 4 + 1], z = spheres[i * 4 + 2];
    final r = spheres[i * 4 + 3];
    for (var p = 0; p < 6; p++) {
      final d =
          frustum[p * 4] * x +
          frustum[p * 4 + 1] * y +
          frustum[p * 4 + 2] * z +
          frustum[p * 4 + 3];
      if (d < -r) return true;
    }
    return false;
  }
}

/// Copies the triangles of [cut] into [out] and returns how many indices.
int writeCutIndices(ClusterMesh mesh, ClusterCut cut, Uint32List out) {
  final clusters = mesh.clusters;
  var at = 0;
  for (var i = 0; i < cut.length; i++) {
    final c = cut.clusters[i];
    final first = clusters.firstIndex[c];
    final count = clusters.indexCount[c];
    out.setRange(at, at + count, mesh.indices, first);
    at += count;
  }
  return at;
}
