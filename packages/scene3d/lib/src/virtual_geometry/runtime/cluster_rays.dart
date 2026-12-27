import 'dart:math' as math;
import 'dart:typed_data';

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_ray_tree.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// Triangles of one cluster, with three vertices each.
typedef RayTriangles = ({
  int firstTriangle,
  Float32List positions,
  Float32List? texCoords,
});

/// Where a character is: a column-major matrix from rest to the world for each
/// joint, and the weights of its morph targets.
typedef ClusterPose = ({Float32List matrices, Float32List? morphWeights});

/// Finds the triangles that a ray may hit in clusters that move with joints or
/// are streamed.
///
/// Of a streamed mesh it takes the finest clusters in memory, which are those a
/// view that asks for all the detail would draw.
class ClusterRays {
  ClusterRays.ofMesh(ClusterMesh mesh)
    : _source = _MeshSource(mesh),
      _morphs = mesh.morphs;

  ClusterRays.ofStream(VirtualGeometryStream stream)
    : _source = _StreamSource(stream),
      _morphs = stream.skin?.morphs;

  final _Source _source;
  final ClusterMorphs? _morphs;

  /// Calls [emit] with the clusters whose bounds [ray] meets up to
  /// [maxDistance]. With a [pose] the ray and the triangles are in the world.
  void visit(
    Ray ray,
    double maxDistance,
    void Function(RayTriangles triangles) emit, {
    ClusterPose? pose,
  }) {
    if (pose == null) {
      _source.tree.visit(ray, maxDistance, (entry) {
        final cluster = _source.clusterOf(entry);
        if (!_source.isFinest(cluster)) return;
        final corners = _source.read(cluster);
        emit((
          firstTriangle: _source.firstTriangleOf(cluster),
          positions: corners.positions,
          texCoords: corners.texCoords,
        ));
      });
      return;
    }
    final matrices = pose.matrices, weights = pose.morphWeights;
    final morphs = weights == null ? null : _morphs;
    final reach = morphs == null
        ? 0.0
        : morphs.reachOf(weights!) * ClusterSkin.scaleOf(matrices);
    for (final cluster in _source.clusters) {
      if (!_source.isFinest(cluster)) continue;
      if (!_source.boxesOf(cluster).meets(ray, maxDistance, matrices, reach)) {
        continue;
      }
      final corners = _source.read(cluster);
      emit((
        firstTriangle: _source.firstTriangleOf(cluster),
        positions: _posed(corners, matrices, morphs, weights),
        texCoords: corners.texCoords,
      ));
    }
  }

  static Float32List _posed(
    _Corners corners,
    Float32List matrices,
    ClusterMorphs? morphs,
    Float32List? weights,
  ) {
    final influences = corners.influences!, from = corners.positions;
    final out = Float32List(from.length);
    final at = Float64List(3);
    for (var v = 0; v * 3 < from.length; v++) {
      for (var k = 0; k < 3; k++) {
        at[k] = from[v * 3 + k];
      }
      morphs?.addOffset(corners.entries!, corners.runs![v], weights!, at, 0);
      for (var k = 0; k < 4; k++) {
        final share = SkinInfluences.weightOf(influences, v, k);
        if (share == 0) continue;
        final o = SkinInfluences.jointOf(influences, v, k) * 16;
        for (var r = 0; r < 3; r++) {
          out[v * 3 + r] +=
              share /
              255 *
              (matrices[o + r] * at[0] +
                  matrices[o + 4 + r] * at[1] +
                  matrices[o + 8 + r] * at[2] +
                  matrices[o + 12 + r]);
        }
      }
    }
    return out;
  }
}

/// The vertices of a cluster, three to a triangle.
class _Corners {
  _Corners(
    this.positions,
    this.texCoords,
    this.influences,
    this.runs,
    this.entries,
  );

  final Float32List positions;
  final Float32List? texCoords;

  /// As [SkinInfluences] packs them, and the runs of [ClusterMorphs] in
  /// [entries].
  final Uint32List? influences, runs, entries;
}

/// A box around what each joint moves of a cluster.
class _JointBoxes {
  _JointBoxes.of(_Corners corners) {
    final influences = corners.influences!, positions = corners.positions;
    final boxes = <int, Float64List>{};
    for (var v = 0; v * 3 < positions.length; v++) {
      for (var k = 0; k < 4; k++) {
        if (SkinInfluences.weightOf(influences, v, k) == 0) continue;
        final box = boxes[SkinInfluences.jointOf(influences, v, k)] ??=
            Float64List(6)
              ..fillRange(0, 3, double.infinity)
              ..fillRange(3, 6, double.negativeInfinity);
        for (var axis = 0; axis < 3; axis++) {
          final at = positions[v * 3 + axis];
          box[axis] = math.min(box[axis], at);
          box[axis + 3] = math.max(box[axis + 3], at);
        }
      }
    }
    _joints = Int32List.fromList(boxes.keys.toList());
    _spans = Float32List(_joints.length * 6);
    var o = 0;
    for (final box in boxes.values) {
      for (var axis = 0; axis < 3; axis++) {
        _spans[o + axis] = (box[axis] + box[axis + 3]) / 2;
        _spans[o + 3 + axis] = (box[axis + 3] - box[axis]) / 2;
      }
      o += 6;
    }
  }

  late final Int32List _joints;

  // The center and half the size of each box.
  late final Float32List _spans;

  bool meets(Ray ray, double maxDistance, Float32List m, double reach) {
    // Every vertex is a mean of points in these boxes.
    var near = 0.0, far = maxDistance;
    for (var r = 0; r < 3; r++) {
      var low = double.infinity, high = double.negativeInfinity;
      for (var i = 0; i < _joints.length; i++) {
        final o = _joints[i] * 16, s = i * 6;
        final center =
            m[o + r] * _spans[s] +
            m[o + 4 + r] * _spans[s + 1] +
            m[o + 8 + r] * _spans[s + 2] +
            m[o + 12 + r];
        final half =
            m[o + r].abs() * _spans[s + 3] +
            m[o + 4 + r].abs() * _spans[s + 4] +
            m[o + 8 + r].abs() * _spans[s + 5];
        // A little more, so that float32 cuts nothing off.
        final slack = half * 1.0001 + center.abs() * 1e-6 + reach + 1e-6;
        low = math.min(low, center - slack);
        high = math.max(high, center + slack);
      }
      final from = ray.origin[r], along = ray.direction[r];
      if (along == 0.0) {
        if (from < low || from > high) return false;
        continue;
      }
      final a = (low - from) / along, b = (high - from) / along;
      near = math.max(near, math.min(a, b));
      far = math.min(far, math.max(a, b));
    }
    return near <= far;
  }
}

abstract class _Source {
  /// Over the clusters at rest.
  ClusterRayTree get tree;

  /// The cluster of an entry of [tree].
  int clusterOf(int entry);

  /// The clusters that may be tested.
  Iterable<int> get clusters;

  /// Whether nothing finer stands for [cluster], and it is in memory.
  bool isFinest(int cluster);

  /// Counted over the clusters in order.
  int firstTriangleOf(int cluster);
  _Corners read(int cluster);
  _JointBoxes boxesOf(int cluster);
}

class _MeshSource implements _Source {
  _MeshSource(this._mesh);

  final ClusterMesh _mesh;
  late final List<_JointBoxes?> _boxes = List.filled(_mesh.levelCount[0], null);

  @override
  late final ClusterRayTree tree = ClusterRayTree.overClusters(_mesh);

  @override
  int clusterOf(int entry) => _mesh.levelStart[0] + entry;

  @override
  Iterable<int> get clusters =>
      Iterable.generate(_mesh.levelCount[0], clusterOf);

  @override
  bool isFinest(int cluster) => true;

  @override
  int firstTriangleOf(int cluster) => _mesh.clusters.firstIndex[cluster] ~/ 3;

  @override
  _JointBoxes boxesOf(int cluster) =>
      _boxes[cluster - _mesh.levelStart[0]] ??= _JointBoxes.of(read(cluster));

  @override
  _Corners read(int cluster) {
    final first = _mesh.clusters.firstIndex[cluster];
    final count = _mesh.clusters.indexCount[cluster];
    final uvs = _mesh.uvs, influences = _mesh.influences, morphs = _mesh.morphs;
    const words = SkinInfluences.words;
    final positions = Float32List(count * 3);
    final texCoords = uvs == null ? null : Float32List(count * 2);
    final joints = influences == null ? null : Uint32List(count * words);
    final runs = morphs == null ? null : Uint32List(count);
    for (var i = 0; i < count; i++) {
      final v = _mesh.indices[first + i];
      positions.setRange(i * 3, i * 3 + 3, _mesh.positions, v * 3);
      texCoords?.setRange(i * 2, i * 2 + 2, uvs!, v * 2);
      joints?.setRange(i * words, (i + 1) * words, influences!, v * words);
      runs?[i] = morphs!.runs[v];
    }
    return _Corners(positions, texCoords, joints, runs, morphs?.entries);
  }
}

class _StreamSource implements _Source {
  _StreamSource(this._stream) {
    var first = 0;
    for (var c = 0; c < _firstTriangles.length; c++) {
      _firstTriangles[c] = first;
      first += _countOf(c);
    }
  }

  static const int _stride = VirtualGeometryTables.clusterTexels * 4;

  final VirtualGeometryStream _stream;
  late final PackedClusterMesh _packed = _stream.mesh.packed;
  late final Int32List _firstTriangles = Int32List(_packed.clusterCount);

  // The boxes of the clusters whose pages are still in memory.
  final Map<int, _JointBoxes> _boxes = {};
  int _revision = 0;

  int _countOf(int cluster) => _packed.clusters[cluster * _stride + 15].round();

  @override
  late final ClusterRayTree tree = ClusterRayTree.overSpheres(
    _packed.clusters,
    _packed.clusterCount,
    stride: _stride,
  );

  @override
  int clusterOf(int entry) => entry;

  @override
  Iterable<int> get clusters => Iterable.generate(_packed.clusterCount);

  // As VirtualGeometryTables places it, for a view that allows no error.
  @override
  bool isFinest(int cluster) {
    final mesh = _stream.mesh, o = cluster * _stride;
    if (_stream.pageAt(mesh.pageOf[cluster]) == null) return false;
    if (_packed.clusters[o + 13] <= 0) return false;
    final finer = mesh.finerPageOf[cluster];
    final hasFiner = finer == 0 || _stream.pageAt(finer) != null;
    return !hasFiner || _packed.clusters[o + 12] <= 0;
  }

  @override
  int firstTriangleOf(int cluster) => _firstTriangles[cluster];

  @override
  _JointBoxes boxesOf(int cluster) {
    if (_revision != _stream.revision) {
      _revision = _stream.revision;
      _boxes.removeWhere(
        (cluster, _) => _stream.pageAt(_stream.mesh.pageOf[cluster]) == null,
      );
    }
    return _boxes[cluster] ??= _JointBoxes.of(read(cluster));
  }

  @override
  _Corners read(int cluster) {
    const vertexWords = VirtualGeometryTables.vertexWords;
    const triangleWords = VirtualGeometryTables.triangleWords;
    final page = _stream.pageAt(_stream.mesh.pageOf[cluster])!;
    final row = _packed.row, words = page.vertices;
    final first = VirtualGeometryTables.unpackIndex(
      _packed.clusters[cluster * _stride + 14],
    );
    final count = _countOf(cluster) * 3;
    final hasJoints = page.influences.isNotEmpty;
    const joints = SkinInfluences.words;
    final positions = Float32List(count * 3),
        texCoords = Float32List(count * 2);
    final influences = hasJoints ? Uint32List(count * joints) : null;
    final runs = hasJoints ? Uint32List(count) : null;
    for (var i = 0; i < count; i++) {
      final t = (first + i ~/ 3) * triangleWords;
      final v = VirtualGeometryTables.cornerVertex(
        page.triangles[t],
        page.triangles[t + 1],
        i % 3,
      );
      final o = v * vertexWords;
      final a = words[o], b = words[o + 1], uv = words[o + 4];
      positions
        ..[i * 3] = row[12] + (a & 0x1FFFFF) * row[15]
        ..[i * 3 + 1] = row[13] + (a >> 21 | (b & 1023) << 11) * row[15]
        ..[i * 3 + 2] = row[14] + ((b >> 10) & 0x1FFFFF) * row[15];
      texCoords
        ..[i * 2] = row[16] + (uv & 0xFFFF) * row[18]
        ..[i * 2 + 1] = row[17] + (uv >> 16) * row[19];
      if (!hasJoints) continue;
      final from = v * influenceWords;
      influences!.setRange(i * joints, (i + 1) * joints, page.influences, from);
      runs![i] = page.influences[from + influenceWords - 1];
    }
    return _Corners(positions, texCoords, influences, runs, page.morphs);
  }
}
