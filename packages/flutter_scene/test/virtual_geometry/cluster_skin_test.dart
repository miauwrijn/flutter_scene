import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:vector_math/vector_math.dart';

// A tube along y whose joints, one a unit, follow each other.
ClusterMesh _tube() {
  const around = 24, along = 60, length = 3.0;
  final positions = <double>[], joints = <int>[], weights = <double>[];
  final indices = <int>[];
  for (var y = 0; y <= along; y++) {
    for (var x = 0; x < around; x++) {
      final a = x / around * 2 * math.pi, at = y / along * length;
      positions.addAll([math.cos(a) * 0.3, at, math.sin(a) * 0.3]);
      final joint = math.min(at.floor(), 2);
      final next = (at - joint).clamp(0.0, 1.0);
      joints.addAll([joint, joint + 1, 0, 0]);
      weights.addAll([1 - next, next, 0, 0]);
      if (y == along) continue;
      final i = y * around + x, j = y * around + (x + 1) % around;
      indices.addAll([i, i + around, j, j, i + around, j + around]);
    }
  }
  return bakeClusterJob(
    ClusterBakeRequest(
      positions: Float32List.fromList(positions),
      indices: Uint32List.fromList(indices),
      influences: SkinInfluences.pack(joints, Float32List.fromList(weights)),
    ),
  ).$1;
}

Vector3 _posed(ClusterMesh mesh, Float32List matrices, int v) {
  final at = Vector3.array(mesh.positions, v * 3);
  final out = Vector3.zero();
  for (var k = 0; k < 4; k++) {
    final weight = SkinInfluences.weightOf(mesh.influences!, v, k);
    if (weight == 0) continue;
    final joint = SkinInfluences.jointOf(mesh.influences!, v, k);
    final matrix = Matrix4.fromFloat32List(
      Float32List.sublistView(matrices, joint * 16, joint * 16 + 16),
    );
    out.add(matrix.transformed3(at)..scale(weight / 255));
  }
  return out;
}

void main() {
  late ClusterMesh mesh;
  setUpAll(() => mesh = _tube());

  test('weights add up, and a vertex without any follows its first joint', () {
    final packed = SkinInfluences.pack([
      1,
      2,
      3,
      70,
      9,
      0,
      0,
      0,
      60000,
      5,
      0,
      0,
    ], Float32List.fromList([1, 1, 1, 0, 0, 0, 0, 0, 0.5, 0.25, 0, 0]));
    for (var v = 0; v < 3; v++) {
      final sum = [
        for (var k = 0; k < 4; k++) SkinInfluences.weightOf(packed, v, k),
      ].reduce((a, b) => a + b);
      expect(sum, 255);
    }
    expect(SkinInfluences.jointOf(packed, 0, 3), 70);
    expect(SkinInfluences.weightOf(packed, 1, 0), 255);
    expect(SkinInfluences.jointOf(packed, 2, 0), 60000);
    expect(SkinInfluences.weightOf(packed, 2, 0), 170);
  });

  test('every level bends where the source does', () {
    expect(mesh.levels, greaterThan(2));
    for (var v = 0; v < mesh.vertexCount; v++) {
      var along = 0.0;
      for (var k = 0; k < 4; k++) {
        along +=
            SkinInfluences.jointOf(mesh.influences!, v, k) *
            SkinInfluences.weightOf(mesh.influences!, v, k) /
            255;
      }
      expect(along, closeTo(mesh.positions[v * 3 + 1], 0.06));
    }
  });

  test('vertices at one place have the same joints', () {
    final seen = <(double, double, double), List<int>>{};
    for (var v = 0; v < mesh.vertexCount; v++) {
      final p = mesh.positions;
      final words = mesh.influences!.sublist(v * 3, v * 3 + 3);
      final before = seen.putIfAbsent((
        p[v * 3],
        p[v * 3 + 1],
        p[v * 3 + 2],
      ), () => words);
      expect(words, before);
    }
  });

  test('the normal decides between surfaces that touch', () {
    final source = SkinInfluences.pack([
      1, 0, 0, 0, 2, 0, 0, 0, //
    ], Float32List.fromList([1, 0, 0, 0, 1, 0, 0, 0]));
    for (final (up, joint) in [(1.0, 1), (-1.0, 2)]) {
      final found = SkinInfluences.gather(
        source,
        SkinInfluences.nearest(
          Float32List(3),
          Float32List.fromList([0, up, 0]),
          sourcePositions: Float32List(6),
          sourceNormals: Float32List.fromList([0, 1, 0, 0, -1, 0]),
        ),
      );
      expect(SkinInfluences.jointOf(found, 0, 0), joint);
    }
  });

  test('the reach and the bounds hold every vertex', () {
    final skin = ClusterSkin.of(mesh);
    expect(skin.jointCount, 4);
    final random = math.Random(3);
    for (var pose = 0; pose < 20; pose++) {
      final matrices = Float32List(skin.jointCount * 16);
      for (var j = 0; j < skin.jointCount; j++) {
        final matrix =
            Matrix4.translationValues(
                random.nextDouble(),
                random.nextDouble(),
                random.nextDouble(),
              )
              ..rotateX(random.nextDouble() * 3)
              ..rotateZ(random.nextDouble() * 3)
              ..scaleByDouble(1 + random.nextDouble(), 1, 1, 1);
        matrices.setAll(j * 16, matrix.storage);
      }
      final (:reach, :bounds) = skin.measure(matrices);
      final main = Matrix4.fromFloat32List(
        matrices.sublist(skin.mainJoint * 16, skin.mainJoint * 16 + 16),
      );
      for (var v = 0; v < mesh.vertexCount; v++) {
        final at = _posed(mesh, matrices, v);
        final rigid = main.transformed3(Vector3.array(mesh.positions, v * 3));
        expect(at.distanceTo(rigid), lessThan(reach + 1e-4));
        for (var axis = 0; axis < 3; axis++) {
          expect(at[axis], greaterThan(bounds.min[axis] - 1e-4));
          expect(at[axis], lessThan(bounds.max[axis] + 1e-4));
        }
      }
    }
  });

  test('the joints survive encoding', () {
    final again = ClusterMeshCodec.decode(
      ClusterMeshCodec.encode([mesh]),
    ).single;
    expect(again.influences, mesh.influences);
  });
}
