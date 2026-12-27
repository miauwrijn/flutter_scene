import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'cluster_cut.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  // What a PBR material needs from a bake: the texture still lands where the
  // mapper put it, at every level, and the seams do not move.
  test('a planar unwrap survives every level', () {
    final sheet = texturedGrid(129, size: 10);
    final mesh = bakeClusterMesh(
      sheet.positions,
      sheet.indices,
      uvs: sheet.uvs,
    ).mesh;

    final uvs = mesh.uvs;
    expect(uvs, isNotNull, reason: 'the bake dropped the texture coordinates');
    expect(uvs!.length, mesh.vertexCount * 2);

    // The mapping is u = x / size + 0.5, v = y / size + 0.5 in closed form,
    // so every vertex of every level can be checked against it rather than
    // against another number this code produced.
    var worst = 0.0;
    for (var v = 0; v < mesh.vertexCount; v++) {
      final x = mesh.positions[v * 3], y = mesh.positions[v * 3 + 1];
      worst = math.max(worst, (uvs[v * 2] - x / 10).abs());
      worst = math.max(worst, (uvs[v * 2 + 1] - y / 10).abs());
    }
    expect(worst, lessThan(0.01), reason: 'the texture slid across the sheet');
  });

  test('a seam is never simplified across', () {
    final sphere = uvSphere(48, 24);
    final baked = bakeClusterMesh(
      sphere.positions,
      sphere.indices,
      uvs: sphere.uvs,
    );
    final mesh = baked.mesh;
    final uvs = mesh.uvs!;

    // The failure this guards against is unmistakable: a triangle whose
    // corners sit on both sides of the wrap spans nearly the whole texture,
    // and on screen the texture is dragged around the sphere.
    for (var level = 0; level < mesh.levels; level++) {
      final indices = mesh.levelIndices(level);
      for (var t = 0; t + 2 < indices.length; t += 3) {
        final a = uvs[indices[t] * 2];
        final b = uvs[indices[t + 1] * 2];
        final c = uvs[indices[t + 2] * 2];
        final spread = [a, b, c].reduce(math.max) - [a, b, c].reduce(math.min);
        expect(
          spread,
          lessThan(0.5),
          reason: 'level $level has a triangle straddling the seam',
        );
      }
    }
  });

  test('a seam splits its vertices rather than averaging them', () {
    final sphere = uvSphere(32, 16);
    final mesh = bakeClusterMesh(
      sphere.positions,
      sphere.indices,
      uvs: sphere.uvs,
    ).mesh;
    final uvs = mesh.uvs!;

    // One point of the surface, two places in the texture. Find the pair.
    final byPosition = <String, Set<double>>{};
    for (var v = 0; v < mesh.vertexCount; v++) {
      if (mesh.clusters.level.isEmpty) break;
      final key =
          '${(mesh.positions[v * 3] * 1e4).round()}:'
          '${(mesh.positions[v * 3 + 1] * 1e4).round()}:'
          '${(mesh.positions[v * 3 + 2] * 1e4).round()}';
      (byPosition[key] ??= <double>{}).add(uvs[v * 2]);
    }
    final split = byPosition.values.where((us) => us.length > 1).length;
    expect(split, greaterThan(0), reason: 'the seam was averaged away');
  });

  test('the finest cut carries the source texture coordinates', () {
    final sheet = texturedGrid(33, size: 4);
    final mesh = bakeClusterMesh(
      sheet.positions,
      sheet.indices,
      uvs: sheet.uvs,
    ).mesh;
    final cut = ClusterCutSelector(
      mesh,
    ).select(eyeX: 20, eyeY: 0, eyeZ: 0, projectionScale: 1000, pixelError: 0);
    final uvs = mesh.uvs!;
    final indices = Uint32List(cut.indexCount);
    writeCutIndices(mesh, cut, indices);

    // Every drawn corner's UV is the source mapping at that position.
    for (final v in indices) {
      final x = mesh.positions[v * 3], y = mesh.positions[v * 3 + 1];
      expect(uvs[v * 2], closeTo(x / 4, 1e-5));
      expect(uvs[v * 2 + 1], closeTo(y / 4, 1e-5));
    }
  });

  test('a mesh with no texture coordinates still bakes, and says so', () {
    final mesh = bakeClusterMesh(
      icosphere(3).positions,
      icosphere(3).indices,
    ).mesh;
    expect(mesh.uvs, isNull);
  });

  test('UVs survive the round trip through a .spcluster', () {
    final sheet = texturedGrid(33);
    final mesh = bakeClusterMesh(
      sheet.positions,
      sheet.indices,
      uvs: sheet.uvs,
    ).mesh;
    final restored = ClusterMeshCodec.decode(
      ClusterMeshCodec.encode([mesh]),
    ).single;
    expect(restored.uvs, mesh.uvs);
  });

  group('vertex colors', () {
    // Red falls off along x, and the two halves in y differ in blue.
    ({Float32List positions, Uint32List indices, Float32List colors}) sheet({
      required bool hasEdge,
    }) {
      final grid = texturedGrid(33, size: 4, height: 0);
      if (!hasEdge) {
        return (
          positions: grid.positions,
          indices: grid.indices,
          colors: Float32List.fromList([
            for (var v = 0; v < grid.positions.length; v += 3) ...[
              grid.positions[v] / 4,
              0.5,
              0.25,
              1,
            ],
          ]),
        );
      }
      // Every triangle has vertices of its own, so the edge is sharp.
      final positions = <double>[], colors = <double>[];
      for (var t = 0; t < grid.indices.length; t += 3) {
        var y = 0.0;
        for (var k = 0; k < 3; k++) {
          y += grid.positions[grid.indices[t + k] * 3 + 1] / 3;
        }
        for (var k = 0; k < 3; k++) {
          final v = grid.indices[t + k] * 3;
          positions.addAll(grid.positions.sublist(v, v + 3));
          colors.addAll([grid.positions[v] / 4, 0.5, y > 2 ? 1 : 0, 1]);
        }
      }
      return (
        positions: Float32List.fromList(positions),
        indices: Uint32List.fromList([
          for (var i = 0; i < positions.length ~/ 3; i++) i,
        ]),
        colors: Float32List.fromList(colors),
      );
    }

    test('follow the surface through every level', () {
      final s = sheet(hasEdge: false);
      final mesh = bakeClusterMesh(
        s.positions,
        s.indices,
        colors: s.colors,
      ).mesh;
      expect(mesh.uvs, isNull);
      expect(mesh.levels, greaterThan(2));
      for (var v = 0; v < mesh.vertexCount; v++) {
        expect(
          mesh.colors![v * 4],
          closeTo((mesh.positions[v * 3] / 4).clamp(0, 1), 1e-3),
        );
        expect(mesh.colors![v * 4 + 2], closeTo(0.25, 1e-3));
      }
    });

    test('keep a hard edge at every level, beside texture coordinates', () {
      final s = sheet(hasEdge: true);
      final mesh = bakeClusterMesh(
        s.positions,
        s.indices,
        uvs: Float32List.fromList([
          for (var v = 0; v < s.positions.length; v += 3) ...[
            s.positions[v] / 4,
            s.positions[v + 1] / 4,
          ],
        ]),
        colors: s.colors,
      ).mesh;
      expect(mesh.levels, greaterThan(2));
      for (var t = 0; t < mesh.indices.length; t += 3) {
        final blue = [
          for (var k = 0; k < 3; k++) mesh.colors![mesh.indices[t + k] * 4 + 2],
        ];
        expect(blue.toSet(), hasLength(1));
        expect(blue.first, anyOf(0, 1));
      }
      for (var v = 0; v < mesh.vertexCount; v++) {
        expect(mesh.uvs![v * 2], closeTo(mesh.positions[v * 3] / 4, 1e-3));
      }
    });

    test('are kept in the bytes and in the simplified mesh', () {
      final s = sheet(hasEdge: false);
      final mesh = bakeClusterMesh(
        s.positions,
        s.indices,
        colors: s.colors,
      ).mesh;
      final read = ClusterMeshCodec.decode(
        ClusterMeshCodec.encode([mesh]),
      ).single;
      expect(read.colors, mesh.colors);
      final part = read.subMesh([read.clusters.length - 1]);
      for (var v = 0; v * 3 < part.positions.length; v++) {
        expect(
          part.colors![v * 4],
          closeTo((part.positions[v * 3] / 4).clamp(0, 1), 1e-3),
        );
      }
    });
  });
}
