import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

import 'virtual_geometry_test_support.dart';

/// Tangents and the second texture channel, from the bake to the tables.
void main() {
  // A sheet whose second channel runs the other way, with tangents along the
  // diagonal and a mirrored half.
  ClusterMesh bakeSheet({bool hasMirror = false}) {
    final sheet = texturedGrid(65, size: 4, height: 0);
    final p = sheet.positions;
    final half = math.sqrt(0.5);
    return bakeClusterMesh(
      p,
      sheet.indices,
      uvs: sheet.uvs,
      uvs1: Float32List.fromList([
        for (var v = 0; v < p.length; v += 3) ...[3 - p[v + 1], p[v] * 0.5],
      ]),
      colors: Float32List.fromList([
        for (var v = 0; v < p.length; v += 3) ...[p[v] / 4, 0.5, 0.25, 1],
      ]),
      tangents: Float32List.fromList([
        for (var v = 0; v < p.length; v += 3) ...[
          half,
          half,
          0,
          hasMirror ? -1 : 1,
        ],
      ]),
    ).mesh;
  }

  void expectSheet(ClusterMesh mesh, {double sign = 1}) {
    final p = mesh.positions;
    for (var v = 0; v < mesh.vertexCount; v++) {
      expect(mesh.uvs![v * 2], closeTo(p[v * 3] / 4, 1e-3));
      expect(mesh.uvs1![v * 2], closeTo(3 - p[v * 3 + 1], 1e-3));
      expect(mesh.uvs1![v * 2 + 1], closeTo(p[v * 3] * 0.5, 1e-3));
      expect(mesh.colors![v * 4 + 2], closeTo(0.25, 1e-3));
      expect(mesh.tangents![v * 4], closeTo(math.sqrt(0.5), 1e-3));
      expect(mesh.tangents![v * 4 + 3], sign);
    }
  }

  test('both follow the surface through every level', () {
    final mesh = bakeSheet();
    expect(mesh.levels, greaterThan(2));
    expectSheet(mesh);
    expectSheet(bakeSheet(hasMirror: true), sign: -1);
  });

  test(
    'both are kept in the bytes, a trimmed mesh, and the simplified one',
    () {
      final mesh = bakeSheet();
      final read = ClusterMeshCodec.decode(
        ClusterMeshCodec.encode([mesh]),
      ).single;
      expect(read.uvs1, mesh.uvs1);
      expect(read.tangents, mesh.tangents);
      expectSheet(trimToLevel(mesh, 1));
      final part = mesh.subMesh([mesh.clusters.length - 1]);
      for (var v = 0; v * 3 < part.positions.length; v++) {
        expect(part.uvs1![v * 2], closeTo(3 - part.positions[v * 3 + 1], 1e-3));
        expect(part.tangents![v * 4 + 3], 1);
      }
    },
  );

  test('a mesh without them has none', () {
    final sheet = texturedGrid(17);
    final mesh = bakeClusterMesh(sheet.positions, sheet.indices).mesh;
    expect(mesh.uvs1, isNull);
    expect(mesh.tangents, isNull);
    final tables = VirtualGeometryTables()..addMesh(mesh);
    expect(tables.hasSurfaceDetail, isFalse);
    expect(tables.cornerOf(0, 0, 0).tangent, 0);
  });

  test('the tables hold both, also once they are built again', () {
    final mesh = bakeSheet();
    final plain = bakeClusterMesh(grid(17).positions, grid(17).indices).mesh;
    void expectHeld(VirtualGeometryTables tables, int id) {
      final first = VirtualGeometryTables.unpackIndex(
        tables.meshes[id * VirtualGeometryTables.meshTexels * 4 + 3],
      );
      for (var i = 0; i < mesh.indices.length; i++) {
        final corner = tables.cornerOf(id, first + i ~/ 3, i % 3);
        final v = mesh.indices[i];
        expect(corner.u1, closeTo(mesh.uvs1![v * 2], 1e-4));
        expect(corner.v1, closeTo(mesh.uvs1![v * 2 + 1], 1e-4));
        final tangent = VirtualGeometryTables.unpackTangent(
          VirtualGeometryTables.packNormal(corner.nx, corner.ny, corner.nz),
          corner.tangent,
        )!;
        expect(tangent.$1, closeTo(mesh.tangents![v * 4], 1e-3));
        expect(tangent.$2, closeTo(mesh.tangents![v * 4 + 1], 1e-3));
        expect(tangent.$4, 1);
      }
    }

    final tables = VirtualGeometryTables();
    final before = tables.addMesh(plain);
    final id = tables.addMesh(mesh);
    expect(tables.hasSurfaceDetail, isTrue);
    expectHeld(tables, id);
    tables
      ..removeMesh(before)
      ..compact();
    expectHeld(tables, id);
  });

  test('a packed tangent keeps its direction and sign', () {
    final random = math.Random(5);
    double next() => random.nextDouble() * 2 - 1;
    for (var i = 0; i < 20000; i++) {
      // Every third normal lies close to where the axes turn over.
      final n = [next(), next(), i % 3 == 0 ? next() * 1e-4 : next()];
      final packed = VirtualGeometryTables.packNormal(n[0], n[1], n[2]);
      final (nx, ny, nz) = VirtualGeometryTables.unpackNormal(packed);
      expect(nz, isNot(0));
      var x = next(), y = next(), z = next();
      final along = x * nx + y * ny + z * nz;
      x -= along * nx;
      y -= along * ny;
      z -= along * nz;
      final length = math.sqrt(x * x + y * y + z * z);
      if (length < 0.01) continue;
      final sign = i.isEven ? 1.0 : -1.0;
      final code = VirtualGeometryTables.packTangent(packed, x, y, z, sign);
      expect(code, inInclusiveRange(1, 0xFFFF));
      final back = VirtualGeometryTables.unpackTangent(packed, code)!;
      final dot = (back.$1 * x + back.$2 * y + back.$3 * z) / length;
      expect(dot, greaterThan(0.999999));
      expect(back.$4, sign);
    }
    // Along the normal there is no direction to keep.
    final up = VirtualGeometryTables.packNormal(0, 0, 1);
    expect(
      VirtualGeometryTables.packTangent(
        up,
        VirtualGeometryTables.unpackNormal(up).$1,
        VirtualGeometryTables.unpackNormal(up).$2,
        VirtualGeometryTables.unpackNormal(up).$3,
        1,
      ),
      0,
    );
  });
}
