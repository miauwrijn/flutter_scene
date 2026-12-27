import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  ClusterMesh bakeGrid(int n) {
    final source = grid(n);
    return bakeClusterMesh(source.positions, source.indices).mesh;
  }

  final a = bakeGrid(16);
  final b = bakeGrid(24);
  final c = bakeGrid(20);
  final identity = Float32List.fromList([
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    1,
  ]);

  List<double> corners(VirtualGeometryTables s, int mesh, int n) {
    final first = VirtualGeometryTables.unpackIndex(
      s.meshes[mesh * VirtualGeometryTables.meshTexels * 4 + 3],
    );
    return [
      for (var t = 0; t < n; t++)
        for (var k = 0; k < 3; k++) ...[
          s.cornerOf(mesh, first + t, k).x,
          s.cornerOf(mesh, first + t, k).z,
        ],
    ];
  }

  test('many instances at once are the same rows as one by one', () {
    final moved = Float32List.fromList(identity)
      ..[12] = 3
      ..[4] = 0.5;
    final one = VirtualGeometryTables(), many = VirtualGeometryTables();
    one.addMesh(a);
    many.addMesh(a);
    for (final m in [identity, moved]) {
      one.addInstance(m, mesh: 0);
    }
    many.addInstances(
      Float32List.fromList([...identity, ...moved]),
      2,
      mesh: 0,
    );
    final packed = Float32List(2 * VirtualGeometryTables.instanceTexels * 4);
    VirtualGeometryTables.packInstance(packed, 0, identity, 0);
    VirtualGeometryTables.packInstance(packed, 1, moved, 0);
    expect(one.instances, packed);
    expect(many.instances, packed);
    expect(many.instanceCount, 2);
  });

  // What GpuAppendStorage relies on: only the new tail is uploaded.
  test('within a geometry epoch the tables only grow at their ends', () {
    final s = VirtualGeometryTables();
    s.addMesh(a);
    s.addMesh(b);
    List<Uint32List> tables() => [
      for (final TypedData t in [
        s.clusters,
        s.vertices,
        s.triangles,
        s.nodes,
        s.items,
      ])
        Uint32List.fromList(Uint32List.sublistView(t)),
    ];
    final before = tables(), epoch = s.geometryEpoch;
    s.removeMesh(0);
    s.addMesh(c);
    s.addInstance(identity, mesh: 1);
    final after = tables();
    expect(s.geometryEpoch, epoch);
    for (var k = 0; k < before.length; k++) {
      final n = before[k].length;
      expect(after[k].length, greaterThan(n));
      expect(Uint32List.sublistView(after[k], 0, n), before[k]);
    }
    s.compact();
    expect(s.geometryEpoch, isNot(epoch));
  });

  test('a removed mesh draws nothing, and compacting keeps the rest', () {
    final s = VirtualGeometryTables();
    final ia = s.addMesh(a), ib = s.addMesh(b), ic = s.addMesh(c);
    final before = corners(s, ic, 20);
    s.removeMesh(ib);
    s.addInstance(identity, mesh: ib);
    final view = VirtualGeometryTestScenes.view([-2, 0.5, 1], [0.5, 0.5, 0]);
    expect(VirtualGeometryReference(s).run(view, raster: false).draws, isEmpty);
    final clustersBefore = s.clusterCount;
    s.compact();
    expect(s.clusterCount, lessThan(clustersBefore));
    expect(corners(s, ic, 20), before);
    expect(ia, 0);
    // The freed id comes back.
    expect(s.addMesh(b), ib);
    s
      ..clearInstances()
      ..addInstance(identity, mesh: ib);
    expect(
      VirtualGeometryReference(s).run(view, raster: false).draws,
      isNotEmpty,
    );
  });

  test('compacted tables are those of the meshes that are left', () {
    // A mesh with voxels and bricks too.
    final leaf = VirtualGeometryTestScenes.cloud(600);
    final cloud = bakeAggregateMesh(
      positions: leaf.positions,
      normals: leaf.normals,
      indices: leaf.indices,
      leafOfTriangle: leaf.leafOf,
      uvs: leaf.uvs,
      colors: leaf.colors,
      voxelFromGrowth: 0,
    );
    expect(cloud.bricks?.length ?? 0, greaterThan(0));
    List<Uint32List> tables({required bool removes}) {
      final s = VirtualGeometryTables();
      final leaves = s.addMaterial(
        const VirtualGeometryMaterial(doubleSided: true),
      );
      final gone = [if (removes) s.addMesh(b)];
      s.addMesh(a, errorScale: 0.5);
      if (removes) gone.add(s.addMesh(c));
      s.addMesh(cloud, material: leaves, finestIsLeaf: false);
      if (removes) {
        gone.forEach(s.removeMesh);
        s
          ..compact()
          ..compact();
      }
      s.addMesh(c);
      return [
        for (final TypedData t in [s.clusters, s.vertices, s.triangles])
          Uint32List.fromList(Uint32List.sublistView(t)),
      ];
    }

    expect(tables(removes: true), tables(removes: false));
  });

  test('an error scale is a LOD bias in the tables, the mesh untouched', () {
    // The clusters' (own, parent) errors, in table order.
    List<(double, double)> errors(VirtualGeometryTables s) {
      final t = s.clusters;
      return [
        for (
          var o = 0;
          o < t.length;
          o += VirtualGeometryTables.clusterTexels * 4
        )
          (t[o + 12], t[o + 13]),
      ];
    }

    final before = Float32List.fromList(a.clusters.lodError);
    final plain = VirtualGeometryTables()..addMesh(a);
    final biased = VirtualGeometryTables();
    final dropped = biased.addMesh(b);
    biased.addMesh(a, errorScale: 0.5);
    // Compacting keeps the scale.
    biased
      ..removeMesh(dropped)
      ..compact();
    final p = errors(plain), q = errors(biased);
    expect(q, hasLength(p.length));
    expect(p.any((e) => e.$1 > 0), isTrue);
    for (var k = 0; k < p.length; k++) {
      expect(q[k].$1, closeTo(p[k].$1 * 0.5, 1e-7));
      // A root's stays past every rule.
      final root = p[k].$2 >= VirtualGeometryTables.infiniteError;
      expect(q[k].$2, root ? p[k].$2 : closeTo(p[k].$2 * 0.5, 1e-7));
    }
    expect(p.any((e) => e.$2 >= VirtualGeometryTables.infiniteError), isTrue);
    expect(a.clusters.lodError, before);
  });
}
