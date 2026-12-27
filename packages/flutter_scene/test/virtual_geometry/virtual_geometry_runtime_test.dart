// The CPU reference: what the bake promises, the choice of clusters,
// assemblies, packing, and occlusion.
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'virtual_geometry_test_support.dart';
import 'package:flutter_test/flutter_test.dart';

// --- Shapes -----------------------------------------------------------------

/// [leaves] square leaf cards of two triangles in a sphere of [radius] around
/// the origin.
({
  Float32List positions,
  Float32List normals,
  Float32List uvs,
  Float32List colors,
  Uint32List indices,
  Uint32List leafOf,
})
_cloud(int leaves, {double radius = 1.5, int seed = 3}) {
  final rng = math.Random(seed);
  final p = <double>[], n = <double>[], uv = <double>[], c = <double>[];
  final idx = <int>[], leaf = <int>[];
  for (var l = 0; l < leaves; l++) {
    double x, y, z;
    do {
      x = rng.nextDouble() * 2 - 1;
      y = rng.nextDouble() * 2 - 1;
      z = rng.nextDouble() * 2 - 1;
    } while (x * x + y * y + z * z > 1);
    final base = p.length ~/ 3;
    for (final (du, dv) in const [
      (0.0, 0.0),
      (1.0, 0.0),
      (1.0, 1.0),
      (0.0, 1.0),
    ]) {
      p.addAll([x * radius + du * 0.1, y * radius + dv * 0.1, z * radius]);
      n.addAll([0, 0, 1]);
      uv.addAll([du, dv]);
      c.addAll([0.2, 0.6, 0.1, 1]);
    }
    idx.addAll([base, base + 1, base + 2, base, base + 2, base + 3]);
    leaf.addAll([l, l]);
  }
  return (
    positions: Float32List.fromList(p),
    normals: Float32List.fromList(n),
    uvs: Float32List.fromList(uv),
    colors: Float32List.fromList(c),
    indices: Uint32List.fromList(idx),
    leafOf: Uint32List.fromList(leaf),
  );
}

ClusterMesh _foliage(int leaves, {bool voxels = false, int seed = 3}) {
  final c = _cloud(leaves, seed: seed);
  final m = bakeAggregateMesh(
    positions: c.positions,
    normals: c.normals,
    indices: c.indices,
    leafOfTriangle: c.leafOf,
    uvs: c.uvs,
    colors: c.colors,
    voxelFromGrowth: voxels ? 0 : double.infinity,
  );
  // An assembly's far mesh starts at its first voxel level.
  return voxels ? trimToLevel(m, 1) : m;
}

Float32List _translate(double x, double y, double z, [double s = 1]) =>
    Float32List.fromList([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1]);

// --- Views ------------------------------------------------------------------

/// A perspective view from [eye] toward [at] (Z up), [w]x[h] pixels, a 60 degrees
/// vertical field.
VirtualGeometryView _view(
  List<double> eye,
  List<double> at, {
  int w = 160,
  int h = 120,
  double pixelError = 1,
  double softwarePixels = 32,
}) {
  const fov = math.pi / 3;
  final f = 1 / math.tan(fov / 2);
  final aspect = w / h;
  const near = 0.1, far = 2000.0;
  // View: right-handed look-at.
  var fx = at[0] - eye[0], fy = at[1] - eye[1], fz = at[2] - eye[2];
  final fl = math.sqrt(fx * fx + fy * fy + fz * fz);
  fx /= fl;
  fy /= fl;
  fz /= fl;
  var rx = fy * 1 - fz * 0, ry = fz * 0 - fx * 1, rz = fx * 0 - fy * 0;
  var rl = math.sqrt(rx * rx + ry * ry + rz * rz);
  if (rl < 1e-6) {
    rx = 1;
    ry = 0;
    rz = 0;
    rl = 1;
  }
  rx /= rl;
  ry /= rl;
  rz /= rl;
  final ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  final view = Float64List.fromList([
    rx, ux, -fx, 0, //
    ry, uy, -fy, 0,
    rz, uz, -fz, 0,
    -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
    -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
    fx * eye[0] + fy * eye[1] + fz * eye[2],
    1,
  ]);
  final proj = Float64List.fromList([
    f / aspect, 0, 0, 0, //
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, 2 * far * near / (near - far), 0,
  ]);
  final vp = Float64List(16);
  for (var c = 0; c < 4; c++) {
    for (var r = 0; r < 4; r++) {
      var s = 0.0;
      for (var k = 0; k < 4; k++) {
        s += proj[k * 4 + r] * view[c * 4 + k];
      }
      vp[c * 4 + r] = s;
    }
  }
  return VirtualGeometryView(
    viewProjection: vp,
    eyeX: eye[0],
    eyeY: eye[1],
    eyeZ: eye[2],
    width: w,
    height: h,
    projectionScale: h / (2 * math.tan(fov / 2)),
    pixelError: pixelError,
    softwarePixels: softwarePixels,
  );
}

// --- Checks -----------------------------------------------------------------

/// The first cluster of level 0 that is not covered exactly once by [selected],
/// or null.
int? _exactCoverFailure(ClusterMesh mesh, Set<int> selected) {
  final g = mesh.groups;
  final memberOf = Int32List(mesh.clusters.length)
    ..fillRange(0, mesh.clusters.length, -1);
  for (var k = 0; k < g.length; k++) {
    for (var i = 0; i < g.clusterCount[k]; i++) {
      memberOf[g.clusters[g.clusterStart[k] + i]] = k;
    }
  }
  final lo = <int, int>{}, hi = <int, int>{};
  (int, int) count(int c) {
    if (lo.containsKey(c)) return (lo[c]!, hi[c]!);
    final own = selected.contains(c) ? 1 : 0;
    final k = memberOf[c];
    var a = 0, b = 0;
    if (k >= 0 && g.outputCount[k] > 0) {
      a = 1 << 30;
      b = -1;
      for (var i = 0; i < g.outputCount[k]; i++) {
        final (x, y) = count(g.outputs[g.outputStart[k] + i]);
        a = math.min(a, x);
        b = math.max(b, y);
      }
    }
    lo[c] = own + a;
    hi[c] = own + b;
    return (lo[c]!, hi[c]!);
  }

  final start = mesh.levelStart[0], end = start + mesh.levelCount[0];
  for (var c = start; c < end; c++) {
    final (a, b) = count(c);
    if (a != 1 || b != 1) return c;
  }
  return null;
}

/// The clusters [frame] drew of [mesh] for one drawable, local ids.
Set<int> _selectedOf(
  VirtualGeometryTables scene,
  VirtualGeometryFrame frame,
  int mesh,
  int instance,
  int placement,
) {
  final first = scene.meshes[mesh * VirtualGeometryTables.meshTexels * 4]
      .round();
  return {
    for (final d in frame.draws)
      if (d.mesh == mesh && d.instance == instance && d.placement == placement)
        d.cluster - first,
  };
}

void main() {
  final sphere = bakeClusterMesh(
    icosphere(4).positions,
    icosphere(4).indices,
  ).mesh;
  final sheet = bakeClusterMesh(grid(97).positions, grid(97).indices).mesh;
  final leaves = _foliage(1500);
  final voxels = _foliage(1500, voxels: true);

  group('the bake', () {
    for (final (name, mesh) in [
      ('surface (sphere)', sphere),
      ('surface (sheet)', sheet),
      ('foliage', leaves),
      ('voxels', voxels),
    ]) {
      test(
        '$name: errors grow toward the root, spheres nest, levels shrink',
        () {
          final c = mesh.clusters, g = mesh.groups;
          for (var i = 0; i < c.length; i++) {
            if (c.parentError[i].isFinite) {
              expect(
                c.parentError[i],
                greaterThanOrEqualTo(c.lodError[i]),
                reason: 'cluster $i: parent error under its own',
              );
            }
          }
          for (var k = 0; k < g.length; k++) {
            final sx = g.sphere[k * 4], sy = g.sphere[k * 4 + 1];
            final sz = g.sphere[k * 4 + 2], sr = g.sphere[k * 4 + 3];
            for (var i = 0; i < g.clusterCount[k]; i++) {
              final m = g.clusters[g.clusterStart[k] + i];
              final dx = c.lodSphere[m * 4] - sx,
                  dy = c.lodSphere[m * 4 + 1] - sy;
              final dz = c.lodSphere[m * 4 + 2] - sz;
              final reach =
                  math.sqrt(dx * dx + dy * dy + dz * dz) +
                  c.lodSphere[m * 4 + 3];
              expect(
                reach,
                lessThanOrEqualTo(sr * 1.0001 + 1e-5),
                reason: 'group $k does not contain member $m',
              );
              // A member stores its group's sphere and error as its parent's:
              // the numbers the cut compares, the same for every member.
              expect(c.parentError[m], closeTo(g.error[k], 1e-6));
              expect(c.parentSphere[m * 4 + 3], closeTo(sr, 1e-5));
            }
          }
          for (var l = 1; l < mesh.levels; l++) {
            expect(
              mesh.levelTriangleCount(l),
              lessThan(mesh.levelTriangleCount(l - 1)),
              reason: 'level $l is not simpler than level ${l - 1}',
            );
            expect(
              mesh.levelError[l],
              greaterThanOrEqualTo(mesh.levelError[l - 1]),
            );
          }
        },
      );
    }
  });

  group('leaves and voxels stay within their limits', () {
    double radius(ClusterMesh m) {
      final b = m.bounds;
      final dx = b.max.x - b.min.x, dy = b.max.y - b.min.y;
      final dz = b.max.z - b.min.z;
      return math.sqrt(dx * dx + dy * dy + dz * dz) / 2;
    }

    test('a cloud\'s leaves and voxels grow no larger than asked for', () {
      final cloud = VirtualGeometryTestScenes.cloud(1500);
      final m = bakeAggregateMesh(
        positions: cloud.positions,
        normals: cloud.normals,
        indices: cloud.indices,
        leafOfTriangle: cloud.leafOf,
        uvs: cloud.uvs,
        colors: cloud.colors,
        maxGrowth: 2,
        maxVoxelShare: 0.2,
        voxelFromGrowth: 1.5,
      );
      // The largest leaf triangle at level 0, and at every level after (a
      // leaf's are its card's two): never past the growth squared.
      double largest(int l) {
        final idx = m.levelIndices(l);
        var big = 0.0;
        for (var i = 0; i < idx.length; i += 3) {
          final a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
          final p = m.positions;
          final ux = p[b] - p[a],
              uy = p[b + 1] - p[a + 1],
              uz = p[b + 2] - p[a + 2];
          final vx = p[c] - p[a],
              vy = p[c + 1] - p[a + 1],
              vz = p[c + 2] - p[a + 2];
          final cx = uy * vz - uz * vy, cy = uz * vx - ux * vz;
          final cz = ux * vy - uy * vx;
          big = math.max(big, 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz));
        }
        return big;
      }

      final base = largest(0);
      final limit = 2 * 2 * 1.01;
      for (var l = 1; l < m.levels; l++) {
        expect(largest(l), lessThanOrEqualTo(base * limit), reason: 'level $l');
      }
      final cells = [
        for (var b = 0; b < m.bricks!.length; b++) m.bricks!.origin[b * 4 + 3],
      ];
      expect(cells.reduce(math.max), lessThanOrEqualTo(0.2 * radius(m)));
    });
  });

  group('the cut', () {
    for (final (name, mesh) in [
      ('surface (sphere)', sphere),
      ('surface (sheet)', sheet),
      ('foliage', leaves),
      ('voxels', voxels),
    ]) {
      test('$name: an exact cover of the DAG from every distance', () {
        final scene = VirtualGeometryTables();
        final id = scene.addMesh(mesh);
        scene.addInstance(_translate(0, 0, 0), mesh: id);
        final ref = VirtualGeometryReference(scene);
        for (final d in const [0.5, 2.0, 6.0, 20.0, 80.0, 400.0]) {
          for (final tau in const [0.5, 1.0, 4.0]) {
            final view = _view(
              [d, 0.3 * d, 0.2 * d],
              [0, 0, 0],
              pixelError: tau,
            );
            final frame = ref.run(view);
            // The cover is of the whole DAG: the frustum's culling is put
            // back (a culled cluster is one the cut chose).
            final chosen = _selectedOf(scene, frame, id, 0, -1);
            final all = _cutIgnoringFrustum(scene, ref, view, id);
            expect(chosen.difference(all), isEmpty);
            expect(
              _exactCoverFailure(mesh, all),
              isNull,
              reason: '$name at $d m, the pixel error $tau',
            );
          }
        }
      });
    }

    test('a scaled instance cuts as its mesh would at the scaled distance', () {
      final scene = VirtualGeometryTables();
      final id = scene.addMesh(sheet);
      scene.addInstance(_translate(0, 0, 0, 2), mesh: id);
      final ref = VirtualGeometryReference(scene);
      final big = ref.run(_view([40, 12, 8], [10, 10, 0]));
      final scene2 = VirtualGeometryTables();
      final id2 = scene2.addMesh(sheet);
      scene2.addInstance(_translate(0, 0, 0), mesh: id2);
      final small = VirtualGeometryReference(
        scene2,
      ).run(_view([20, 6, 4], [5, 5, 0]));
      int levelSum(VirtualGeometryTables s, VirtualGeometryFrame f) {
        var sum = 0;
        for (final d in f.draws) {
          sum += sheet.clusters.level[d.cluster];
        }
        return sum;
      }

      expect(big.draws.length, small.draws.length);
      expect(levelSum(scene, big), levelSum(scene2, small));
    });
  });

  group('assemblies', () {
    // Nine placements of one part, with the far mesh over them.
    final scene = VirtualGeometryTables();
    final placements = Float32List(9 * 16);
    for (var k = 0; k < 9; k++) {
      placements.setRange(
        k * 16,
        k * 16 + 16,
        _translate((k % 3 - 1) * 0.3, (k ~/ 3 - 1) * 0.3, 0, 0.2),
      );
    }
    final assembly = VirtualGeometryTestScenes.addAssembly(
      scene,
      leaves,
      placements,
    );
    scene.addInstance(_translate(0, 0, 0), assembly: assembly);
    final ref = VirtualGeometryReference(scene);
    final farId = scene
        .assemblies[assembly * VirtualGeometryTables.assemblyTexels * 4 + 1]
        .round();
    final farFirst = scene.meshes[farId * VirtualGeometryTables.meshTexels * 4]
        .round();
    final farCount = scene
        .meshes[farId * VirtualGeometryTables.meshTexels * 4 + 1]
        .round();

    test('every part of the cloud is drawn exactly once, at any distance', () {
      var sawBoth = false;
      for (final d in const [0.4, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0, 120.0]) {
        for (final tau in const [1.0, 4.0]) {
          final view = _view([d, 0.2, 0.1], [0, 0, 0], pixelError: tau);
          final frame = ref.run(view);
          final where = 'at $d m, the pixel error $tau';
          // A part is drawn exactly where its group is too coarse.
          final m = Float64List.fromList([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
          var parts = 0;
          for (var k = 0; k < 9; k++) {
            final o = k * VirtualGeometryTables.placementTexels * 4;
            final (x, y, z, r) = VirtualGeometryReference.sphere(
              m,
              scene.placements,
              o + 16,
            );
            final coarse =
                VirtualGeometryReference.projected(
                  view,
                  scene.placements[o + 20],
                  x,
                  y,
                  z,
                  r,
                ) >
                tau;
            final drawn = frame.draws.any((x) => x.placement == k);
            final culled = !frame.drawables.any((x) => x.placement == k);
            if (!culled || !coarse) {
              expect(drawn, coarse, reason: 'part $k $where');
            }
            if (drawn) parts++;
          }
          // Every path through the far mesh draws one cluster where its group
          // is fine enough, and none where the parts are drawn.
          final selected = {
            for (final x in frame.draws)
              if (x.mesh == farId) x.cluster - farFirst,
          };
          final cloud = _farOf(scene, farId);
          final failure = _coverFailure(cloud, selected, (c) {
            final o = (farFirst + c) * VirtualGeometryTables.clusterTexels * 4;
            final (x, y, z, r) = VirtualGeometryReference.sphere(
              m,
              scene.clusters,
              o + 4,
            );
            return VirtualGeometryReference.projected(
                      view,
                      scene.clusters[o + 12],
                      x,
                      y,
                      z,
                      r,
                    ) <=
                    tau
                ? 1
                : 0;
          });
          expect(failure, isNull, reason: 'cloud cluster $failure $where');
          if (parts > 0 && selected.isNotEmpty) sawBoth = true;
        }
      }
      expect(sawBoth, isTrue, reason: 'never a mix of parts and cloud');
      expect(farCount, greaterThan(0));
    });

    test('parts give way to the cloud going away, and are gone far off', () {
      var last = 1 << 30;
      for (var d = 0.3; d < 2000; d *= 1.2) {
        final frame = ref.run(_view([d, 0, 0], [0, 0, 0]));
        final parts = frame.assemblyParts[0] ?? 0;
        expect(parts, lessThanOrEqualTo(last), reason: 'more parts at $d m');
        last = parts;
      }
      expect(last, 0);
    });
  });

  group('packing', () {
    test('the tables hold the meshes as they are', () {
      final scene = VirtualGeometryTables();
      scene.addMesh(sphere);
      final id = scene.addMesh(leaves, material: 0);
      final m = id * VirtualGeometryTables.meshTexels * 4;
      final firstCluster = scene.meshes[m].round();
      final firstVertex = VirtualGeometryTables.unpackIndex(
        scene.meshes[m + 2],
      );
      final firstTri = VirtualGeometryTables.unpackIndex(scene.meshes[m + 3]);
      expect(firstCluster, sphere.clusters.length);
      // (Each vertex once, or nearly: one out of a triangle's reach again.)
      expect(
        firstVertex,
        inInclusiveRange(sphere.vertexCount, sphere.vertexCount * 1.02),
      );
      expect(firstTri, sphere.indices.length ~/ 3);
      expect(scene.meshes[m + 1].round(), leaves.clusters.length);
      // A cluster's triangles are its indices.
      for (final c in [
        0,
        leaves.clusters.length ~/ 2,
        leaves.clusters.length - 1,
      ]) {
        final o = (firstCluster + c) * VirtualGeometryTables.clusterTexels * 4;
        final t0 = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]);
        expect(t0, firstTri + leaves.clusters.firstIndex[c] ~/ 3);
        expect(
          scene.clusters[o + 15].round(),
          leaves.clusters.indexCount[c] ~/ 3,
        );
        for (var k = 0; k < 3; k++) {
          final v = leaves.indices[leaves.clusters.firstIndex[c] + k] * 3;
          expect(
            scene.cornerOf(id, t0, k).y,
            closeTo(leaves.positions[v + 1], 5e-5),
          );
        }
        expect(scene.clusters[o + 12], leaves.clusters.lodError[c]);
      }
      // Every triangle's corners decode to its mesh's vertices: position,
      // uv, normal (to 12 bits), color (to 8).
      for (var t = 0; t < leaves.indices.length ~/ 3; t += 7) {
        for (var k = 0; k < 3; k++) {
          final v = leaves.indices[t * 3 + k];
          final c = scene.cornerOf(id, firstTri + t, k);
          expect(c.x, closeTo(leaves.positions[v * 3], 5e-5));
          expect(c.z, closeTo(leaves.positions[v * 3 + 2], 5e-5));
          expect(c.u, closeTo(leaves.uvs![v * 2], 2e-4));
          expect(c.v, closeTo(leaves.uvs![v * 2 + 1], 2e-5));
          expect(c.nz, closeTo(leaves.normals[v * 3 + 2], 2e-3));
          expect(c.g, closeTo(leaves.colors![v * 4 + 1], 1 / 255));
        }
      }
      // A vertex id past 2^24 (where a float's value stops counting by
      // ones) comes back exact.
      for (final id in [0, 1, (1 << 24) + 1, (1 << 26) + 3, (1 << 30) + 7]) {
        expect(
          VirtualGeometryTables.unpackIndex(
            VirtualGeometryTables.packIndex(id),
          ),
          id,
        );
      }
    });
  });

  test('a voxel packs as one vertex, its triangles naming its corners', () {
    final scene = VirtualGeometryTables();
    final leaves = scene.addMaterial(
      const VirtualGeometryMaterial(doubleSided: true),
    );
    final id = scene.addMesh(voxels, material: leaves);
    final bricks = voxels.bricks!;
    expect(scene.vertexCount, bricks.halfSize.length);
    final first = VirtualGeometryTables.unpackIndex(
      scene.meshes[id * VirtualGeometryTables.meshTexels * 4 + 3],
    );
    for (var t = 0; t < voxels.indices.length ~/ 3; t += 13) {
      expect(scene.isVoxel(first + t), isTrue);
      expect(
        scene.voxelHalfSizeOf(id, first + t),
        closeTo(bricks.halfSize[t ~/ 2], 1e-5),
      );
      for (var k = 0; k < 3; k++) {
        final v = voxels.indices[t * 3 + k];
        final c = scene.cornerOf(id, first + t, k);
        expect(
          scene.voxelCornerOf(first + t, k),
          (t.isEven ? const [0, 1, 2] : const [0, 2, 3])[k],
        );
        expect(c.u, closeTo(voxels.uvs![v * 2], 2e-4));
        expect(c.x, closeTo(voxels.positions[v * 3], 5e-5));
        expect(c.v, closeTo(voxels.uvs![v * 2 + 1], 2e-5));
      }
    }
  });

  group('software visibility', () {
    test('every pixel\'s nearest triangle is in the visible list', () {
      final scene = VirtualGeometryTables();
      final material = scene.addMaterial(
        VirtualGeometryMaterial(doubleSided: true),
      );
      final ball = scene.addMesh(sphere, material: material);
      final cloud = scene.addMesh(leaves, material: material);
      // Spheres one behind another along the view, and a small one (instance 4)
      // wholly behind the first.
      for (var k = 0; k < 4; k++) {
        scene.addInstance(_translate(-k * 2.5, k * 0.4, 0, 1), mesh: ball);
      }
      scene.addInstance(_translate(-3, 0, 0, 0.5), mesh: ball);
      scene.addInstance(_translate(1.5, -0.8, 0.6), mesh: cloud); // instance 5
      final ref = VirtualGeometryReference(scene);
      final view = _view([6, 0, 0.3], [0, 0, 0], softwarePixels: 1e9);
      final frame = ref.run(view);
      expect(frame.hardwareTriangles, 0);
      final listed = {
        for (final v in frame.visible) (v.instance, v.placement, v.triangle),
      };
      final nearest = _bruteForce(scene, ref, view, frame);
      var pixels = 0;
      for (final t in nearest) {
        if (t == null) continue;
        pixels++;
        expect(
          listed.contains(t),
          isTrue,
          reason: 'a pixel\'s nearest $t is missing',
        );
      }
      expect(pixels, greaterThan(200));
      // And the list is the visible set, not everything drawn.
      // ignore: avoid_print
      print(
        'visible ${frame.visible.length} of ${frame.softwareTriangles} '
        'software triangles; pixels covered $pixels',
      );
      // What is wholly hidden lists nothing; overall, the list is what is
      // seen - about the front halves - not everything drawn.
      expect(frame.visible.where((v) => v.instance == 4), isEmpty);
      expect(frame.draws.where((d) => d.instance == 4), isNotEmpty);
      expect(frame.visible.length, lessThan(frame.softwareTriangles * 0.8));
    });

    test('draws the back of a triangle only for a double sided material', () {
      final card = bakeClusterMesh(
        Float32List.fromList([0, -1, -1, 0, 1, -1, 0, 1, 1]),
        Uint32List.fromList([0, 1, 2]),
      ).mesh;
      int seen({required bool doubleSided, required double from}) {
        final scene = VirtualGeometryTables();
        final material = scene.addMaterial(
          VirtualGeometryMaterial(doubleSided: doubleSided),
        );
        scene.addInstance(
          _translate(0, 0, 0),
          mesh: scene.addMesh(card, material: material),
        );
        final view = _view([from, 0, 0.3], [0, 0, 0], softwarePixels: 1e9);
        final frame = VirtualGeometryReference(scene).run(view);
        return frame.visible.length;
      }

      for (final from in [6.0, -6.0]) {
        expect(seen(doubleSided: true, from: from), 1);
      }
      expect(
        seen(doubleSided: false, from: 6) + seen(doubleSided: false, from: -6),
        1,
      );
    });

    test('a masked triangle does not hide what is behind its cut-out', () {
      // Two leaf cards, one behind the other; the front one's left half cut.
      final scene = VirtualGeometryTables();
      final half = scene.addMaterial(
        VirtualGeometryMaterial(
          mask: scene.addMask(
            Uint8List.fromList([0, 0, 0, 0, 0, 0, 0, 255]),
            2,
            1,
            side: 2,
          ),
        ),
      );
      ClusterMesh card(double x) {
        final p = Float32List.fromList([
          x,
          -1,
          -1,
          x,
          1,
          -1,
          x,
          1,
          1,
          x,
          -1,
          1,
        ]);
        final uv = Float32List.fromList([0, 0, 1, 0, 1, 1, 0, 1]);
        final idx = Uint32List.fromList([0, 1, 2, 0, 2, 3]);
        return bakeClusterMesh(p, idx, uvs: uv).mesh;
      }

      final front = scene.addMesh(card(1), material: half);
      final back = scene.addMesh(card(0));
      scene
        ..addInstance(_translate(0, 0, 0), mesh: front)
        ..addInstance(_translate(0, 0, 0), mesh: back);
      final frame = VirtualGeometryReference(
        scene,
      ).run(_view([20, 0, 0], [0, 0, 0], softwarePixels: 1e9));
      // The back card shows through the front's cut half: listed.
      expect(frame.visible.any((v) => v.instance == 1), isTrue);
      expect(frame.visible.any((v) => v.instance == 0), isTrue);
    });
  });

  test('a far wood is seen as its voxels', () {
    final scene = VirtualGeometryTestScenes.wood();
    final frame = VirtualGeometryReference(
      scene,
    ).run(VirtualGeometryTestScenes.view(const [60, 30, 20], const [0, 20, 4]));
    expect(frame.assemblyParts.values.where((n) => n == 0), isNotEmpty);
    // The voxels open to squares that cover pixels.
    expect(frame.visible, isNotEmpty);
    final covered = frame.depth.where((d) => d.isFinite).length;
    expect(covered, greaterThan(500));
  });

  group('hierarchical culling', () {
    test('a node\'s subtree is one run of items (the overflow fallback)', () {
      final scene = VirtualGeometryTestScenes.wood();
      final nodes = scene.nodes, items = scene.items;
      Set<int> under(int n) {
        final o = n * VirtualGeometryTables.nodeTexels * 4;
        final first = nodes[o + 9].round(), count = nodes[o + 10].round();
        if (nodes[o + 11] > 0.5) {
          return {for (var i = first; i < first + count; i++) items[i].round()};
        }
        return {for (var c = first; c < first + count; c++) ...under(c)};
      }

      for (var n = 0; n < scene.nodeCount; n++) {
        final o = n * VirtualGeometryTables.nodeTexels * 4;
        final f = nodes[o + 12].round(), c = nodes[o + 13].round();
        expect(
          {for (var i = f; i < f + c; i++) items[i].round()},
          under(n),
          reason: 'node $n',
        );
      }
    });

    for (final (name, build, eyes) in [
      (
        'spheres',
        VirtualGeometryTestScenes.spheres,
        const [
          [12.0, 0.0, 2.0],
          [40.0, 10.0, 8.0],
        ],
      ),
      (
        'terrain',
        VirtualGeometryTestScenes.terrain,
        const [
          [0.0, 0.0, 3.0],
          [120.0, 80.0, 60.0],
        ],
      ),
      (
        'wood',
        VirtualGeometryTestScenes.wood,
        const [
          [0.0, -6.0, 5.0],
          [60.0, 30.0, 20.0],
          [600.0, 300.0, 200.0],
        ],
      ),
    ]) {
      test('$name: the descent selects exactly what a flat scan does', () {
        final scene = build();
        final ref = VirtualGeometryReference(scene);
        for (final eye in eyes) {
          for (final tau in const [1.0, 2.0, 4.0]) {
            final view = VirtualGeometryTestScenes.view(eye, [
              0,
              20,
              2,
            ], pixelError: tau);
            ref.hierarchy = false;
            final flat = ref.run(view);
            ref.hierarchy = true;
            final tree = ref.run(view);
            final where = '$name from $eye, the pixel error $tau';
            Set<(int, int, int, bool)> keys(VirtualGeometryFrame f) => {
              for (final d in f.draws)
                (d.instance, d.placement, d.cluster, d.software),
            };
            expect(keys(tree), keys(flat), reason: where);
            expect(
              tree.drawables.length,
              lessThanOrEqualTo(flat.drawables.length),
              reason: where,
            );
            expect(tree.assemblyParts, flat.assemblyParts, reason: where);
          }
        }
        // ignore: avoid_print
        print(
          '$name: the descent opened ${ref.lastNodes} nodes for '
          '${scene.clusterCount} clusters, ${scene.placementCount} placements',
        );
      });
    }
  });

  group('the GPU check\'s scenes', () {
    for (final (name, build, eyes) in [
      (
        'spheres',
        VirtualGeometryTestScenes.spheres,
        const [
          [12.0, 0.0, 2.0],
          [40.0, 10.0, 8.0],
        ],
      ),
      (
        'terrain',
        VirtualGeometryTestScenes.terrain,
        const [
          [0.0, 0.0, 3.0],
          [120.0, 80.0, 60.0],
        ],
      ),
      (
        'wood',
        VirtualGeometryTestScenes.wood,
        const [
          [0.0, -6.0, 5.0],
          [60.0, 30.0, 20.0],
          [600.0, 300.0, 200.0],
        ],
      ),
    ]) {
      test('$name: drawables and visible lists are consistent', () {
        final scene = build();
        final ref = VirtualGeometryReference(scene);
        for (final eye in eyes) {
          final frame = ref.run(
            VirtualGeometryTestScenes.view(eye, [0, 20, 2]),
          );
          expect(frame.draws, isNotEmpty, reason: '$name from $eye');
          // Every drawn cluster belongs to a listed drawable.
          final keys = {
            for (final d in frame.drawables) (d.instance, d.placement),
          };
          for (final d in frame.draws) {
            expect(keys.contains((d.instance, d.placement)), isTrue);
          }
          // An assembly's far mesh is always drawable.
          for (final i in frame.assemblyParts.keys) {
            expect(
              frame.drawables.any((d) => d.instance == i && d.placement < 0),
              isTrue,
            );
          }
        }
      });
    }
  });
}

/// The cut with the frustum put back: every cluster the crack-free rule
/// selects, culled or not.
Set<int> _cutIgnoringFrustum(
  VirtualGeometryTables scene,
  VirtualGeometryReference ref,
  VirtualGeometryView view,
  int mesh,
) {
  final mo = mesh * VirtualGeometryTables.meshTexels * 4;
  final first = scene.meshes[mo].round(), n = scene.meshes[mo + 1].round();
  final m = Float64List.fromList([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
  final out = <int>{};
  final c = scene.clusters;
  for (var k = first; k < first + n; k++) {
    final o = k * VirtualGeometryTables.clusterTexels * 4;
    final parent = c[o + 13], own = c[o + 12];
    if (parent < VirtualGeometryTables.infiniteError) {
      final (x, y, z, r) = VirtualGeometryReference.sphere(m, c, o + 8);
      if (VirtualGeometryReference.projected(view, parent, x, y, z, r) <=
          view.pixelError) {
        continue;
      }
    }
    if (own > 0) {
      final (x, y, z, r) = VirtualGeometryReference.sphere(m, c, o + 4);
      if (VirtualGeometryReference.projected(view, own, x, y, z, r) >
          view.pixelError) {
        continue;
      }
    }
    out.add(k - first);
  }
  return out;
}

/// An independent z-buffer: every drawn cluster's triangles at pixel centers,
/// nearest first, each pixel's triangle as (instance, placement, triangle).
List<(int, int, int)?> _bruteForce(
  VirtualGeometryTables scene,
  VirtualGeometryReference ref,
  VirtualGeometryView view,
  VirtualGeometryFrame frame,
) {
  final w = view.width, h = view.height;
  final best = Float64List(w * h)..fillRange(0, w * h, double.infinity);
  final who = List<(int, int, int)?>.filled(w * h, null);
  final vp = view.viewProjection;
  for (final d in frame.draws) {
    final io = d.instance * VirtualGeometryTables.instanceTexels * 4;
    final m = Float64List.fromList([
      for (var k = 0; k < 12; k++) scene.instances[io + k],
    ]);
    final mat =
        scene.materials[scene
            .meshes[d.mesh * VirtualGeometryTables.meshTexels * 4 + 4]
            .round()];
    final o = d.cluster * VirtualGeometryTables.clusterTexels * 4;
    final first = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]),
        n = scene.clusters[o + 15].round();
    for (var t = first; t < first + n; t++) {
      final sx = <double>[],
          sy = <double>[],
          cw = <double>[],
          u = <double>[],
          v = <double>[];
      for (var k = 0; k < 3; k++) {
        final corner = scene.cornerOf(d.mesh, t, k);
        final p = [corner.x, corner.y, corner.z];
        u.add(corner.u);
        v.add(corner.v);
        final wx = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
        final wy = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
        final wz = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
        final x = vp[0] * wx + vp[4] * wy + vp[8] * wz + vp[12];
        final y = vp[1] * wx + vp[5] * wy + vp[9] * wz + vp[13];
        final ww = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
        sx.add((x / ww * 0.5 + 0.5) * w);
        sy.add((0.5 - y / ww * 0.5) * h);
        cw.add(ww);
      }
      if (cw.any((c) => c < view.near)) continue;
      final x0 = math.max(0, sx.reduce(math.min).floor());
      final x1 = math.min(w - 1, sx.reduce(math.max).ceil());
      final y0 = math.max(0, sy.reduce(math.min).floor());
      final y1 = math.min(h - 1, sy.reduce(math.max).ceil());
      for (var py = y0; py <= y1; py++) {
        for (var px = x0; px <= x1; px++) {
          final x = px + 0.5, y = py + 0.5;
          final area =
              (sx[1] - sx[0]) * (sy[2] - sy[0]) -
              (sy[1] - sy[0]) * (sx[2] - sx[0]);
          if (area.abs() < 1e-12) continue;
          final b0 =
              ((sx[1] - x) * (sy[2] - y) - (sy[1] - y) * (sx[2] - x)) / area;
          final b1 =
              ((sx[2] - x) * (sy[0] - y) - (sy[2] - y) * (sx[0] - x)) / area;
          final b2 = 1 - b0 - b1;
          if (b0 < 0 || b1 < 0 || b2 < 0) continue;
          final q0 = b0 / cw[0], q1 = b1 / cw[1], q2 = b2 / cw[2];
          final dist = 1 / (q0 + q1 + q2);
          if (mat.mask >= 0 &&
              !scene.maskAt(
                mat.mask,
                (q0 * u[0] + q1 * u[1] + q2 * u[2]) * dist,
                (q0 * v[0] + q1 * v[1] + q2 * v[2]) * dist,
              )) {
            continue;
          }
          final at = py * w + px;
          if (dist < best[at]) {
            best[at] = dist;
            who[at] = (d.instance, d.placement, t);
          }
        }
      }
    }
  }
  return who;
}

/// The finest clusters of [mesh] and their parents, from the packed tables.
({List<int> finest, Map<int, List<int>> parents}) _farOf(
  VirtualGeometryTables scene,
  int mesh,
) {
  final mo = mesh * VirtualGeometryTables.meshTexels * 4;
  final first = scene.meshes[mo].round(), n = scene.meshes[mo + 1].round();
  final c = scene.clusters;
  // A cluster's parents: the clusters whose lod sphere and error are its
  // parent sphere and error (its group's outputs).
  String key(int o) => [for (var k = 0; k < 4; k++) c[o + k]].join(',');
  final byLod = <String, List<int>>{};
  for (var k = 0; k < n; k++) {
    final o = (first + k) * VirtualGeometryTables.clusterTexels * 4;
    (byLod['${key(o + 4)}|${c[o + 12]}'] ??= []).add(k);
  }
  final parents = <int, List<int>>{};
  final hasChild = <int>{};
  for (var k = 0; k < n; k++) {
    final o = (first + k) * VirtualGeometryTables.clusterTexels * 4;
    if (c[o + 13] >= VirtualGeometryTables.infiniteError) {
      parents[k] = [];
      continue;
    }
    final p = byLod['${key(o + 8)}|${c[o + 13]}'] ?? [];
    parents[k] = p;
    hasChild.addAll(p);
  }
  return (
    finest: [
      for (var k = 0; k < n; k++)
        if (!hasChild.contains(k)) k,
    ],
    parents: parents,
  );
}

/// The first finest cluster whose every path to a root does not cross
/// exactly [want] selected clusters, or null.
int? _coverFailure(
  ({List<int> finest, Map<int, List<int>> parents}) dag,
  Set<int> selected,
  int Function(int cluster) want,
) {
  final lo = <int, int>{}, hi = <int, int>{};
  (int, int) count(int c) {
    if (lo.containsKey(c)) return (lo[c]!, hi[c]!);
    final own = selected.contains(c) ? 1 : 0;
    final ps = dag.parents[c]!;
    var a = 0, b = 0;
    if (ps.isNotEmpty) {
      a = 1 << 30;
      b = -1;
      for (final p in ps) {
        final (x, y) = count(p);
        a = math.min(a, x);
        b = math.max(b, y);
      }
    }
    lo[c] = own + a;
    hi[c] = own + b;
    return (lo[c]!, hi[c]!);
  }

  for (final c in dag.finest) {
    final (a, b) = count(c);
    final w = want(c);
    if (a != w || b != w) return c;
  }
  return null;
}
