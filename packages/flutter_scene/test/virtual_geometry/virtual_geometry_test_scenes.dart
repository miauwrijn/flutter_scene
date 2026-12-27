import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_trim.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'cluster_test_shapes.dart';

/// The scenes the VirtualGeometry pipeline is checked on - by the Dart tests against
/// first principles, and by the GPU check (`main_virtualGeometry_check.dart`) against
/// [VirtualGeometryReference] - so both look at the same things.
abstract final class VirtualGeometryTestScenes {
  /// [leaves] square leaf cards of two triangles in a ball of [radius] around
  /// the origin.
  static ({
    Float32List positions,
    Float32List normals,
    Float32List uvs,
    Float32List colors,
    Uint32List indices,
    Uint32List leafOf,
  })
  cloud(int leaves, {double radius = 1.5, int seed = 3}) {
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
      // Each card faces its own way.
      final a = rng.nextDouble() * math.pi * 2;
      final ax = math.cos(a), ay = math.sin(a);
      final base = p.length ~/ 3;
      for (final (du, dv) in const [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
      ]) {
        p.addAll([
          x * radius + du * 0.1 * ax,
          y * radius + du * 0.1 * ay,
          z * radius + dv * 0.1,
        ]);
        n.addAll([-ay, ax, 0]);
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

  /// The levels of a cloud of leaves, or with [voxels] those from its first
  /// voxel level on.
  static ClusterMesh foliage(int leaves, {bool voxels = false, int seed = 3}) {
    final c = cloud(leaves, seed: seed);
    final m = bakeAggregateMesh(
      positions: c.positions,
      normals: c.normals,
      indices: c.indices,
      leafOfTriangle: c.leafOf,
      uvs: c.uvs,
      colors: c.colors,
      voxelFromGrowth: voxels ? 0 : double.infinity,
    );
    return voxels ? trimToLevel(m, 1) : m;
  }

  /// Adds [part] placed at [placements] to [scene], with a far mesh baked over
  /// all of them, and returns the assembly's id.
  static int addAssembly(
    VirtualGeometryTables scene,
    ClusterMesh part,
    Float32List placements, {
    int material = 0,
    Float32List? placementShades,
  }) {
    final idx = part.levelIndices(0);
    // The part's pieces (leaves): triangles sharing vertices.
    final parent = List<int>.generate(part.vertexCount, (i) => i);
    int find(int x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    }

    for (var t = 0; t < idx.length; t += 3) {
      final a = find(idx[t]);
      parent[find(idx[t + 1])] = a;
      parent[find(idx[t + 2])] = a;
    }
    final pieceIds = <int, int>{};
    final pieceOf = [
      for (var t = 0; t < idx.length; t += 3)
        pieceIds.putIfAbsent(find(idx[t]), () => pieceIds.length),
    ];
    final n = placements.length ~/ 16;
    final tris = idx.length ~/ 3;
    final remap = <int, int>{};
    for (final v in idx) {
      remap.putIfAbsent(v, () => remap.length);
    }
    final rv = remap.length;
    final pos = Float32List(n * rv * 3), nrm = Float32List(n * rv * 3);
    final uvs = Float32List(n * rv * 2), col = Float32List(n * rv * 4);
    final ind = Uint32List(n * tris * 3);
    final leafOf = Uint32List(n * tris), partOf = Uint32List(n * tris);
    for (var k = 0; k < n; k++) {
      final m = placements.sublist(k * 16, k * 16 + 16);
      remap.forEach((src, dst) {
        final x = part.positions[src * 3], y = part.positions[src * 3 + 1];
        final z = part.positions[src * 3 + 2];
        final o = (k * rv + dst) * 3;
        pos
          ..[o] = m[0] * x + m[4] * y + m[8] * z + m[12]
          ..[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13]
          ..[o + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
        final nx = part.normals[src * 3], ny = part.normals[src * 3 + 1];
        final nz = part.normals[src * 3 + 2];
        nrm
          ..[o] = m[0] * nx + m[4] * ny + m[8] * nz
          ..[o + 1] = m[1] * nx + m[5] * ny + m[9] * nz
          ..[o + 2] = m[2] * nx + m[6] * ny + m[10] * nz;
        final u = part.uvs;
        if (u != null) {
          uvs
            ..[(k * rv + dst) * 2] = u[src * 2]
            ..[(k * rv + dst) * 2 + 1] = u[src * 2 + 1];
        }
        for (var c = 0; c < 4; c++) {
          col[(k * rv + dst) * 4 + c] = part.colors?[src * 4 + c] ?? 1;
        }
      });
      for (var t = 0; t < tris; t++) {
        for (var c = 0; c < 3; c++) {
          ind[(k * tris + t) * 3 + c] = k * rv + remap[idx[t * 3 + c]]!;
        }
        leafOf[k * tris + t] = k * pieceIds.length + pieceOf[t];
        partOf[k * tris + t] = k;
      }
    }
    final cloud = bakeAggregateAssembly(
      positions: pos,
      normals: nrm,
      indices: ind,
      leafOfTriangle: leafOf,
      partOfTriangle: partOf,
      uvs: uvs,
      colors: col,
      voxelFromGrowth: 2,
    );
    final partId = scene.addMesh(part, material: material);
    final farId = scene.addMesh(
      trimToLevel(cloud.mesh, 1),
      material: material,
      finestIsLeaf: false,
    );
    return scene.addAssembly(
      part: partId,
      placements: placements,
      far: farId,
      placementShades: placementShades,
      partGroups: cloud.partGroups,
    );
  }

  static Float32List translate(double x, double y, double z, [double s = 1]) =>
      Float32List.fromList([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1]);

  /// Spheres in rows, one behind another: occlusion and the cut.
  static VirtualGeometryTables spheres() {
    final scene = VirtualGeometryTables();
    final ball = scene.addMesh(
      bakeClusterMesh(icosphere(5).positions, icosphere(5).indices).mesh,
    );
    for (var k = 0; k < 6; k++) {
      for (var j = -2; j <= 2; j++) {
        scene.addInstance(translate(-k * 4.0, j * 3.0, 1, 1.2), mesh: ball);
      }
    }
    return scene;
  }

  /// A large ball in front of a row of small ones wholly behind it (seen
  /// from +x): occlusion's scene - the small ones must be culled, and the
  /// picture must not change.
  static VirtualGeometryTables occluded() {
    final scene = VirtualGeometryTables();
    final ball = scene.addMesh(
      bakeClusterMesh(icosphere(5).positions, icosphere(5).indices).mesh,
    );
    scene.addInstance(translate(0, 0, 1, 4), mesh: ball);
    for (var k = 0; k < 8; k++) {
      scene.addInstance(
        translate(-8.0 - k * 2, (k % 3 - 1) * 1.0, 1, 0.8),
        mesh: ball,
      );
    }
    return scene;
  }

  /// A terrain of 130k triangles, whose cut mixes levels.
  static VirtualGeometryTables terrain() {
    final scene = VirtualGeometryTables();
    final g = grid(257, amplitude: 6, size: 200);
    final sheet = scene.addMesh(bakeClusterMesh(g.positions, g.indices).mesh);
    scene.addInstance(translate(-100, -100, 0), mesh: sheet);
    return scene;
  }

  /// A grid of [trees] assemblies, each one part placed 64 times.
  static VirtualGeometryTables wood({int trees = 64, bool masked = true}) {
    final scene = VirtualGeometryTables();
    final leaves = scene.addMaterial(_leafMaterial(scene, masked: masked));
    final rng = math.Random(11);
    final placements = Float32List(64 * 16);
    for (var k = 0; k < 64; k++) {
      double x, y, z;
      do {
        x = rng.nextDouble() * 2 - 1;
        y = rng.nextDouble() * 2 - 1;
        z = rng.nextDouble() * 2 - 1;
      } while (x * x + y * y + z * z > 1);
      placements.setRange(
        k * 16,
        k * 16 + 16,
        translate(x * 1.2, y * 1.2, z * 1.2, 0.3),
      );
    }
    final assembly = addAssembly(
      scene,
      foliage(60, seed: 7),
      placements,
      material: leaves,
    );
    final side = math.sqrt(trees).ceil();
    for (var k = 0; k < trees; k++) {
      scene.addInstance(
        translate((k % side) * 6.0 - side * 3, (k ~/ side) * 6.0, 4),
        assembly: assembly,
      );
    }
    return scene;
  }

  /// A terrain of a quarter million triangles with a field of spheres and
  /// [trees] assemblies on it.
  static VirtualGeometryTables landscape({int trees = 400}) {
    final scene = VirtualGeometryTables();
    // The terrain: z = its height, the scene's ground.
    final g = grid(361, amplitude: 9, size: 400);
    final ground = scene.addMesh(bakeClusterMesh(g.positions, g.indices).mesh);
    scene.addInstance(translate(-200, -200, -2), mesh: ground);
    final height = landscapeHeight;

    // Big meshes: dense spheres in a row along +x.
    final ball = scene.addMesh(
      bakeClusterMesh(icosphere(7).positions, icosphere(7).indices).mesh,
    );
    for (var k = 0; k < 8; k++) {
      final x = 20.0 + k * 14, y = -30.0;
      scene.addInstance(translate(x, y, height(x, y) + 4, 5), mesh: ball);
    }
    // The wood.
    if (trees == 0) return scene;
    final leaves = scene.addMaterial(_leafMaterial(scene));
    final rng = math.Random(11);
    final placements = Float32List(64 * 16);
    final shades = Float32List(64);
    for (var k = 0; k < 64; k++) {
      double x, y, z;
      do {
        x = rng.nextDouble() * 2 - 1;
        y = rng.nextDouble() * 2 - 1;
        z = rng.nextDouble() * 2 - 1;
      } while (x * x + y * y + z * z > 1);
      placements.setRange(
        k * 16,
        k * 16 + 16,
        translate(x * 1.2, y * 1.2, z * 1.2, 0.3),
      );
      // Darker toward the bottom.
      shades[k] = 0.45 + 0.55 * ((z + 1) / 2);
    }
    final assembly = addAssembly(
      scene,
      foliage(60, seed: 7),
      placements,
      material: leaves,
      placementShades: shades,
    );
    final side = math.sqrt(trees).ceil();
    for (var k = 0; k < trees; k++) {
      final x = (k % side) * 7.0 - side * 3.5 + rng.nextDouble() * 3;
      final y = (k ~/ side) * 7.0 + 10 + rng.nextDouble() * 3;
      scene.addInstance(translate(x, y, height(x, y) + 4), assembly: assembly);
    }
    return scene;
  }

  /// The height of that terrain at (x, y).
  static double landscapeHeight(double x, double y) {
    final u = (x + 200) / 400, v = (y + 200) / 400;
    return -2 + 9 * math.sin(u * math.pi * 2) * math.cos(v * math.pi * 2);
  }

  static VirtualGeometryMaterial _leafMaterial(
    VirtualGeometryTables scene, {
    bool masked = true,
  }) {
    if (!masked) return const VirtualGeometryMaterial(doubleSided: true);
    const side = 64;
    final image = Uint8List(side * side * 4);
    for (var y = 0; y < side; y++) {
      for (var x = 0; x < side; x++) {
        final u = (x + 0.5) / side, v = (y + 0.5) / side;
        if ((v - 0.5).abs() * 2 <= math.sin(u * math.pi) * 0.9) {
          image[(y * side + x) * 4 + 3] = 255;
        }
      }
    }
    return VirtualGeometryMaterial(
      mask: scene.addMask(image, side, side, side: side),
      doubleSided: true,
    );
  }

  /// A perspective view from [eye] toward [at] (Z up), [w]x[h], 60 degrees high.
  static VirtualGeometryView view(
    List<double> eye,
    List<double> at, {
    int w = 320,
    int h = 240,
    double pixelError = 1,
    double softwarePixels = 8,
  }) {
    const fov = math.pi / 3;
    final f = 1 / math.tan(fov / 2);
    final aspect = w / h;
    const near = 0.1, far = 4000.0;
    var fx = at[0] - eye[0], fy = at[1] - eye[1], fz = at[2] - eye[2];
    final fl = math.sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl;
    fy /= fl;
    fz /= fl;
    var rx = fy, ry = -fx, rz = 0.0;
    var rl = math.sqrt(rx * rx + ry * ry);
    if (rl < 1e-6) {
      rx = 1;
      ry = 0;
      rl = 1;
    }
    rx /= rl;
    ry /= rl;
    rz /= rl;
    final ux = ry * fz - rz * fy,
        uy = rz * fx - rx * fz,
        uz = rx * fy - ry * fx;
    final v = Float64List.fromList([
      rx, ux, -fx, 0, //
      ry, uy, -fy, 0,
      rz, uz, -fz, 0,
      -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      fx * eye[0] + fy * eye[1] + fz * eye[2],
      1,
    ]);
    final p = Float64List.fromList([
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
          s += p[k * 4 + r] * v[c * 4 + k];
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
}
