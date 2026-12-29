import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/bake/foliage_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/foliage_options.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

import 'virtual_geometry_test_scenes.dart';

double _area(Float32List p, List<int> indices) {
  var area = 0.0;
  for (var i = 0; i < indices.length; i += 3) {
    final a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    final ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    final vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    final x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    area += 0.5 * math.sqrt(x * x + y * y + z * z);
  }
  return area;
}

FoliageBakeResult _bake({
  int leaves = 400,
  Float32List? placements,
  FoliageOptions options = const FoliageOptions(),
  double uvOffset = 0,
  int fallbackTriangles = 100000,
}) {
  final cloud = VirtualGeometryTestScenes.cloud(leaves, radius: 0.5);
  return bakeFoliageJob(
    FoliageBakeRequest(
      positions: cloud.positions,
      normals: cloud.normals,
      indices: cloud.indices,
      uvs: Float32List.fromList([for (final c in cloud.uvs) c + uvOffset]),
      colors: cloud.colors,
      placements: placements,
      shades: placements == null
          ? null
          : (Float32List(placements.length ~/ 16)
              ..fillRange(0, placements.length ~/ 16, 1)),
      options: options,
      leafCoverage: 1,
      fallbackTriangles: fallbackTriangles,
    ),
  );
}

Float32List _row(int count) => Float32List.fromList([
  for (var k = 0; k < count; k++)
    ...VirtualGeometryTestScenes.translate(k * 0.8, (k % 3) * 0.3, 0),
]);

void main() {
  test('triangles that share vertices are one leaf', () {
    expect(
      leavesOf(Uint32List.fromList([0, 1, 2, 6, 7, 8, 2, 1, 3, 4, 5, 8]), 9),
      [0, 1, 0, 1],
    );
  });

  test('a leaf too large for a cluster is cut', () {
    final positions = Float32List.fromList([
      for (var i = 0; i <= 300; i++) ...[i * 0.01, 0, 0, i * 0.01, 0.1, 0],
    ]);
    final indices = Uint32List.fromList([
      for (var i = 0; i < 600; i++) ...[i, i + 1, i + 2],
    ]);
    final baked = bakeFoliageJob(
      FoliageBakeRequest(
        positions: positions,
        indices: indices,
        options: const FoliageOptions(),
        leafCoverage: 1,
        fallbackTriangles: 1000,
      ),
    );
    final clusters = baked.mesh.clusters;
    for (var c = 0; c < clusters.length; c++) {
      expect(clusters.indexCount[c], lessThanOrEqualTo(128 * 3));
    }
    expect(
      _area(baked.mesh.positions, baked.mesh.levelIndices(0)),
      closeTo(_area(positions, indices), 1e-4),
    );
  });

  test('texture coordinates do not decide what a voxel is', () {
    List<int> shape(FoliageBakeResult baked) => [
      baked.mesh.levels,
      baked.mesh.clusters.length,
      baked.mesh.bricks!.length,
    ];
    final plain = _bake(), tiled = _bake(uvOffset: 12);
    expect(shape(tiled), shape(plain));
    for (final uv in tiled.mesh.uvs!) {
      expect(uv, inInclusiveRange(12, 13));
    }
    final tables = VirtualGeometryTables();
    final id = tables.addPackedMesh(tiled.packed);
    // The leaves of level 0 come first.
    expect(tables.isVoxel(0), isFalse);
    expect(tables.cornerOf(id, 0, 0).u, closeTo(12, 1e-3));
  });

  test('a finely modeled leaf keeps its texture when it is simplified', () {
    // A disk of 24 triangles, whose texture is a map of its plane.
    const corners = 24;
    final p = <double>[0, 0, 0], uv = <double>[0.5, 0.25];
    final n = <double>[0, 0, 1], indices = <int>[];
    for (var i = 0; i < corners; i++) {
      final a = i / corners * 2 * math.pi;
      p.addAll([math.cos(a) * 0.2, math.sin(a) * 0.1, 0]);
      uv.addAll([0.5 + math.cos(a) * 0.5, 0.25 + math.sin(a) * 0.25]);
      n.addAll([0, 0, 1]);
      indices.addAll([0, 1 + i, 1 + (i + 1) % corners]);
    }
    final mesh = bakeAggregateMesh(
      positions: Float32List.fromList(p),
      normals: Float32List.fromList(n),
      indices: Uint32List.fromList(indices),
      uvs: Float32List.fromList(uv),
      leafOfTriangle: Uint32List(corners),
      simplifyRoot: true,
      maxLevels: 2,
    );
    final simple = mesh.levelIndices(1);
    expect(simple, hasLength(4 * 3));
    for (final v in simple) {
      expect(
        mesh.uvs![v * 2],
        closeTo((0.5 + mesh.positions[v * 3] * 2.5).clamp(0, 1), 1e-3),
      );
      expect(
        mesh.uvs![v * 2 + 1],
        closeTo((0.25 + mesh.positions[v * 3 + 1] * 2.5).clamp(0, 0.5), 1e-3),
      );
    }
  });

  test('voxels are as wide as asked, within what the triangles allow', () {
    double finest(FoliageOptions options) {
      final bricks = _bake(leaves: 4000, options: options).mesh.bricks!;
      return [
        for (var b = 0; b < bricks.length; b++) bricks.origin[b * 4 + 3],
      ].reduce(math.min);
    }

    expect(finest(const FoliageOptions(voxelSize: 0.2)), closeTo(0.2, 1e-6));
    expect(
      finest(const FoliageOptions(voxelSize: 0.001)),
      greaterThan(
        finest(const FoliageOptions(voxelSize: 0.001, voxelsPerTriangle: 1)),
      ),
    );
    expect(
      _bake(
        options: const FoliageOptions(voxelFromGrowth: double.infinity),
      ).mesh.bricks,
      isNull,
    );
  });

  test('faint voxels give their leaves to a fuller one beside them', () {
    // How much of its face each voxel covers.
    List<double> coverage(double least) {
      final bricks = _bake(
        leaves: 4000,
        options: FoliageOptions(
          voxelSize: 0.08,
          voxelsPerTriangle: 1,
          minVoxelCoverage: least,
        ),
      ).mesh.bricks!;
      final voxels = <double>[];
      for (var c = 0; c < bricks.clusterCount.length; c++) {
        if (bricks.clusterCount[c] == 0) continue;
        final from = bricks.clusterVoxel[c];
        final to = c + 1 < bricks.clusterVoxel.length
            ? bricks.clusterVoxel[c + 1]
            : bricks.halfSize.length;
        final cell = bricks.origin[bricks.clusterFirst[c] * 4 + 3];
        for (var i = from; i < to; i++) {
          voxels.add(math.pow(2 * bricks.halfSize[i] / cell, 2).toDouble());
        }
      }
      return voxels;
    }

    double faint(List<double> all) =>
        all.where((c) => c < 0.19).length / all.length;
    final every = coverage(0), merged = coverage(0.2);
    expect(faint(every), greaterThan(0.1));
    expect(faint(merged), lessThan(0.02));
    expect(merged.length, lessThan(every.length));
  });

  test('the errors of a part count for as much as asked', () {
    FoliageBakeResult bake(double scale) => _bake(
      placements: _row(3),
      options: FoliageOptions(partErrorScale: scale),
    );
    final full = bake(1), quarter = bake(0.25);
    final before = full.assembly!.part, after = quarter.assembly!.part;
    expect(after.contentHash, isNot(before.contentHash));
    expect(after.clusters.length, before.clusters.length);
    for (var c = 0; c < after.clusters.length; c++) {
      expect(
        after.clusters.lodError[c],
        closeTo(before.clusters.lodError[c] / 4, 1e-6),
      );
      final parent = before.clusters.parentError[c];
      expect(
        after.clusters.parentError[c],
        parent.isInfinite ? parent : closeTo(parent / 4, 1e-6),
      );
    }
    // When the whole takes over from its parts does not change.
    expect(quarter.assembly!.partGroups, full.assembly!.partGroups);
  });

  group('the simplified mesh', () {
    test('is every leaf where there are few', () {
      final baked = _bake();
      expect(baked.fallback.indices.length, baked.mesh.levelIndices(0).length);
    });

    test('covers as much with fewer leaves', () {
      final placements = _row(6);
      final all = _bake(placements: placements).fallback;
      final some = _bake(
        placements: placements,
        fallbackTriangles: 1200,
      ).fallback;
      expect(some.indices.length / 3, closeTo(1200, 60));
      expect(
        _area(some.positions, some.indices),
        closeTo(_area(all.positions, all.indices), 0.02),
      );
    });
  });

  test('options out of range are refused', () {
    for (final options in const [
      FoliageOptions(maxLeafGrowth: 0.5),
      FoliageOptions(voxelFromGrowth: 3),
      FoliageOptions(voxelSize: 0),
      FoliageOptions(voxelsPerTriangle: 0),
      FoliageOptions(maxVoxelShare: 2),
      FoliageOptions(minExposure: -1),
      FoliageOptions(minVoxelCoverage: 1),
      FoliageOptions(partErrorScale: 0),
      FoliageOptions(trianglesPerCluster: 129),
      FoliageOptions(clustersPerGroup: 1),
    ]) {
      expect(options.validate, throwsArgumentError);
    }
    const FoliageOptions().validate();
    const FoliageOptions(voxelFromGrowth: double.infinity).validate();
  });

  test('its bytes read back as the same foliage', () {
    final baked = _bake(placements: _row(5), fallbackTriangles: 500);
    final bytes = FoliageCodec.encode((
      mesh: baked.mesh,
      assembly: baked.assembly,
      fallback: baked.fallback,
      fallbackError: double.infinity,
    ));
    expect(FoliageCodec.isFoliage(bytes), isTrue);
    final read = FoliageCodec.decode(bytes);
    expect(read.fallbackError, double.infinity);
    expect(read.fallback.positions, baked.fallback.positions);
    expect(read.fallback.indices, baked.fallback.indices);
    expect(read.assembly!.placements, baked.assembly!.placements);
    expect(read.assembly!.partGroups, baked.assembly!.partGroups);
    expect(read.mesh.residentLevel, baked.mesh.residentLevel);
    expect(read.mesh.bricks!.mask, baked.mesh.bricks!.mask);
    expect(read.mesh.bricks!.halfSize, baked.mesh.bricks!.halfSize);
    expect(
      ClusterMeshCodec.encode([read.mesh, read.assembly!.part]),
      ClusterMeshCodec.encode([baked.mesh, baked.assembly!.part]),
    );
    expect(
      () => FoliageCodec.decode(bytes.sublist(0, bytes.length - 9)),
      throwsFormatException,
    );
  });

  group('assemblies in the tables', () {
    int add(VirtualGeometryTables tables, FoliageBakeResult baked) {
      final part = tables.addPackedMesh(baked.packedPart!);
      final far = tables.addPackedMesh(baked.packed, finestIsLeaf: false);
      return tables.addAssembly(
        part: part,
        placements: baked.assembly!.placements,
        far: far,
        placementShades: baked.assembly!.shades,
        partGroups: baked.assembly!.partGroups,
      );
    }

    Set<String> drawn(VirtualGeometryTables tables, int assembly, double from) {
      tables
        ..clearInstances()
        ..addInstance(
          VirtualGeometryTestScenes.translate(0, 0, 0),
          assembly: assembly,
        );
      final frame = VirtualGeometryReference(tables).run(
        VirtualGeometryTestScenes.view([2, from, 1], [2, 0, 0]),
        raster: false,
      );
      return {
        for (final d in frame.draws)
          '${d.placement < 0 ? 'far' : 'part'} '
              '${tables.clusters[d.cluster * VirtualGeometryTables.clusterTexels * 4 + 15]}',
      };
    }

    test('draw parts up close and the far mesh from afar', () {
      final tables = VirtualGeometryTables();
      final id = add(tables, _bake(placements: _row(6)));
      expect(drawn(tables, id, -2), everyElement(startsWith('part')));
      expect(drawn(tables, id, -400), everyElement(startsWith('far')));
      expect(drawn(tables, id, -400), isNotEmpty);
    });

    test('stay what they are when another is removed', () {
      final tables = VirtualGeometryTables();
      final gone = add(tables, _bake(placements: _row(900), leaves: 8));
      final kept = add(tables, _bake(placements: _row(6)));
      final near = drawn(tables, kept, -2), far = drawn(tables, kept, -400);
      expect(tables.placementCount, 906);
      tables
        ..clearInstances()
        ..removeAssembly(gone)
        ..removeAssembly(gone)
        ..compact();
      expect(tables.placementCount, 6);
      expect(drawn(tables, kept, -2), near);
      expect(drawn(tables, kept, -400), far);
      // The freed id comes back.
      final again = add(tables, _bake(placements: _row(3)));
      expect(again, gone);
      expect(tables.assemblyCount, 2);
      expect(drawn(tables, kept, -400), far);
      expect(drawn(tables, again, -2), isNotEmpty);
    });
  });

  group('in pages', () {
    final baked = _bake(leaves: 3000, placements: _row(60));
    final files = encodeClusterPagesJob(
      ClusterPagesRequest(
        baked.mesh,
        pageBytes: 4096,
        fallbackError: baked.fallbackError,
        foliageFallback: baked.fallback,
        assembly: baked.assembly,
      ),
    );
    final index = VirtualGeometryIndex.decode(files['index']!);
    final assembly = index.assembly!;

    test('files read back as what was written', () {
      expect(index.encode(), files['index']);
      expect(index.isFoliage, isTrue);
      expect(index.fallback.indices, baked.fallback.indices);
      expect(assembly.placements, baked.assembly!.placements);
      var count = 1, bricks = index.rootPage.bricks.length;
      for (final (mesh, prefix) in [
        (index.mesh, ''),
        (assembly.part, 'part-'),
      ]) {
        expect(mesh.pages.length, greaterThan(4));
        for (final (p, page) in mesh.pages.indexed.skip(1)) {
          final file = files['$prefix$p'];
          expect(file == null, page.isEmpty);
          if (file == null) continue;
          count++;
          final read = VirtualGeometryIndex.decodePage(mesh, p, file);
          expect(VirtualGeometryIndex.encodePage(read), file);
          bricks += read.bricks.length;
        }
      }
      expect(files, hasLength(count));
      expect(
        bricks,
        baked.mesh.bricks!.length * VirtualGeometryTables.brickWords,
      );
    });

    test('draw everything once, whichever pages are in memory', () {
      final tables = VirtualGeometryTables();
      final farPages = index.mesh.pages, firstPart = farPages.length + 1;
      final part = tables.addStreamedMesh(assembly.part, firstPage: firstPart);
      final far = tables.addStreamedMesh(index.mesh, firstPage: 1);
      tables.addAssembly(
        part: part,
        placements: assembly.placements,
        far: far,
        partGroups: assembly.partGroups,
        firstPage: 1,
        pageOfPlacement: assembly.pageOfPlacement,
      );
      final mesh = baked.mesh, groups = mesh.groups;
      final groupOf = <int, int>{
        for (var g = 0; g < groups.length; g++)
          for (var i = 0; i < groups.clusterCount[g]; i++)
            groups.clusters[groups.clusterStart[g] + i]: g,
      };
      final clustersOfPage = <int, List<int>>{};
      for (final (c, page) in index.mesh.finerPageOf.indexed) {
        (clustersOfPage[page] ??= []).add(c);
      }

      double projected(Float32List rows, int sphere, double error, double eye) {
        final x = rows[sphere] - 24, y = rows[sphere + 1];
        final z = rows[sphere + 2] - eye;
        final distance = math.sqrt(x * x + y * y + z * z) - rows[sphere + 3];
        return error <= 0 ? 0 : error * 800 / math.max(distance, 0.01);
      }

      final random = math.Random(3);
      var parts = 0, clusters = 0, forced = 0;
      for (var round = 0; round < 60; round++) {
        final keep = round < 3 ? 1.0 : random.nextDouble();
        final held = <int>{0};
        for (final (p, page) in farPages.indexed.skip(1)) {
          if (page.parents.every(held.contains) && random.nextDouble() < keep) {
            held.add(p);
          }
        }
        tables.placePages({
          for (var p = 0; p < farPages.length; p++)
            p + 1: held.contains(p) ? p * 1000 : null,
        });
        for (final eye in [1.0, 4.0, 12.0, 40.0, 150.0, 900.0]) {
          final first = tables
              .meshes[far * VirtualGeometryTables.meshTexels * 4]
              .round();
          bool drawsCluster(int c) {
            final o = (first + c) * VirtualGeometryTables.clusterTexels * 4;
            final rows = tables.clusters;
            final parent = rows[o + 13];
            return (parent >= VirtualGeometryTables.infiniteError ||
                    projected(rows, o + 8, parent, eye) > 1) &&
                projected(rows, o + 4, rows[o + 12], eye) <= 1;
          }

          // How often each way up from [c] is drawn, over all of them.
          Set<int> timesFrom(int c) {
            final own = drawsCluster(c) ? 1 : 0;
            if (own == 1) {
              clusters++;
              final o = (first + c) * VirtualGeometryTables.clusterTexels * 4;
              if (tables.clusters[o + 12] < 0) forced++;
            }
            final group = groupOf[c];
            if (group == null) return {own};
            return {
              for (var i = 0; i < groups.outputCount[group]; i++)
                for (final n in timesFrom(
                  groups.outputs[groups.outputStart[group] + i],
                ))
                  n + own,
            };
          }

          for (var k = 0; k < assembly.length; k++) {
            final o = k * VirtualGeometryTables.placementTexels * 4;
            final rows = tables.placements;
            final own = projected(rows, o + 16, rows[o + 20], eye) > 1 ? 1 : 0;
            parts += own;
            final page = assembly.pageOfPlacement[k];
            expect(page, isNot(0));
            for (final c in clustersOfPage[page]!) {
              expect(
                {for (final n in timesFrom(c)) n + own},
                {1},
                reason: 'placement $k from $eye with $held',
              );
            }
          }
        }
      }
      expect(parts, greaterThan(100));
      expect(clusters, greaterThan(100));
      expect(forced, greaterThan(100));
    });
  });
}
