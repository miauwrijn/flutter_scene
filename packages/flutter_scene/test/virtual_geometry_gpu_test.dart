import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/engine_compute_shaders.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_gpu.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';
import 'virtual_geometry/cluster_test_shapes.dart';
import 'virtual_geometry/virtual_geometry_test_scenes.dart';

class _Transients implements TransientWriter {
  _Transients(this._buffer);

  final gpu.HostBuffer _buffer;

  @override
  gpu.BufferView emplace(ByteData bytes) => _buffer.emplace(bytes);
}

/// Compares two selections. The GPU decides in 32-bit floats and the reference
/// in 64, so a few at the edge of a threshold may differ.
void _expectSame(Set<Object> actual, Set<Object> expected, String what) {
  final different =
      actual.difference(expected).length + expected.difference(actual).length;
  expect(
    different,
    lessThanOrEqualTo(2 + expected.length * 0.0005),
    reason: '$what: ${actual.length} on the GPU, ${expected.length} expected',
  );
}

Future<void> _check(
  VirtualGeometryTables scene,
  List<double> eye,
  List<double> target, {
  bool close = false,
  VirtualGeometryBuffers? uploaded,
}) async {
  final library = EngineComputeShaders.virtualGeometry.request()!;
  final buffers = uploaded ?? (VirtualGeometryBuffers()..upload(scene));
  addTearDown(buffers.dispose);
  final geometry = VirtualGeometryGpu(library, buffers);
  addTearDown(geometry.dispose);
  final view = VirtualGeometryTestScenes.view(eye, target, w: 320, h: 240);
  final transients = _Transients(gpu.gpuContext.createHostBuffer());
  // The second frame is culled against the depth of the first.
  for (var frame = 0; frame < 2; frame++) {
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    geometry.encode(commandBuffer, transients, view);
    final done = Completer<void>();
    commandBuffer.submit(completionCallback: (_) => done.complete());
    await done.future;
  }
  final result = await geometry.debugRead();
  final expected = VirtualGeometryReference(scene).run(view);
  expect(result.counters.dropped, 0);
  geometry.usesOcclusion = false;
  final commandBuffer = gpu.gpuContext.createCommandBuffer();
  geometry.encode(commandBuffer, transients, view);
  final done = Completer<void>();
  commandBuffer.submit(completionCallback: (_) => done.complete());
  await done.future;
  final all = await geometry.debugRead();

  const rowFloats = VirtualGeometryGpu.drawableBytes ~/ 4;
  List<(int, int, int)> placed(Float32List drawables) => [
    for (var i = 0; i < drawables.length; i += rowFloats)
      (
        drawables[i + 12].round(),
        drawables[i + 13].round(),
        drawables[i + 14].round(),
      ),
  ];
  final expectedDrawables = <Object>{
    for (final d in expected.drawables) (d.instance, d.placement, d.mesh),
  };
  _expectSame(placed(all.drawables).toSet(), expectedDrawables, 'drawables');
  final drawables = placed(result.drawables);
  expect(drawables.toSet(), hasLength(drawables.length));
  expect(
    drawables.toSet().difference(expectedDrawables).length,
    lessThanOrEqualTo(2 + expectedDrawables.length * 0.0005),
  );

  // Occlusion only leaves geometry out, so the pixels have to agree too.
  Set<Object> clusters(List<double> list) => {
    for (var i = 0; i < list.length; i += 4)
      (
        drawables[list[i].round()].$1,
        drawables[list[i].round()].$2,
        list[i + 1].round(),
      ),
  };
  final selected = {
    for (final d in expected.draws) (d.instance, d.placement, d.cluster),
  };
  final drawn = clusters(result.software)..addAll(clusters(result.hardware));
  expect(drawn, isNotEmpty);
  expect(
    drawn.difference(selected).length,
    lessThanOrEqualTo(2 + selected.length * 0.0005),
  );

  if (close) {
    _expectRaysAgree(scene, view, expected, result.ids, result.depth);
    return;
  }

  // The reference only rasterizes small triangles, so here all of them are.
  final reference = VirtualGeometryReference(scene)
      .run(
        VirtualGeometryTestScenes.view(
          eye,
          target,
          w: 320,
          h: 240,
          softwarePixels: double.maxFinite,
        ),
      )
      .depth;
  var covered = 0, wrong = 0;
  for (var i = 0; i < reference.length; i++) {
    final depth = reference[i];
    final hit = result.ids[i] != 0xFFFFFFFF;
    final expectedHit = depth.isFinite && depth < 1e29;
    if (expectedHit) covered++;
    if (hit != expectedHit ||
        (hit && (result.depth[i] - depth).abs() > 0.002 * depth + 0.01)) {
      wrong++;
    }
  }
  expect(covered, greaterThan(0));
  expect(
    wrong,
    lessThanOrEqualTo(2 + covered * 0.01),
    reason: '$wrong of $covered pixels',
  );
}

/// Checks the depths against rays through every 16th pixel, for a view with
/// triangles the reference leaves out: those that cross the near plane or cover
/// a large part of the screen.
void _expectRaysAgree(
  VirtualGeometryTables scene,
  VirtualGeometryView view,
  VirtualGeometryFrame expected,
  Uint32List ids,
  Float32List depth,
) {
  final corners = <vm.Vector3>[];
  for (final draw in expected.draws) {
    expect(draw.placement, -1, reason: 'only plain instances are placed here');
    final m = Float32List.sublistView(
      scene.instances,
      draw.instance * VirtualGeometryTables.instanceTexels * 4,
    );
    final o = draw.cluster * VirtualGeometryTables.clusterTexels * 4;
    final first = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]);
    final count = scene.clusters[o + 15].round();
    for (var t = first; t < first + count; t++) {
      for (var k = 0; k < 3; k++) {
        final c = scene.cornerOf(draw.mesh, t, k);
        corners.add(
          vm.Vector3(
            m[0] * c.x + m[1] * c.y + m[2] * c.z + m[3],
            m[4] * c.x + m[5] * c.y + m[6] * c.z + m[7],
            m[8] * c.x + m[9] * c.y + m[10] * c.z + m[11],
          ),
        );
      }
    }
  }
  final eye = vm.Vector3(view.eyeX, view.eyeY, view.eyeZ);
  final p = view.viewProjection;
  final inverse = vm.Matrix4.fromList(VirtualGeometryView.inverseOf(p));
  var hits = 0, wrong = 0;
  for (var y = 8; y < view.height; y += 16) {
    for (var x = 8; x < view.width; x += 16) {
      final far = inverse.perspectiveTransform(
        vm.Vector3(
          (x + 0.5) / view.width * 2 - 1,
          1 - (y + 0.5) / view.height * 2,
          0.5,
        ),
      );
      // One unit along the ray is one unit of view depth.
      final ray = far - eye;
      ray.scale(1 / (p[3] * ray.x + p[7] * ray.y + p[11] * ray.z));
      var nearest = double.infinity;
      for (var i = 0; i < corners.length; i += 3) {
        final a = corners[i + 1] - corners[i], b = corners[i + 2] - corners[i];
        final q = ray.cross(b);
        final area = a.dot(q);
        if (area.abs() < 1e-12) continue;
        final from = eye - corners[i];
        final u = from.dot(q) / area;
        if (u < 0 || u > 1) continue;
        final r = from.cross(a);
        final v = ray.dot(r) / area;
        if (v < 0 || u + v > 1) continue;
        final t = b.dot(r) / area;
        if (t >= view.near && t < nearest) nearest = t;
      }
      final at = y * view.width + x;
      final hit = ids[at] != 0xFFFFFFFF;
      if (nearest.isFinite) hits++;
      if (hit != nearest.isFinite ||
          (hit && (depth[at] - nearest).abs() > 0.002 * nearest + 0.01)) {
        wrong++;
      }
    }
  }
  expect(hits, greaterThan(50));
  expect(wrong, lessThanOrEqualTo(2), reason: '$wrong of $hits rays');
}

void main() {
  if (!gpuAvailable()) {
    test(
      'virtual geometry matches its reference',
      () {},
      skip: 'needs Flutter GPU',
    );
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() async {
    await Scene.initializeStaticResources();
    await EngineComputeShaders.virtualGeometry.whenLoaded();
  });

  void scene(
    String name,
    VirtualGeometryTables Function() build,
    List<List<double>> eyes,
    List<double> target, {
    bool close = false,
  }) {
    for (final eye in eyes) {
      test('$name from $eye matches the reference', () async {
        if (!gpu.supportsCompute) return markTestSkipped('needs compute');
        await _check(build(), eye, target, close: close);
      });
    }
  }

  // Close enough that clusters cross the near plane.
  scene(
    'ground',
    () => VirtualGeometryTestScenes.landscape(trees: 0),
    [
      [-150, -150, 3],
    ],
    [-140, -140, 2.8],
    close: true,
  );
  scene(
    'spheres',
    VirtualGeometryTestScenes.spheres,
    [
      [12, 0, 2],
      [40, 10, 8],
    ],
    [0, 0, 1],
  );
  scene(
    'occluded',
    VirtualGeometryTestScenes.occluded,
    [
      [70, 0, 1],
      [70, 1, 2],
    ],
    [0, 0, 1],
  );
  scene(
    'terrain',
    VirtualGeometryTestScenes.terrain,
    [
      [0, 0, 3],
    ],
    [0, 20, 0],
    close: true,
  );
  scene(
    'terrain',
    VirtualGeometryTestScenes.terrain,
    [
      [120, 80, 60],
    ],
    [0, 20, 0],
  );
  scene(
    'wood',
    VirtualGeometryTestScenes.wood,
    [
      [0, -6, 5],
      [60, 30, 20],
      [600, 300, 200],
    ],
    [0, 20, 4],
  );

  test('a wall of large triangles hides what is behind it', () async {
    if (!gpu.supportsCompute) return markTestSkipped('needs compute');
    final scene = VirtualGeometryTables();
    final wall = scene.addMesh(
      bakeClusterMesh(
        Float32List.fromList([0, -9, -9, 0, 9, -9, 0, 9, 9, 0, -9, 9]),
        Uint32List.fromList([0, 1, 2, 0, 2, 3]),
      ).mesh,
    );
    scene.addInstance(VirtualGeometryTestScenes.translate(0, 0, 0), mesh: wall);
    final sphere = icosphere(4);
    final ball = scene.addMesh(
      bakeClusterMesh(sphere.positions, sphere.indices).mesh,
    );
    for (var k = 0; k < 40; k++) {
      scene.addInstance(
        VirtualGeometryTestScenes.translate(
          -4.0 - k ~/ 8,
          (k % 8 - 3.5) * 0.8,
          0,
          0.4,
        ),
        mesh: ball,
      );
    }
    final buffers = VirtualGeometryBuffers()..upload(scene);
    addTearDown(buffers.dispose);
    final geometry = VirtualGeometryGpu(
      EngineComputeShaders.virtualGeometry.request()!,
      buffers,
    );
    addTearDown(geometry.dispose);
    final view = VirtualGeometryTestScenes.view(
      [10, 0, 0],
      [0, 0, 0],
      w: 320,
      h: 240,
    );
    final transients = _Transients(gpu.gpuContext.createHostBuffer());
    for (var frame = 0; frame < 2; frame++) {
      final commandBuffer = gpu.gpuContext.createCommandBuffer();
      geometry.encode(commandBuffer, transients, view);
      final done = Completer<void>();
      commandBuffer.submit(completionCallback: (_) => done.complete());
      await done.future;
    }
    final counters = await geometry.readCounters();
    // The wall has to be drawn before the balls are tested for a second time.
    expect(counters.drawables, 41);
    expect(counters.softwareClusters + counters.hardwareClusters, 1);
  });

  test(
    'meshes added and removed between uploads match the reference',
    () async {
      if (!gpu.supportsCompute) return markTestSkipped('needs compute');
      final tables = VirtualGeometryTables();
      final buffers = VirtualGeometryBuffers();
      final meshes = [
        for (var seed = 0; seed < 6; seed++)
          VirtualGeometryTestScenes.foliage(60 + seed * 40, seed: seed),
      ];
      final ids = <int>[];
      void place() {
        tables.clearInstances();
        for (var i = 0; i < ids.length; i++) {
          tables.addInstance(
            VirtualGeometryTestScenes.translate(i * 3.0 - 7, 0, 0),
            mesh: ids[i],
          );
        }
        buffers.upload(tables);
      }

      for (final mesh in meshes.take(4)) {
        ids.add(tables.addMesh(mesh));
        place();
      }
      // The mesh added next takes over the id of the one removed.
      tables.removeMesh(ids.removeAt(1));
      ids.add(tables.addMesh(meshes[4]));
      place();
      tables.compact();
      place();
      ids.add(tables.addMesh(meshes[5]));
      place();
      await _check(tables, [0, -22, 6], [0, 0, 1], uploaded: buffers);
    },
  );
}
