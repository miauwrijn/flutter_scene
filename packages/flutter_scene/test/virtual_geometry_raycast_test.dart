// Scene raycasts against virtual geometry, held against the source triangles.
// Uploading geometry needs a device, so the suite skips without one.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/gi_bvh.dart' show kGiTriangleStride;
import 'package:scene3d/src/render/gi_scene.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

typedef _Arrays = ({
  Float32List positions,
  Float32List normals,
  Float32List texCoords,
  List<int> indices,
});

// A ball with bumps that a simplified mesh loses.
_Arrays _bumpyBall({int slices = 96, int stacks = 64}) {
  final positions = <double>[], normals = <double>[], texCoords = <double>[];
  for (var y = 0; y <= stacks; y++) {
    for (var x = 0; x <= slices; x++) {
      final u = x / slices, v = y / stacks;
      final a = u * 2 * math.pi, b = v * math.pi;
      final n = vm.Vector3(
        math.sin(b) * math.cos(a),
        math.cos(b),
        math.sin(b) * math.sin(a),
      );
      final r = 1 + 0.05 * math.sin(a * 12) * math.sin(b * 10);
      positions.addAll([n.x * r, n.y * r, n.z * r]);
      normals.addAll(n.storage);
      texCoords.addAll([u, v]);
    }
  }
  final indices = <int>[];
  for (var y = 0; y < stacks; y++) {
    for (var x = 0; x < slices; x++) {
      final i = y * (slices + 1) + x;
      if (y > 0) indices.addAll([i, i + 1, i + slices + 1]);
      if (y < stacks - 1) {
        indices.addAll([i + 1, i + slices + 2, i + slices + 1]);
      }
    }
  }
  return (
    positions: Float32List.fromList(positions),
    normals: Float32List.fromList(normals),
    texCoords: Float32List.fromList(texCoords),
    indices: indices,
  );
}

MeshGeometry _plain(_Arrays shape) => MeshGeometry.fromArrays(
  positions: shape.positions,
  normals: shape.normals,
  texCoords: shape.texCoords,
  indices: shape.indices,
);

// Puts the pages of [stream] that [keep] names in memory, as a view would.
Future<void> _hold(
  VirtualGeometryStream stream,
  bool Function(int page) keep,
) async {
  for (var page = 1; page < stream.mesh.pages.length; page++) {
    if (keep(page)) stream.hold(page, await stream.loadPage(page));
  }
}

void main() {
  if (!gpuAvailable()) {
    test('raycasts of virtual geometry', () {}, skip: 'needs Flutter GPU');
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();
  final shape = _bumpyBall();
  final material = UnlitMaterial();
  late VirtualGeometry coarse;

  setUpAll(() async {
    await Scene.initializeStaticResources();
    coarse = await VirtualGeometry.bake(
      positions: shape.positions,
      normals: shape.normals,
      texCoords: shape.texCoords,
      indices: shape.indices,
      fallbackError: 0.2,
    );
  });

  Iterable<vm.Ray> rays(int count, {double reach = 1.2}) sync* {
    final random = math.Random(5);
    vm.Vector3 point(double r) => vm.Vector3(
      (random.nextDouble() * 2 - 1) * r,
      (random.nextDouble() * 2 - 1) * r,
      (random.nextDouble() * 2 - 1) * r,
    );
    for (var i = 0; i < count; i++) {
      final from = point(1)..normalize();
      from.scale(6);
      yield vm.Ray.originDirection(from, point(reach) - from);
    }
  }

  // Every ray hits [node] where it hits [reference], and as often.
  void expectSameHits(
    Node node,
    Node reference,
    Iterable<vm.Ray> rays, {
    double within = 1e-3,
  }) {
    final scene = Scene()..add(node), other = Scene()..add(reference);
    var hits = 0;
    for (final ray in rays) {
      final got = scene.raycastAll(ray), want = other.raycastAll(ray);
      expect(got, hasLength(want.length));
      for (final (i, hit) in got.indexed) {
        expect(hit.distance, closeTo(want[i].distance, within));
        expect(hit.worldNormal.dot(want[i].worldNormal), greaterThan(0.999));
        expect(hit.uv!.distanceTo(want[i].uv!), lessThan(2e-3));
        expect(hit.instanceIndex, want[i].instanceIndex);
        hits++;
      }
    }
    expect(hits, greaterThan(50));
    scene.dispose();
    other.dispose();
  }

  test('hits the full detail, not the simplified mesh', () {
    expect(
      coarse.extractMeshData().indices!.length,
      lessThan(shape.indices.length ~/ 4),
    );
    expectSameHits(
      Node(mesh: Mesh(coarse, material)),
      Node(mesh: Mesh(_plain(shape), material)),
      rays(200),
    );
  });

  test('hits it on a mirrored, stretched node', () {
    final transform = vm.Matrix4.translationValues(0.3, -0.2, 0.4)
      ..rotateY(0.7)
      ..scaleByDouble(-1.3, 0.6, 1.1, 1);
    expectSameHits(
      Node(mesh: Mesh(coarse, material), localTransform: transform),
      Node(mesh: Mesh(_plain(shape), material), localTransform: transform),
      rays(200),
    );
  });

  test('hits instances', () {
    Node many(MeshGeometry geometry) {
      final mesh = InstancedMesh(geometry: geometry, material: material);
      for (var i = 0; i < 27; i++) {
        mesh.addInstance(
          vm.Matrix4.translationValues(
            i % 3 - 1.0,
            i ~/ 3 % 3 - 1.0,
            i ~/ 9 - 1.0,
          )..scaleByDouble(0.3, 0.3, 0.3, 1),
        );
      }
      return Node()..addComponent(InstancedMeshComponent(mesh));
    }

    expectSameHits(many(coarse), many(_plain(shape)), rays(120));
  });

  test('hits every placement of foliage', () async {
    final leaves = _bumpyBall(slices: 8, stacks: 6);
    final random = math.Random(9);
    final placements = [
      for (var i = 0; i < 80; i++)
        vm.Matrix4.translationValues(
            random.nextDouble() * 2 - 1,
            random.nextDouble() * 2 - 1,
            random.nextDouble() * 2 - 1,
          )
          ..rotateZ(random.nextDouble() * 6)
          ..scaleByDouble(0.12, 0.2, 0.12, 1),
    ];
    final crown = await VirtualGeometry.bakeFoliage(
      positions: leaves.positions,
      normals: leaves.normals,
      texCoords: leaves.texCoords,
      indices: leaves.indices,
      placements: placements,
      fallbackTriangles: 200,
    );
    final flat = <vm.Vector3>[];
    for (final placement in placements) {
      for (var i = 0; i < leaves.positions.length; i += 3) {
        flat.add(
          placement.transformed3(
            vm.Vector3.fromBuffer(leaves.positions.buffer, i * 4),
          ),
        );
      }
    }
    final vertices = leaves.positions.length ~/ 3;
    final files = await crown.encodePages();
    final streamed = await VirtualGeometry.open((name) async => files[name]!);
    await _hold(streamed.stream!.part!, (_) => true);
    for (final geometry in [crown, streamed]) {
      expectSameHits(
        Node(mesh: Mesh(geometry, material)),
        Node(
          mesh: Mesh(
            MeshGeometry.fromArrays(
              positions: Float32List.fromList([
                for (final point in flat) ...point.storage,
              ]),
              texCoords: Float32List.fromList([
                for (final _ in placements) ...leaves.texCoords,
              ]),
              indices: [
                for (var i = 0; i < placements.length; i++)
                  for (final index in leaves.indices) index + i * vertices,
              ],
            ),
            material,
          ),
        ),
        rays(150),
      );
    }
  });

  group('of a character', () {
    const targets = 2;
    final count = shape.positions.length ~/ 3;
    final weights = Float32List(count * 4), joints = <int>[];
    final deltas = Float32List(targets * count * 3);
    for (var v = 0; v < count; v++) {
      final x = shape.positions[v * 3], y = shape.positions[v * 3 + 1];
      final end = (x * 1.5 + 0.5).clamp(0.0, 1.0);
      joints.addAll([0, 1, 0, 0]);
      weights
        ..[v * 4] = 1 - end
        ..[v * 4 + 1] = end;
      if (y > 0.4) deltas[v * 3 + 1] = y - 0.4;
      if (x < 0) deltas[(count + v) * 3 + 2] = x * x;
    }
    late SkinnedVirtualGeometry arm;

    setUpAll(() async {
      arm = await SkinnedVirtualGeometry.bake(
        positions: shape.positions,
        normals: shape.normals,
        texCoords: shape.texCoords,
        indices: shape.indices,
        joints: joints,
        weights: weights,
        morphTargets: MorphTargetData(
          vertexCount: count,
          targetCount: targets,
          positionDeltas: deltas,
        ),
        fallbackError: 0.2,
      );
    });

    Node posed(Geometry geometry) {
      final bones = [
        Node(localTransform: vm.Matrix4.translationValues(-0.1, 0, 0)),
        Node(
          localTransform: vm.Matrix4.translationValues(0.3, 0.2, 0)
            ..rotateZ(0.8)
            ..scaleByDouble(1.2, 0.9, 1, 1),
        ),
      ];
      final skin = Skin();
      skin.joints.addAll(bones);
      skin.inverseBindMatrices.addAll([
        for (final _ in bones) vm.Matrix4.identity(),
      ]);
      return Node(
          mesh: Mesh(geometry, material),
          localTransform: vm.Matrix4.translationValues(0.2, 0, -0.1),
        )
        ..skin = skin
        ..addAll(bones);
    }

    // The source mesh with each vertex put where [node] has it.
    Node reference(Node node, List<double> morphs) {
      final packed = SkinInfluences.pack(joints, weights);
      final bones = [
        for (final bone in node.skin!.joints) bone!.globalTransform,
      ];
      final positions = Float32List(count * 3);
      for (var v = 0; v < count; v++) {
        final at = vm.Vector3.array(shape.positions, v * 3);
        for (var t = 0; t < targets; t++) {
          at.add(
            vm.Vector3.array(deltas, (t * count + v) * 3)..scale(morphs[t]),
          );
        }
        final out = vm.Vector3.zero();
        for (var k = 0; k < 2; k++) {
          out.add(
            bones[k].transformed3(at)
              ..scale(SkinInfluences.weightOf(packed, v, k) / 255),
          );
        }
        positions.setAll(v * 3, out.storage);
      }
      return Node(
        mesh: Mesh(
          MeshGeometry.fromArrays(
            positions: positions,
            texCoords: shape.texCoords,
            indices: shape.indices,
          ),
          material,
        ),
      );
    }

    void expectPosed(SkinnedVirtualGeometry geometry, List<double> morphs) {
      final node = posed(geometry)..setMorphWeights(morphs);
      // A step of the largest morph target is 0.0012.
      expectSameHits(
        node,
        reference(node, morphs),
        rays(150, reach: 1),
        within: 2e-3,
      );
    }

    test('hits the pose of the moment', () => expectPosed(arm, [0, 0]));

    test('hits it where morph targets put it', () {
      expectPosed(arm, [0.8, -0.6]);
    });

    test('hits it once it is streamed', () async {
      final files = await arm.encodePages(pageBytes: 8192);
      final streamed = await SkinnedVirtualGeometry.open(
        (name) async => files[name]!,
      );
      expect(streamed.isStreamed, isTrue);
      expect(streamed.morphTargets!.targetCount, targets);
      await _hold(streamed.stream!, (_) => true);
      expectPosed(streamed, [0.8, -0.6]);
    });
  });

  group('of a streamed mesh', () {
    late Map<String, Uint8List> files;
    setUpAll(() async => files = await coarse.encodePages(pageBytes: 8192));

    Future<VirtualGeometry> open() =>
        VirtualGeometry.open((name) async => files[name]!);

    test('hits the full detail that is in memory', () async {
      final streamed = await open();
      await _hold(streamed.stream!, (_) => true);
      expectSameHits(
        Node(mesh: Mesh(streamed, material)),
        Node(mesh: Mesh(_plain(shape), material)),
        rays(200),
      );
    });

    test('hits one surface while pages are missing', () async {
      final streamed = await open();
      final stream = streamed.stream!;
      // A page is only ever in memory along with those it refines.
      final held = <int>{0};
      await _hold(stream, (page) {
        final isIn =
            page % 3 != 0 &&
            stream.mesh.pages[page].parents.every(held.contains);
        if (isIn) held.add(page);
        return isIn;
      });
      expect(held.length, inExclusiveRange(1, stream.mesh.pages.length));
      final scene = Scene()..add(Node(mesh: Mesh(streamed, material)));
      addTearDown(scene.dispose);
      for (final ray in rays(200, reach: 0.5)) {
        final hits = scene.raycastAll(ray);
        expect(hits, isNotEmpty);
        expect(hits.first.worldPoint.length, closeTo(1, 0.25));
        expect(hits.length.isEven, isTrue);
      }
    });

    test('hits the simplified mesh before any page came', () async {
      final streamed = await open();
      expect(streamed.rays, isNull);
      final scene = Scene()..add(Node(mesh: Mesh(streamed, material)));
      addTearDown(scene.dispose);
      expect(scene.raycast(rays(1, reach: 0.1).single), isNotNull);
    });
  });

  test('stops at the distance asked for', () {
    final scene = Scene()..add(Node(mesh: Mesh(coarse, material)));
    addTearDown(scene.dispose);
    final ray = vm.Ray.originDirection(
      vm.Vector3(0, 0, 5),
      vm.Vector3(0.01, 0.02, -1),
    );
    expect(scene.raycast(ray), isNotNull);
    expect(scene.raycast(ray, maxDistance: 3), isNull);
  });

  test('traced lighting sees the mesh of tracedError', () {
    giBuildOnIsolate = false;
    addTearDown(() => giBuildOnIsolate = true);
    final scene = Scene()..add(Node(mesh: Mesh(coarse, material)));
    addTearDown(scene.dispose);
    addTearDown(() => coarse.tracedError = null);
    int triangles() {
      scene.update(0);
      // A new one each time, since the buffer keeps a mesh that was replaced for
      // the frames that may still read it.
      final traced = GiScene();
      traced.prepare(scene.renderScene);
      return traced.blasTriangles!.sizeInBytes ~/ (kGiTriangleStride * 4);
    }

    expect(triangles(), coarse.extractMeshData().indices!.length ~/ 3);
    coarse.tracedError = 0;
    expect(triangles(), coarse.sourceTriangleCount);
    coarse.tracedError = 0.02;
    expect(triangles(), inExclusiveRange(1, coarse.sourceTriangleCount));
    expect(() => coarse.tracedError = -1, throwsArgumentError);
  });
}
