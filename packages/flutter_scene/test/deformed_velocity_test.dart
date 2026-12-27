// The motion vectors of meshes that their vertex stage moves.
//
//   flutter test --enable-impeller --enable-flutter-gpu test/deformed_velocity_test.dart
@TestOn('vm')
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart' as vm;

// ignore: implementation_imports
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

import 'support/gpu_available.dart';

const int _size = 128;

class _VelocityReader extends CustomRenderPass {
  gpu.Texture? velocity;

  @override
  String get name => 'velocity_reader';

  @override
  RenderStage get stage => RenderStage.afterScene;

  @override
  Set<RenderInput> get inputs => const {RenderInput.velocity};

  @override
  void execute(RenderPassContext context) => velocity = context.velocityTexture;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final noGpu = gpuAvailable()
      ? false
      : 'needs --enable-impeller --enable-flutter-gpu';
  final step = vm.Vector3(0.05, 0, 0);
  final camera = PerspectiveCamera(
    position: vm.Vector3(0.6, 1.1, 3),
    target: vm.Vector3.zero(),
  );
  late Scene scene;
  late _VelocityReader reader;

  setUpAll(() async {
    if (noGpu != false) return;
    await Scene.initializeStaticResources();
  });
  setUp(() {
    if (noGpu != false) return;
    reader = _VelocityReader();
    scene = Scene()
      ..maxGpuFramesInFlight = 0
      ..antiAliasingMode = AntiAliasingMode.none
      ..addRenderPass(reader);
  });

  Future<Float32List> draw() async {
    final recorder = ui.PictureRecorder();
    scene.render(
      camera,
      ui.Canvas(recorder),
      viewport: ui.Rect.fromLTWH(0, 0, _size.toDouble(), _size.toDouble()),
    );
    recorder.endRecording().dispose();
    // It may be read before the GPU has finished it, so it counts once it stays
    // the same.
    var last = Float32List(0);
    for (var same = 0; same < 3;) {
      await Future<void>.delayed(const Duration(milliseconds: 10));
      final image = reader.velocity!.asHostImage() as ui.Image;
      final bytes = await image.toByteData(
        format: ui.ImageByteFormat.rawExtendedRgba128,
      );
      image.dispose();
      final next = bytes!.buffer.asFloat32List();
      same = listEquals(last, next) ? same + 1 : 0;
      last = next;
    }
    return last;
  }

  // Draws [node] a few times, then once more after [move] and [seconds].
  Future<Float32List> motion(
    Node node,
    void Function() move, {
    double seconds = 0,
  }) async {
    scene.add(node);
    for (var i = 0; i < 8; i++) {
      scene.update(0);
      await draw();
    }
    move();
    scene.update(seconds);
    final result = await draw();
    scene.remove(node);
    return result;
  }

  int moving(Float32List motion) {
    var count = 0;
    for (var i = 2; i < motion.length; i += 4) {
      if (motion[i] > 0.5) count++;
    }
    return count;
  }

  void expectSame(Float32List actual, Float32List expected) {
    var off = 0;
    for (var i = 0; i < expected.length; i += 4) {
      final isSame =
          (expected[i + 2] - actual[i + 2]).abs() < 0.5 &&
          (expected[i] - actual[i]).abs() < 0.001 &&
          (expected[i + 1] - actual[i + 1]).abs() < 0.001;
      if (!isSame) off++;
    }
    final count = moving(expected);
    printOnFailure('$count should move, ${moving(actual)} do, $off off');
    expect(count, greaterThan(1000));
    expect(off, lessThan(count ~/ 50));
  }

  // The sway carries the whole surface by [step] in the first second.
  PhysicallyBasedMaterial swaying() =>
      PhysicallyBasedMaterial()
        ..sway = SurfaceSway(
          strength: 0.1,
          startHeight: -10,
          turbulence: 0,
          speed: math.pi / 2,
          gustLength: 1e6,
        );

  // Has moved by [step] once its one target has a weight of 1.
  Mesh morphing({bool skinned = false}) {
    final data = SphereGeometry(radius: 1).extractMeshData();
    final count = data.positions.length ~/ 3;
    final deltas = Float32List(count * 3);
    for (var i = 0; i < deltas.length; i += 3) {
      deltas.setAll(i, step.storage);
    }
    final morphTargets = MorphTargetData(
      vertexCount: count,
      targetCount: 1,
      positionDeltas: deltas,
    );
    final stride = skinned ? 26 : 18;
    final vertices = Float32List(count * stride);
    for (var v = 0; v < count; v++) {
      vertices
        ..setRange(v * stride, v * stride + 3, data.positions, v * 3)
        ..setRange(v * stride + 3, v * stride + 6, data.normals!, v * 3)
        ..fillRange(v * stride + 10, v * stride + 14, 1);
      if (skinned) vertices[v * stride + 22] = 1;
    }
    final Geometry geometry = skinned
        ? MorphedSkinnedGeometry(morphTargets)
        : MorphedUnskinnedGeometry(morphTargets);
    geometry.uploadVertexData(
      vertices,
      count,
      Uint32List.fromList(data.indices!),
      indexType: gpu.IndexType.int32,
    );
    return Mesh(geometry, PhysicallyBasedMaterial());
  }

  test('a sway moves as a node does', () async {
    final still = Node(
      mesh: Mesh(SphereGeometry(radius: 1), PhysicallyBasedMaterial()),
    );
    final moved = await motion(
      still,
      () => still.localTransform = vm.Matrix4.translation(step),
    );
    final node = Node(mesh: Mesh(SphereGeometry(radius: 1), swaying()));
    node.localTransform = vm.Matrix4.translation(-step);
    final swayed = await motion(node, () {}, seconds: 1);
    // The gust is halfway at zero seconds, so it starts and ends a step on.
    expectSame(swayed, moved);
    scene.add(node);
    for (var i = 0; i < 3; i++) {
      scene.update(0);
      await draw();
    }
    scene.update(0);
    expect(moving(await draw()), 0);
  }, skip: noGpu);

  test('a sway moves every instance', () async {
    Mesh mesh(PhysicallyBasedMaterial material) =>
        Mesh(SphereGeometry(radius: 0.5), material);
    final places = [vm.Vector3(-0.8, 0, 0), vm.Vector3(0.7, 0.2, 0)];
    final nodes = Node()
      ..addAll([
        for (final place in places)
          Node(
            mesh: mesh(PhysicallyBasedMaterial()),
            localTransform: vm.Matrix4.translation(place),
          ),
      ]);
    final moved = await motion(
      nodes,
      () => nodes.localTransform = vm.Matrix4.translation(step),
    );
    final instances = InstancedMesh(
      geometry: SphereGeometry(radius: 0.5),
      material: swaying(),
    );
    for (final place in places) {
      instances.addInstance(vm.Matrix4.translation(place - step));
    }
    final node = Node()..addComponent(InstancedMeshComponent(instances));
    expectSame(await motion(node, () {}, seconds: 1), moved);
  }, skip: noGpu);

  for (final skinned in [false, true]) {
    test(
      'a morph target moves ${skinned ? 'a character' : 'a mesh'}',
      () async {
        final joint = Node();
        Node create() {
          final node = Node(mesh: morphing(skinned: skinned));
          if (skinned) {
            // The joints place it, so where its node is does not matter.
            node.localTransform = vm.Matrix4.translationValues(0.4, 0, 0);
            node.skin = Skin()
              ..joints.add(joint)
              ..inverseBindMatrices.add(vm.Matrix4.identity());
          }
          return node;
        }

        final plain = Node(
          mesh: Mesh(SphereGeometry(radius: 1), PhysicallyBasedMaterial()),
        );
        final moved = await motion(
          plain,
          () => plain.localTransform = vm.Matrix4.translation(step),
        );
        if (skinned) scene.add(joint);
        for (final move in <void Function(Node)>[
          (node) => (skinned ? joint : node).localTransform =
              vm.Matrix4.translation(step),
          (node) => node.setMorphWeights([1]),
        ]) {
          joint.localTransform = vm.Matrix4.identity();
          final node = create();
          expectSame(await motion(node, () => move(node)), moved);
        }
      },
      skip: noGpu,
    );
  }
}
