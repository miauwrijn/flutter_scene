// Virtual geometry drawn by a scene on a real GPU context, held against the
// same surface drawn as an ordinary mesh.
// Needs Flutter GPU (run with --enable-impeller).
@TestOn('vm')
@Timeout(Duration(minutes: 2))
library;

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_gpu_shaders/environment.dart' show findImpellerC;
import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/fmat/fmat_bytes_library.dart';
import 'package:scene3d/src/fmat/runtime_compile.dart';
import 'package:scene3d/src/render/engine_compute_shaders.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

const _size = 128;

// Shades like a PhysicallyBasedMaterial with only a base color.
const _painted = '''
material {
  name: "Painted",
  shading_model: lit,
  blending: opaque,
  culling: none,
  writes_depth_override: true,
  writable_varyings: true,
  parameters: [
    { type: vec3, name: paint, default: [1.0, 1.0, 1.0] },
    { type: float, name: geometry_material },
    { type: vec2, name: geometry_tile_size },
    { type: vec3, name: geometry_screen_corner },
    { type: vec3, name: geometry_screen_right },
    { type: vec3, name: geometry_screen_down },
    { type: sampler2d, name: geometry_surface_a },
    { type: sampler2d, name: geometry_surface_b },
    { type: sampler2d, name: geometry_tiles, stage: vertex },
  ],
}
vertex {
  #include <virtual_geometry_tile_cull.glsl>

  void Vertex(inout VertexInputs vertex) { PlaceGeometryTile(vertex); }
}
fragment {
  #include <impostor_depth.glsl>
  #include <virtual_geometry_surface.glsl>

  void Surface(inout MaterialInputs material) {
    GeometrySurface surface = ReadGeometrySurface();
    ShadeGeometrySurface(surface);
    material.depth_override =
        WorldPosToClipDepth(surface.position, GetPassViewProjection());
    material.normal = surface.normal;
    material.base_color = vec4(material_params.paint * surface.color, 1.0);
    material.metallic = 0.0;
    material.roughness = 0.6;
    PrepareMaterial(material);
  }
}
''';

const _plain = '''
material {
  name: "Plain",
  shading_model: unlit,
}
fragment {
  void Surface(inout MaterialInputs material) {
    material.base_color = vec4(1.0);
    PrepareMaterial(material);
  }
}
''';

final _shift = vm.Vector3(0.5, 0.2, 0.1);

// Three targets: one lifts the top, one swells the left end, and one shifts
// everything by [_shift].
MorphTargetData _swelling(Float32List positions, Float32List normals) {
  final count = positions.length ~/ 3;
  final moves = Float32List(count * 9), turns = Float32List(count * 9);
  for (var v = 0; v < count; v++) {
    moves.setAll((count * 2 + v) * 3, _shift.storage);
    final x = positions[v * 3], y = positions[v * 3 + 1];
    if (y > 0) {
      moves[v * 3 + 1] = y * y;
      turns[v * 3 + 1] = -0.3 * y;
    }
    if (x >= 0) continue;
    for (var k = 0; k < 3; k++) {
      moves[(count + v) * 3 + k] = normals[v * 3 + k] * x * x * 0.5;
    }
  }
  return MorphTargetData(
    vertexCount: count,
    targetCount: 3,
    positionDeltas: moves,
    normalDeltas: turns,
  );
}

void main() {
  if (!gpuAvailable()) {
    test('virtual geometry in a scene', () {}, skip: 'needs Flutter GPU');
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();
  late VirtualGeometry ball;
  late Scene scene;
  late Node node;
  // The most triangles any frame drew into shadow pages.
  var shadowTriangles = 0;
  // Whether every frame draws the same moment.
  var isStopped = false;
  final camera = PerspectiveCamera(
    position: vm.Vector3(0.6, 1.1, 3),
    target: vm.Vector3.zero(),
  );

  setUpAll(() async {
    await Scene.initializeStaticResources();
    await EngineComputeShaders.virtualGeometry.whenLoaded();
    final shape = _bumpyBall(96, 64);
    ball = await VirtualGeometry.bake(
      positions: shape.positions,
      normals: shape.normals,
      texCoords: shape.texCoords,
      indices: shape.indices,
      fallbackError: 0,
    );
  });

  PhysicallyBasedMaterial red() => PhysicallyBasedMaterial()
    ..baseColorFactor = vm.Vector4(0.8, 0.15, 0.1, 1)
    ..metallicFactor = 0
    ..roughnessFactor = 0.6;

  setUp(() {
    shadowTriangles = 0;
    isStopped = false;
    scene = Scene()
      ..antiAliasingMode = AntiAliasingMode.none
      ..environmentIntensity = 0.3
      ..directionalLight = DirectionalLight(
        direction: vm.Vector3(-1, -1, -1),
        intensity: 3,
      )
      ..virtualGeometry.collectStatistics = true
      ..virtualGeometry.pixelError = 0.25
      ..add(node = Node(mesh: Mesh(ball, red())));
  });
  tearDown(() => scene.dispose());

  Future<Uint8List> draw([Camera? from]) async {
    if (isStopped) scene.update(0);
    final recorder = ui.PictureRecorder();
    scene.render(
      from ?? camera,
      ui.Canvas(recorder),
      viewport: ui.Rect.fromLTWH(0, 0, _size.toDouble(), _size.toDouble()),
    );
    final picture = recorder.endRecording();
    final image = await picture.toImage(_size, _size);
    final bytes = (await image.toByteData())!.buffer.asUint8List();
    image.dispose();
    picture.dispose();
    await Future<void>.delayed(const Duration(milliseconds: 5));
    shadowTriangles = math.max(
      shadowTriangles,
      scene.virtualGeometry.statistics.shadowTriangles,
    );
    return bytes;
  }

  // A picture may be read before the GPU has finished it, so one counts once two
  // in a row agree.
  Future<Uint8List> settled([Camera? from]) async {
    for (var i = 0; i < 6; i++) {
      await draw(from);
    }
    var last = await draw(from);
    for (var i = 0; i < 40; i++) {
      final next = await draw(from);
      if (_difference(last, next).share < 0.001) return next;
      last = next;
    }
    fail('The picture never settled.');
  }

  Future<void> expectMatch({double share = 0.02, Camera? from}) async {
    final clusters = await settled(from);
    expect(scene.virtualGeometry.statistics.triangles, greaterThan(0));
    scene.virtualGeometry.enabled = false;
    final mesh = await settled(from);
    final off = _difference(clusters, mesh);
    printOnFailure('$off, ${scene.virtualGeometry.statistics}');
    expect(_covered(mesh), greaterThan(_size * _size ~/ 10));
    expect(off.share, lessThan(share));
    expect(off.mean, lessThan(2));
  }

  test('matches the ordinary mesh', () => expectMatch());

  test('matches with a texture and a normal map', () async {
    final pixels = Uint8List(64 * 64 * 4);
    for (var i = 0; i < 64 * 64; i++) {
      final on = ((i % 64) ~/ 8 + (i ~/ 64) ~/ 8).isEven;
      pixels.setAll(i * 4, on ? [230, 210, 60, 255] : [30, 60, 160, 255]);
    }
    node.mesh = Mesh(
      ball,
      red()
        ..baseColorFactor = vm.Vector4.all(1)
        ..baseColorTexture = Texture2D.fromPixels(pixels, 64, 64)
        ..normalTexture = Texture2D.fromPixels(
          Uint8List.fromList([
            for (var i = 0; i < 64 * 64; i++) ...[
              128 + (40 * math.sin(i % 64 * math.pi / 8)).round(),
              128,
              245,
              255,
            ],
          ]),
          64,
          64,
          content: TextureContent.normal,
        ),
    );
    await expectMatch(share: 0.06);
  });

  group('with tangents and a second texture channel', () {
    late VirtualGeometry detailed;
    late PhysicallyBasedMaterial Function() material;
    setUpAll(() async {
      final shape = _bumpyBall(96, 64);
      final count = shape.positions.length ~/ 3;
      // Turned well away from the first channel's own direction.
      final tangents = Float32List(count * 4);
      for (var v = 0; v < count; v++) {
        final n = vm.Vector3.array(shape.normals, v * 3);
        final side = vm.Vector3(0.6, 1, 0.3).cross(n)..normalize();
        tangents.setAll(v * 4, [
          side.x,
          side.y,
          side.z,
          shape.texCoords[v * 2] < 0.5 ? 1 : -1,
        ]);
      }
      detailed = await VirtualGeometry.bake(
        positions: shape.positions,
        normals: shape.normals,
        texCoords: shape.texCoords,
        texCoords1: Float32List.fromList([
          for (var v = 0; v < count; v++) ...[
            shape.positions[v * 3] * 0.5 + 0.5,
            shape.positions[v * 3 + 1] * 0.5 + 0.5,
          ],
        ]),
        tangents: tangents,
        indices: shape.indices,
        fallbackError: 0,
      );
      final slopes = Texture2D.fromPixels(
        Uint8List.fromList([
          for (var i = 0; i < 64 * 64; i++) ...[
            128 + (50 * math.sin(i % 64 * math.pi / 8)).round(),
            128 + (30 * math.sin(i ~/ 64 * math.pi / 16)).round(),
            240,
            255,
          ],
        ]),
        64,
        64,
        content: TextureContent.normal,
      );
      final checks = Texture2D.fromPixels(
        Uint8List.fromList([
          for (var i = 0; i < 64 * 64; i++)
            ...((i % 64) ~/ 8 + (i ~/ 64) ~/ 8).isEven
                ? [230, 210, 60, 255]
                : [30, 60, 160, 255],
        ]),
        64,
        64,
      );
      material = () => red()
        ..baseColorFactor = vm.Vector4.all(1)
        ..baseColorTexture = checks
        ..baseColorTextureTexCoord = 1
        ..normalTexture = slopes;
    });

    test('matches', () async {
      node.mesh = Mesh(detailed, material());
      await expectMatch(share: 0.06);
    });

    test('matches on a mirrored, scaled node', () async {
      node
        ..mesh = Mesh(detailed, material())
        ..localTransform = vm.Matrix4.diagonal3Values(-1.1, 0.8, 1);
      await expectMatch(share: 0.06);
    });

    test('matches with the normal map on the second channel', () async {
      node.mesh = Mesh(detailed, material()..normalTextureTexCoord = 1);
      await expectMatch(share: 0.06);
    });
  });

  test('matches with vertex colors, which the material tints', () async {
    final shape = _bumpyBall(96, 64);
    node.mesh = Mesh(
      await VirtualGeometry.bake(
        positions: shape.positions,
        normals: shape.normals,
        indices: shape.indices,
        colors: Float32List.fromList([
          for (var v = 0; v < shape.positions.length; v += 3) ...[
            shape.positions[v] > 0 ? 1 : 0.1,
            0.5 + 0.5 * math.sin(shape.positions[v + 1] * 6),
            0.3,
            1,
          ],
        ]),
        fallbackError: 0,
      ),
      red()..baseColorFactor = vm.Vector4(1, 0.8, 1, 1),
    );
    await expectMatch(share: 0.03);
    final colored = await settled();
    node.mesh = Mesh(ball, red()..baseColorFactor = vm.Vector4(1, 0.8, 1, 1));
    expect(_difference(colored, await settled()).mean, greaterThan(5));
  });

  test('matches under a point light and a depth prepass', () async {
    scene
      ..directionalLight = null
      ..ambientOcclusion.enabled = true
      ..add(
        Node(localTransform: vm.Matrix4.translationValues(1.5, 1.5, 1.5))
          ..addComponent(
            PointLightComponent(PointLight(intensity: 40, range: 10)),
          ),
      );
    await expectMatch(share: 0.04);
  });

  test('matches with a near plane fitted far from the camera', () async {
    final close = PerspectiveCamera(
      position: camera.position,
      target: camera.target,
      fovNear: 0.005,
    );
    await expectMatch(from: close);
    expect(scene.debugFittedNearPlane(), greaterThan(close.fovNear * 100));
  });

  test('matches wherever small triangles end', () async {
    // Triangles from a few pixels to half the picture wide.
    final shape = _bumpyBall(12, 8);
    node.mesh = Mesh(
      await VirtualGeometry.bake(
        positions: shape.positions,
        normals: shape.normals,
        texCoords: shape.texCoords,
        indices: shape.indices,
        fallbackError: 0,
      ),
      red(),
    );
    for (final size in [0.0, 8.0, 16.0, 32.0, 1000.0]) {
      scene.virtualGeometry
        ..enabled = true
        ..smallTriangleSize = size;
      await expectMatch();
      scene.virtualGeometry.enabled = true;
      await expectMatch(
        from: PerspectiveCamera(
          position: vm.Vector3(0.4, 0.6, 1.8),
          target: vm.Vector3.zero(),
        ),
      );
    }
  });

  test('matches a mirrored, scaled node', () async {
    node.localTransform = vm.Matrix4.diagonal3Values(-0.8, 0.6, 0.9);
    await expectMatch();
  });

  test('matches with temporal antialiasing', () async {
    scene.antiAliasingMode = AntiAliasingMode.taa;
    await expectMatch(share: 0.06);
  });

  group('without multisampling', () {
    late List<String?> printed;
    setUp(() {
      final print = debugPrint;
      printed = [];
      debugPrint = (message, {wrapWidth}) => printed.add(message);
      addTearDown(() => debugPrint = print);
    });
    Iterable<String?> warnings() =>
        printed.where((line) => line!.contains('AntiAliasingMode.msaa'));

    test('uses temporal antialiasing and warns once', () async {
      scene.antiAliasingMode = AntiAliasingMode.msaa;
      await settled();
      expect(scene.effectiveAntiAliasingMode, AntiAliasingMode.taa);
      expect(scene.antiAliasingMode, AntiAliasingMode.msaa);
      expect(scene.virtualGeometry.statistics.triangles, greaterThan(0));
      expect(warnings(), hasLength(1));
    });

    test('does not warn when the mode is up to the scene', () async {
      scene.antiAliasingMode = AntiAliasingMode.auto;
      await settled();
      expect(scene.effectiveAntiAliasingMode, AntiAliasingMode.taa);
      expect(warnings(), isEmpty);
    });

    test('keeps multisampling for meshes', () async {
      scene
        ..antiAliasingMode = AntiAliasingMode.msaa
        ..virtualGeometry.enabled = false;
      await settled();
      expect(scene.effectiveAntiAliasingMode, AntiAliasingMode.msaa);
      expect(warnings(), isEmpty);
    });

    test('keeps the other modes', () async {
      for (final mode in [
        AntiAliasingMode.none,
        AntiAliasingMode.fxaa,
        AntiAliasingMode.smaa,
      ]) {
        scene.antiAliasingMode = mode;
        await settled();
        expect(scene.effectiveAntiAliasingMode, mode);
      }
    });
  });

  test('follows a node that moves and one that leaves', () async {
    final before = await settled();
    node.localTransform = vm.Matrix4.translationValues(0.5, 0, 0);
    final moved = await settled();
    expect(_difference(before, moved).share, greaterThan(0.1));
    scene.remove(node);
    expect(_covered(await settled()), lessThan(_covered(moved) ~/ 4));
  });

  group('with joints', () {
    late SkinnedVirtualGeometry arm;
    late List<Node> joints;

    // A ball stretched along x, whose right end follows the second joint.
    setUpAll(() async {
      final shape = _bumpyBall(96, 64);
      final weights = <double>[];
      for (var v = 0; v < shape.positions.length; v += 3) {
        final end = (shape.positions[v] * 1.5 + 0.5).clamp(0.0, 1.0);
        weights.addAll([1 - end, end, 0, 0]);
      }
      arm = await SkinnedVirtualGeometry.bake(
        positions: shape.positions,
        normals: shape.normals,
        texCoords: shape.texCoords,
        indices: shape.indices,
        joints: [
          for (var v = 0; v < shape.positions.length; v += 3) ...[0, 1, 0, 0],
        ],
        weights: Float32List.fromList(weights),
        morphTargets: _swelling(shape.positions, shape.normals),
        bounds: vm.Aabb3.minMax(vm.Vector3.all(-3), vm.Vector3.all(3)),
        fallbackError: 0,
      );
    });

    Node posed(Geometry geometry) {
      joints = [Node(name: 'shoulder'), Node(name: 'hand')];
      final skin = Skin();
      skin.joints.addAll(joints);
      skin.inverseBindMatrices.addAll([
        vm.Matrix4.identity(),
        vm.Matrix4.identity(),
      ]);
      return Node(mesh: Mesh(geometry, red()))
        ..skin = skin
        ..addAll(joints);
    }

    void bend(double angle) =>
        joints[1].localTransform = vm.Matrix4.translationValues(0.3, 0.2, 0)
          ..rotateZ(angle);

    setUp(() {
      scene
        ..remove(node)
        ..add(node = posed(arm));
      bend(0.7);
    });

    test('matches the ordinary mesh in a pose', () async {
      await expectMatch(share: 0.03);
    });

    test('matches on a node that is turned and scaled', () async {
      node.localTransform = vm.Matrix4.rotationY(0.5)
        ..scaleByDouble(-0.8, 0.7, 0.9, 1);
      await expectMatch(share: 0.03);
    });

    test('follows the pose', () async {
      final before = await settled();
      bend(-0.7);
      expect(_difference(before, await settled()).share, greaterThan(0.05));
      await expectMatch(share: 0.03);
    });

    test('matches the ordinary mesh with morph targets', () async {
      final before = await settled();
      node.setMorphWeights([0.9, -0.7]);
      expect(_difference(before, await settled()).share, greaterThan(0.05));
      await expectMatch(share: 0.03);
    });

    test('reports the motion of its morph targets', () async {
      final reader = _VelocityReader();
      scene.addRenderPass(reader);
      Future<Float32List> motion(void Function(double amount) move) async {
        move(0.4);
        await settled();
        move(0.5);
        return reader.draw(scene, camera);
      }

      for (final joint in joints) {
        joint.localTransform = vm.Matrix4.identity();
      }
      final morphed = await motion(
        (amount) => node.setMorphWeights([0, 0, amount]),
      );
      node.setMorphWeights([0, 0, 0]);
      scene.virtualGeometry.enabled = false;
      _expectSameMotion(
        morphed,
        await motion((amount) {
          for (final joint in joints) {
            joint.localTransform = vm.Matrix4.translation(_shift * amount);
          }
        }),
      );
    });

    test('is drawn as the whole mesh once it is streamed', () async {
      node.setMorphWeights([0.9, -0.7]);
      final whole = await settled();
      final files = await arm.encodePages(pageBytes: 8192);
      final streamed = await SkinnedVirtualGeometry.open(
        (name) async => files[name]!,
      );
      scene
        ..remove(node)
        ..add(node = posed(streamed));
      bend(0.7);
      node.setMorphWeights([0.9, -0.7]);
      for (var i = 0; i < 200; i++) {
        await draw();
        final statistics = scene.virtualGeometry.statistics;
        if (i > 12 && statistics.pendingPages == 0) break;
      }
      final off = _difference(whole, await settled());
      printOnFailure('$off, ${scene.virtualGeometry.statistics}');
      expect(scene.virtualGeometry.statistics.streamedPages, greaterThan(2));
      expect(off.share, lessThan(0.002));
    });

    test('casts its pose into virtual shadows', () async {
      scene
        ..add(
          Node(
            mesh: Mesh(PlaneGeometry(width: 8, depth: 8), red()),
            localTransform: vm.Matrix4.translationValues(0, -1.4, 0),
          ),
        )
        ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
        ..directionalLight = DirectionalLight(
          direction: vm.Vector3(-1, -1.5, -0.7),
          intensity: 3,
          castsShadow: true,
          shadowMaxDistance: 20,
        );
      await expectMatch(share: 0.05);
      expect(shadowTriangles, greaterThan(0));
    });

    test('draws each skin in its own pose', () async {
      node.localTransform = vm.Matrix4.translationValues(-0.6, 0, 0);
      final other = posed(arm);
      joints[0].localTransform = vm.Matrix4.translationValues(0.9, -0.4, 0);
      bend(-0.4);
      scene.add(other);
      await expectMatch(share: 0.04);
    });

    test('reports the motion of its joints', () async {
      final reader = _VelocityReader();
      scene.addRenderPass(reader);
      Future<Float32List> motion() async {
        bend(0.7);
        await settled();
        bend(0.76);
        return reader.draw(scene, camera);
      }

      final clusters = await motion();
      scene.virtualGeometry.enabled = false;
      _expectSameMotion(clusters, await motion());
    });

    test('keeps its joints in its bytes', () async {
      final before = await settled();
      scene.remove(node);
      node = posed(
        SkinnedVirtualGeometry.fromBytes(
          arm.toBytes(),
          bounds: arm.localBounds,
          fallbackError: 0,
        ),
      );
      bend(0.7);
      scene.add(node);
      expect(_difference(before, await settled()).share, lessThan(0.01));
    });

    test('bakes a mesh that an importer made', () async {
      final again = await SkinnedVirtualGeometry.bakeGeometry(
        SkinnedGeometry()..uploadVertexData(
          Float32List.sublistView(arm.cpuMeshData.vertices!),
          arm.cpuMeshData.vertexCount,
          Uint32List.sublistView(arm.cpuMeshData.indices!),
          indexType: gpu.IndexType.int32,
        ),
        fallbackError: 0,
      );
      expect(again.sourceTriangleCount, arm.sourceTriangleCount);
    });
  });

  test('reports the motion of a node, where nothing is in front', () async {
    scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(vm.Vector3(0.5, 3, 0.5)), red()),
        localTransform: vm.Matrix4.translationValues(-0.3, 0, 1.2),
      ),
    );
    final reader = _VelocityReader();
    scene.addRenderPass(reader);

    Future<Float32List> motion() async {
      node.localTransform = vm.Matrix4.identity();
      await settled();
      node.localTransform = vm.Matrix4.translationValues(0.1, 0.03, 0)
        ..rotateY(0.05);
      return reader.draw(scene, camera);
    }

    final clusters = await motion();
    scene.virtualGeometry.enabled = false;
    _expectSameMotion(clusters, await motion());
  });

  test('reports no motion for a node that has stopped', () async {
    final other = Node(
      mesh: Mesh(ball, red()),
      localTransform: vm.Matrix4.translationValues(-0.9, 0, 0)
        ..scaleByDouble(0.6, 0.6, 0.6, 1),
    );
    scene.add(other);
    final reader = _VelocityReader();
    scene.addRenderPass(reader);

    Future<Float32List> motion() async {
      node.localTransform = vm.Matrix4.translationValues(0.6, 0, 0);
      await settled();
      node.localTransform = vm.Matrix4.translationValues(0.7, 0, 0);
      await draw();
      other.localTransform = other.localTransform.clone()
        ..translateByDouble(0.1, 0, 0, 1);
      return reader.draw(scene, camera);
    }

    final clusters = await motion();
    other.localTransform = other.localTransform.clone()
      ..translateByDouble(-0.1, 0, 0, 1);
    scene.virtualGeometry.enabled = false;
    _expectSameMotion(clusters, await motion());
  });

  test('matches after instances came and went for many frames', () async {
    scene.remove(node);
    Node patch(int count, double x, double y) {
      final copies = InstancedMesh(geometry: ball, material: red());
      for (var i = 0; i < count; i++) {
        copies.addInstance(
          vm.Matrix4.translationValues(x + (i % 4) * 0.25, y + i ~/ 4 * 0.25, 0)
            ..scaleByDouble(0.12, 0.12, 0.12, 1),
        );
      }
      return Node()..addComponent(InstancedMeshComponent(copies));
    }

    scene
      ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
      ..directionalLight = DirectionalLight(
        direction: vm.Vector3(-1, -1.5, -0.7),
        intensity: 3,
        castsShadow: true,
        shadowMaxDistance: 20,
      )
      ..add(patch(60, 30, 0));
    final random = math.Random(3);
    final shown = <Node>[];
    for (var frame = 0; frame < 60; frame++) {
      if (shown.length > 5) scene.remove(shown.removeAt(random.nextInt(5)));
      final added = patch(
        4 + random.nextInt(8),
        random.nextDouble() * 1.6 - 1.4,
        random.nextDouble() * 1.4 - 1,
      );
      shown.add(added);
      scene.add(added);
      await draw();
    }
    await expectMatch(share: 0.04);
    expect(shadowTriangles, greaterThan(0));
  });

  group('that sways', () {
    void stopAt(double seconds) {
      isStopped = true;
      scene.update(seconds);
    }

    test('matches the ordinary mesh', () async {
      final still = await settled();
      final sway = SurfaceSway(
        strength: 0.5,
        startHeight: -1,
        height: 1.5,
        direction: vm.Vector2(2, 1),
        speed: 2,
        gustLength: 3,
      );
      node.mesh = Mesh(ball, red()..sway = sway);
      stopAt(0.8);
      await expectMatch();
      final blown = await settled();
      expect(_difference(still, blown).share, greaterThan(0.05));
      // The wind turns, which leaves the reach as it was.
      sway.direction = vm.Vector2(-2, -1);
      scene.virtualGeometry.enabled = true;
      expect(_difference(blown, await settled()).share, greaterThan(0.05));
      await expectMatch();
      sway.strength = 0;
      scene.virtualGeometry.enabled = true;
      expect(_difference(still, await settled()).share, lessThan(0.001));
    });

    test('matches the ordinary mesh where z is up, slanted or not', () async {
      final sway = SurfaceSway(
        strength: 0.6,
        startHeight: -1,
        height: 1.5,
        direction: vm.Vector2(2, 1),
        speed: 2,
        gustLength: 3,
        upAxis: SurfaceSwayUpAxis.z,
      );
      node.mesh = Mesh(ball, red()..sway = sway);
      stopAt(0.8);
      await expectMatch();
      sway.meshUp = vm.Vector3(0, 1, 1);
      node.localTransform = vm.Matrix4.identity()
        ..setEntry(1, 0, 0.7)
        ..setEntry(2, 1, -0.4);
      scene.virtualGeometry.enabled = true;
      await expectMatch();
    });

    test('keeps the foot of a slanted mesh still', () async {
      // The ball stands on nothing but its own ground plane, up to its middle.
      node.localTransform = vm.Matrix4.identity()..setEntry(1, 0, 1.5);
      final still = await settled();
      final sway = SurfaceSway(
        strength: 0.5,
        startHeight: 1.05,
        height: 0.1,
        meshUp: vm.Vector3(0, 1, 0),
      );
      node.mesh = Mesh(ball, red()..sway = sway);
      stopAt(0.8);
      expect(_difference(still, await settled()).share, lessThan(0.001));
      // Above the world's ground its far side is high up.
      sway.meshUp = null;
      expect(_difference(still, await settled()).share, greaterThan(0.01));
    });

    test('is drawn when only its movement brings it into view', () async {
      // All of it moves by nearly the strength, from beyond the left edge.
      node
        ..localTransform = vm.Matrix4.translationValues(-4, 0, 0)
        ..mesh = Mesh(
          ball,
          red()
            ..sway = SurfaceSway(
              strength: 4,
              startHeight: -10,
              turbulence: 0,
              speed: math.pi / 2,
              gustLength: 1e6,
            ),
        );
      stopAt(1);
      await expectMatch();
    });

    test(
      'is hidden by what stands before it, however far it may sway',
      () async {
        // A small ball behind a larger one. Its foot hardly moves,
        // though its reach is more than its size.
        final behind = Node(
          mesh: Mesh(
            ball,
            red()
              ..sway = SurfaceSway(
                strength: 3,
                startHeight: -1,
                height: 40,
                speed: 1,
                gustLength: 30,
              ),
          ),
          localTransform: vm.Matrix4.identity(),
        );
        final eye = camera.position, away = -eye.normalized();
        behind.localTransform = vm.Matrix4.translation(away * 2.0)
          ..scaleByDouble(0.5, 0.5, 0.5, 1);
        scene.add(behind);
        stopAt(0.8);
        final hidden = await settled();
        final clusters = scene.virtualGeometry.statistics.clusters;
        scene.virtualGeometry.occlusionCulling = false;
        final all = await settled();
        final without = scene.virtualGeometry.statistics.clusters;
        scene.virtualGeometry.occlusionCulling = true;
        expect(_difference(hidden, all).share, lessThan(0.001));
        behind.visible = false;
        await settled();
        final alone = scene.virtualGeometry.statistics.clusters;
        printOnFailure('$clusters of $without, $alone alone');
        expect(clusters - alone, lessThan((without - alone) * 0.5));
      },
    );

    test('reports its motion', () async {
      final reader = _VelocityReader();
      scene.addRenderPass(reader);
      isStopped = true;
      node.localTransform = vm.Matrix4.translationValues(-0.05, 0, 0);
      await settled();
      node.localTransform = vm.Matrix4.identity();
      scene.update(0);
      final moved = await reader.draw(scene, camera);
      // The same step, by a sway that moves all of it.
      node
        ..localTransform = vm.Matrix4.translationValues(-0.05, 0, 0)
        ..mesh = Mesh(
          ball,
          red()
            ..sway = SurfaceSway(
              strength: 0.1,
              startHeight: -10,
              turbulence: 0,
              speed: math.pi / 2,
              gustLength: 1e6,
            ),
        );
      scene.update(3);
      await settled();
      scene.update(1);
      _expectSameMotion(await reader.draw(scene, camera), moved);
    });
  });

  test('leaves an instance out beyond its draw distance', () async {
    final instances = InstancedMesh(geometry: ball, material: red());
    instances.addInstance(vm.Matrix4.identity());
    scene.remove(node);
    scene.add(Node()..addComponent(InstancedMeshComponent(instances)));
    final drawn = await settled();
    final distance = camera.position.length;
    instances.setInstanceDrawDistance(0, distance * 1.1);
    expect(_difference(drawn, await settled()).share, lessThan(0.001));
    instances.setInstanceDrawDistance(0, distance * 0.9);
    expect(_difference(drawn, await settled()).share, greaterThan(0.05));
  });

  test('is hidden by and hides ordinary meshes', () async {
    scene.add(
      Node(
        mesh: Mesh(
          CuboidGeometry(vm.Vector3(0.5, 3, 0.5)),
          PhysicallyBasedMaterial()
            ..baseColorFactor = vm.Vector4(0.1, 0.2, 0.9, 1)
            ..metallicFactor = 0,
        ),
        localTransform: vm.Matrix4.translationValues(0.6, 0, 0.6),
      ),
    );
    await expectMatch();
  });

  test('a debug view replaces the material', () async {
    final plain = await settled();
    scene.virtualGeometry.debugView = VirtualGeometryDebugView.triangles;
    final colored = await settled();
    expect(_difference(plain, colored).share, greaterThan(0.1));
    scene.virtualGeometry
      ..debugView = VirtualGeometryDebugView.none
      ..enabled = true;
    expect(_difference(plain, await settled()).share, lessThan(0.02));
  });

  test('a larger pixel error draws fewer triangles', () async {
    await settled();
    final fine = scene.virtualGeometry.statistics.triangles;
    scene.virtualGeometry.pixelError = 32;
    await settled();
    final coarse = scene.virtualGeometry.statistics.triangles;
    expect(coarse, greaterThan(0));
    expect(coarse, lessThan(fine ~/ 2));
  });

  test('matches tinted instances', () async {
    scene.remove(node);
    final copies = InstancedMesh(geometry: ball, material: red());
    for (var i = 0; i < 9; i++) {
      copies.addInstance(
        vm.Matrix4.translationValues((i % 3 - 1) * 0.9, (i ~/ 3 - 1) * 0.9, 0)
          ..scaleByDouble(0.4, 0.4, 0.4, 1),
        color: vm.Vector4(1, 0.4 + i * 0.05, 1, 1),
      );
    }
    scene.add(Node()..addComponent(InstancedMeshComponent(copies)));
    await expectMatch(share: 0.04);
    expect(scene.virtualGeometry.statistics.instances, 9);
  });

  test('matches a cutout, seen from both sides', () async {
    final pixels = Uint8List(64 * 64 * 4);
    for (var i = 0; i < 64 * 64; i++) {
      final on = ((i % 64) ~/ 16 + (i ~/ 64) ~/ 16).isEven;
      pixels.setAll(i * 4, [255, 255, 255, on ? 255 : 0]);
    }
    final shape = _bumpyBall(96, 64);
    final cut = await VirtualGeometry.bake(
      positions: shape.positions,
      normals: shape.normals,
      texCoords: shape.texCoords,
      indices: shape.indices,
      fallbackError: 0,
      mask: VirtualGeometryMask.fromRgba(pixels, width: 64, height: 64),
    );
    node.mesh = Mesh(
      cut,
      red()
        ..alphaMode = AlphaMode.mask
        ..doubleSided = true
        ..baseColorTexture = Texture2D.fromPixels(pixels, 64, 64),
    );
    await expectMatch(share: 0.1);
  });

  group('in virtual shadow maps', () {
    final above = PerspectiveCamera(
      position: vm.Vector3(1.5, 3, 4),
      target: vm.Vector3(0, -0.6, 0),
    );

    setUp(() {
      scene
        ..directionalLight = null
        ..virtualGeometry.shadowTexelError = 0.25
        ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
        ..add(
          Node(
            mesh: Mesh(CuboidGeometry(vm.Vector3(8, 0.2, 8)), red()),
            localTransform: vm.Matrix4.translationValues(0, -1.4, 0),
          ),
        );
    });

    void addSun([ShadowCasterFaces faces = ShadowCasterFaces.front]) =>
        scene.directionalLight = DirectionalLight(
          direction: vm.Vector3(-1, -1.5, -0.7),
          intensity: 3,
          castsShadow: true,
          shadowMaxDistance: 20,
          shadowCasterFaces: faces,
        );

    test('pages that hold too much at once are drawn again', () async {
      addSun();
      final whole = await settled(above);
      scene.virtualGeometry.maxShadowClusters = 150;
      // Every page goes at once, which is more than fits.
      scene.virtualShadowMap!.pageBudget = 256;
      scene.virtualGeometry.shadowTexelError = 0.249;
      var dropped = 0;
      for (var i = 0; i < 60; i++) {
        await draw(above);
        dropped = math.max(
          dropped,
          scene.virtualGeometry.statistics.shadowDropped,
        );
      }
      expect(dropped, greaterThan(0));
      expect(scene.virtualGeometry.statistics.shadowDropped, 0);
      final off = _difference(await settled(above), whole);
      expect(off.share, lessThan(0.001));
    });

    // Held against the same shadow cast by the simplified mesh, which is the
    // full mesh here.
    Future<void> expectSameShadow({double share = 0.01}) async {
      final clusters = await settled(above);
      expect(shadowTriangles, greaterThan(0));
      expect(scene.virtualGeometry.statistics.shadowDropped, 0);
      scene.virtualGeometry.castsShadows = false;
      final mesh = await settled(above);
      node.shadowCastingMode = ShadowCastingMode.off;
      final none = await settled(above);
      expect(_difference(mesh, none).share, greaterThan(0.02));
      final off = _difference(clusters, mesh);
      printOnFailure('$off');
      expect(off.share, lessThan(share));
    }

    for (final faces in ShadowCasterFaces.values) {
      test('casts the ${faces.name} faces to the sun', () async {
        addSun(faces);
        await expectSameShadow();
      });
    }

    test('casts from a mirrored node', () async {
      addSun();
      node.localTransform = vm.Matrix4.diagonal3Values(-0.8, 0.6, 0.9);
      await expectSameShadow();
    });

    test('casts for a spot light', () async {
      scene.add(
        Node(localTransform: vm.Matrix4.translationValues(1, 3, 0.5))
          ..addComponent(
            SpotLightComponent(
              SpotLight(
                direction: vm.Vector3(-0.3, -1, -0.15),
                intensity: 60,
                range: 12,
                outerConeAngle: 0.8,
                castsShadow: true,
              ),
            ),
          ),
      );
      await expectSameShadow();
    });

    test('casts for a point light', () async {
      scene.add(
        Node(localTransform: vm.Matrix4.translationValues(1, 2, 0.5))
          ..addComponent(
            PointLightComponent(
              PointLight(intensity: 40, range: 12, castsShadow: true),
            ),
          ),
      );
      await expectSameShadow();
    });

    test('casts from a surface that sways', () async {
      addSun();
      node.mesh = Mesh(
        ball,
        red()..sway = SurfaceSway(strength: 0.6, startHeight: -1, height: 2),
      );
      isStopped = true;
      scene.update(0.9);
      await expectSameShadow();
    });

    test('follows a node that moves', () async {
      addSun();
      await settled(above);
      for (var i = 1; i <= 8; i++) {
        node.localTransform = vm.Matrix4.translationValues(i * 0.08, 0, 0);
        await draw(above);
      }
      await expectSameShadow();
    });

    test('leaves the channels of other lights alone', () async {
      addSun();
      node.lightChannelMask = 2;
      scene.directionalLight!.shadowCasterChannelMask = 1;
      await settled(above);
      expect(shadowTriangles, 0);
    });
  });

  group('shaded by a .fmat', () {
    late FmatBytesLibrary materials, plain;
    setUpAll(() async {
      final impellerc = await findImpellerC();
      final cache = Directory.systemTemp.createTempSync('geometry_fmat_');
      addTearDown(() => cache.deleteSync(recursive: true));
      final compiler = FmatRuntimeCompiler(
        impellerc: impellerc,
        shaderLibDirectory: impellerc.resolve('./shader_lib'),
        includeDirectories: [Directory('../scene3d/shaders').absolute.uri],
        cacheDirectory: cache,
      );
      Future<FmatBytesLibrary> load(String source) async {
        final compiled = await compiler.compile(source);
        return FmatBytesLibrary.load(compiled.shaderBundle, compiled.sidecar);
      }

      materials = await load(_painted);
      plain = await load(_plain);
    });

    test('matches the ordinary mesh', () async {
      final painted = materials.createMaterial('Painted')
        ..parameters.setVec3('paint', vm.Vector3(0.8, 0.15, 0.1));
      node.mesh = Mesh(ball, red()..virtualGeometryMaterial = painted);
      await expectMatch();
    });

    test('follows a parameter, and goes back to the material', () async {
      final painted = materials.createMaterial('Painted')
        ..parameters.setVec3('paint', vm.Vector3(0.8, 0.15, 0.1));
      final material = red()..virtualGeometryMaterial = painted;
      node.mesh = Mesh(ball, material);
      expect(_covered(await settled()), greaterThan(_size * _size ~/ 10));
      painted.parameters.setVec3('paint', vm.Vector3(0.1, 0.15, 0.8));
      expect(_covered(await settled()), 0);
      material.virtualGeometryMaterial = null;
      await expectMatch();
    });

    test('two shapes keep parameters of their own', () async {
      FmatMaterial paint(double r, double b) =>
          materials.createMaterial('Painted')
            ..parameters.setVec3('paint', vm.Vector3(r, 0.15, b));
      node.mesh = Mesh(ball, red()..virtualGeometryMaterial = paint(0.8, 0.1));
      final alone = _covered(await settled());
      scene.add(
        Node(
          mesh: Mesh(ball, red()..virtualGeometryMaterial = paint(0.1, 0.8)),
          localTransform: vm.Matrix4.translationValues(0, 0, -6),
        ),
      );
      expect(_covered(await settled()), closeTo(alone, alone * 0.02));
    });

    test('rejects a material without the parameters', () {
      expect(
        () => red().virtualGeometryMaterial = plain.createMaterial('Plain'),
        throwsArgumentError,
      );
    });
  });

  test('a new material costs no frame of simplified meshes', () async {
    final shape = _bumpyBall(96, 64);
    final coarse = await VirtualGeometry.bake(
      positions: shape.positions,
      normals: shape.normals,
      texCoords: shape.texCoords,
      indices: shape.indices,
      fallbackError: 0.4,
    );
    scene
      ..remove(node)
      ..add(Node(mesh: Mesh(coarse, red())));
    final before = await settled();
    // Behind the camera, so only the other ball can change the picture.
    scene.add(
      Node(
        mesh: Mesh(coarse, red()),
        localTransform: vm.Matrix4.translationValues(0, 0, 40),
      ),
    );
    var worst = 0.0;
    for (var i = 0; i < 6; i++) {
      worst = math.max(worst, _difference(before, await draw()).share);
    }
    expect(worst, lessThan(0.002));
  });

  test('an orthographic camera draws the simplified mesh', () async {
    await settled();
    final view = OrthographicCamera(
      position: vm.Vector3(0, 0, 4),
      target: vm.Vector3.zero(),
      projection: OrthographicProjection(
        size: const OrthographicSize.height(4),
      ),
    );
    expect(_covered(await settled(view)), greaterThan(_size * _size ~/ 10));
  });

  group('displaced', () {
    // Ridges that repeat, and that run in no direction of the triangles.
    SurfaceDisplacement ridges({double scale = 0.3, double repeat = 2}) =>
        SurfaceDisplacement(
          Float32List.fromList([
            for (var i = 0; i < 64 * 64; i++)
              0.5 +
                  0.3 * math.sin((i % 64 + 2 * (i ~/ 64)) * math.pi / 16) +
                  0.2 * math.cos(i ~/ 64 * math.pi / 8),
          ]),
          width: 64,
          height: 64,
          scale: scale,
          repeat: repeat,
          error: 0.001,
        );

    // A sheet that is wavy itself, with few triangles.
    ({
      Float32List positions,
      Float32List normals,
      Float32List uvs,
      List<int> indices,
    })
    sheet() {
      const side = 12;
      final positions = <double>[], normals = <double>[], uvs = <double>[];
      final indices = <int>[];
      for (var y = 0; y <= side; y++) {
        for (var x = 0; x <= side; x++) {
          final u = x / side, v = y / side;
          positions.addAll([
            u * 2.4 - 1.2,
            1.2 - v * 2.4,
            math.sin(u * 5) * 0.2,
          ]);
          normals.addAll(
            (vm.Vector3(
              -math.cos(u * 5) * 0.2 * 5 / 2.4,
              0,
              1,
            )..normalize()).storage,
          );
          uvs.addAll([u, v]);
          if (x == side || y == side) continue;
          final i = y * (side + 1) + x;
          indices.addAll([i, i + side + 1, i + 1]);
          indices.addAll([i + 1, i + side + 1, i + side + 2]);
        }
      }
      return (
        positions: Float32List.fromList(positions),
        normals: Float32List.fromList(normals),
        uvs: Float32List.fromList(uvs),
        indices: indices,
      );
    }

    late VirtualGeometry flat, baked;
    setUpAll(() async {
      final shape = sheet();
      Future<VirtualGeometry> bake(SurfaceDisplacement? displacement) =>
          VirtualGeometry.bake(
            positions: shape.positions,
            normals: shape.normals,
            texCoords: shape.uvs,
            indices: shape.indices,
            displacement: displacement,
            fallbackError: 0,
          );
      flat = await bake(null);
      baked = await bake(ridges());
    });
    setUp(() => scene.virtualGeometry.displacementPixels = 1);
    tearDown(() => flat.displacement = null);

    test('matches the shape that is baked in', () async {
      node.mesh = Mesh(flat, red());
      final before = await settled();
      flat.displacement = ridges();
      final drawn = await settled();
      final statistics = scene.virtualGeometry.statistics;
      expect(statistics.displacedPieces, greaterThan(flat.sourceTriangleCount));
      expect(statistics.dropped, 0);
      node.mesh = Mesh(baked, red());
      final off = _difference(drawn, await settled());
      printOnFailure('$off');
      expect(_difference(before, drawn).share, greaterThan(0.2));
      expect(off.share, lessThan(0.05));
      expect(off.mean, lessThan(3));
    });

    test('is not split where it is too shallow to see', () async {
      node.mesh = Mesh(flat..displacement = ridges(scale: 0.0005), red());
      final drawn = await settled();
      final statistics = scene.virtualGeometry.statistics;
      expect(statistics.displacedPieces, 0);
      expect(statistics.clusters, greaterThan(0));
      flat.displacement = null;
      expect(_difference(drawn, await settled()).share, lessThan(0.01));
    });

    test('matches it turned, scaled and mirrored', () async {
      node
        ..mesh = Mesh(flat..displacement = ridges(), red())
        ..localTransform = (vm.Matrix4.rotationY(0.7)
          ..scaleByDouble(-0.8, 0.9, 0.8, 1));
      final drawn = await settled();
      node.mesh = Mesh(baked, red());
      final off = _difference(drawn, await settled());
      printOnFailure('$off');
      expect(off.share, lessThan(0.05));
    });

    test('has no gaps between its triangles', () async {
      // Close, and with fewer splits, where the edges of large triangles and of
      // small ones meet.
      node.mesh = Mesh(flat..displacement = ridges(scale: 0.15), red());
      for (final pixels in [2.0, 5.0, 11.0]) {
        scene.virtualGeometry.displacementPixels = pixels;
        for (final x in [-0.4, 0.1, 0.45]) {
          final picture = await settled(
            PerspectiveCamera(
              position: vm.Vector3(x, 0.2, 0.9),
              target: vm.Vector3(x * 0.5, 0, 0),
            ),
          );
          var least = 255;
          for (var i = 3; i < picture.length; i += 4) {
            least = math.min(least, picture[i]);
          }
          expect(least, 255, reason: '$pixels pixels from $x');
        }
      }
    });

    test('casts the shadow of the shape that is baked in', () async {
      scene
        ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
        ..directionalLight = DirectionalLight(
          direction: vm.Vector3(-1, -0.4, -0.6),
          intensity: 3,
          castsShadow: true,
          shadowMaxDistance: 20,
        );
      node.mesh = Mesh(flat..displacement = ridges(), red());
      final drawn = await settled();
      node.mesh = Mesh(baked, red());
      final off = _difference(drawn, await settled());
      printOnFailure('$off');
      expect(off.share, lessThan(0.08));
    });

    test('can be streamed', () async {
      node.mesh = Mesh(flat..displacement = ridges(), red());
      final whole = await settled();
      final files = await flat.encodePages(pageBytes: 4096);
      final streamed = await VirtualGeometry.open((name) async => files[name]!);
      node.mesh = Mesh(streamed..displacement = ridges(), red());
      for (var i = 0; i < 30; i++) {
        await draw();
      }
      expect(_difference(whole, await settled()).share, lessThan(0.002));
    });

    test('grows its bounds, and shrinks them again', () {
      final still = vm.Aabb3.copy(flat.localBounds!);
      flat.displacement = ridges();
      expect(flat.localBounds!.max.z, greaterThan(still.max.z + 0.1));
      flat.displacement = null;
      expect(flat.localBounds!.max.z, closeTo(still.max.z, 1e-6));
    });
  });

  group('streamed', () {
    late Map<String, Uint8List> files;
    late List<String> loads;
    var isOffline = false;

    setUpAll(() async => files = await ball.encodePages(pageBytes: 8192));
    setUp(() {
      loads = [];
      isOffline = false;
    });

    Future<VirtualGeometry> open() => VirtualGeometry.open((name) async {
      loads.add(name);
      if (isOffline) throw StateError('offline');
      return files[name]!;
    });

    Future<Uint8List> loaded() async {
      for (var i = 0; i < 200; i++) {
        await draw();
        final statistics = scene.virtualGeometry.statistics;
        if (i > 12 && statistics.pendingPages == 0) break;
      }
      return settled();
    }

    test('is drawn as the whole mesh once its pages are there', () async {
      final whole = await settled();
      final geometry = await open();
      expect(geometry.isStreamed, isTrue);
      expect(geometry.sourceTriangleCount, ball.sourceTriangleCount);
      node.mesh = Mesh(geometry, red());
      final pages = await loaded();
      expect(loads.length, greaterThan(4));
      expect(loads.toSet(), hasLength(loads.length));
      final off = _difference(whole, pages);
      printOnFailure('$off, ${scene.virtualGeometry.statistics}');
      expect(off.share, lessThan(0.001));
      expect(
        scene.virtualGeometry.statistics.streamedPages,
        lessThanOrEqualTo(files.length),
      );
      expect(geometry.toBytes, throwsStateError);
    });

    test('has no holes while its pages are missing', () async {
      final whole = await settled();
      final geometry = await open();
      isOffline = true;
      final errors = <Object>[];
      scene.virtualGeometry
        ..streamingRetryDelay = const Duration(milliseconds: 20)
        ..onStreamingError = (error, _) => errors.add(error);
      node.mesh = null;
      final empty = await settled();
      node.mesh = Mesh(geometry, red());
      final coarse = await settled();
      expect(errors, isNotEmpty);
      expect(scene.virtualGeometry.statistics.streamedPages, 1);
      // The outline may be coarser, but all of the background is around it.
      bool isBackground(int pixel) {
        for (var c = pixel * 4; c < pixel * 4 + 4; c++) {
          if (coarse[c] != empty[c]) return false;
        }
        return true;
      }

      final outside = <int>{0}, next = [0];
      while (next.isNotEmpty) {
        final pixel = next.removeLast(), x = pixel % _size;
        for (final near in [
          if (x > 0) pixel - 1,
          if (x < _size - 1) pixel + 1,
          pixel - _size,
          pixel + _size,
        ]) {
          if (near < 0 || near >= _size * _size) continue;
          if (isBackground(near) && outside.add(near)) next.add(near);
        }
      }
      final background = [
        for (var i = 0; i < _size * _size; i++)
          if (isBackground(i)) i,
      ];
      expect(isBackground(0), isTrue);
      expect(background.length, lessThan(_size * _size * 3 ~/ 4));
      expect(background.toSet().difference(outside), isEmpty);

      isOffline = false;
      final pages = await loaded();
      expect(scene.virtualGeometry.statistics.streamedPages, greaterThan(4));
      expect(_difference(whole, pages).share, lessThan(0.001));
    });

    test('keeps its pages when other geometry joins', () async {
      node.mesh = Mesh(await open(), red());
      final before = await loaded();
      loads.clear();
      for (var i = 0; i < 3; i++) {
        final shape = _bumpyBall(48 + i * 16, 32);
        scene.add(
          Node(
            mesh: Mesh(
              await VirtualGeometry.bake(
                positions: shape.positions,
                normals: shape.normals,
                indices: shape.indices,
              ),
              red(),
            ),
            // Out of sight.
            localTransform: vm.Matrix4.translationValues(0, 0, 60),
          ),
        );
        final now = await settled();
        expect(_difference(before, now).share, lessThan(0.001));
      }
      expect(loads, isEmpty);
    });

    test('casts the shadow of the whole mesh', () async {
      scene.directionalLight = DirectionalLight(
        direction: vm.Vector3(-1, -1, -1),
        intensity: 3,
        castsShadow: true,
      );
      scene.virtualShadowMap = VirtualShadowMap();
      scene.add(
        Node(
          mesh: Mesh(PlaneGeometry(width: 8, depth: 8), red()),
          localTransform: vm.Matrix4.translationValues(0, -1.2, 0),
        ),
      );
      final whole = await settled();
      node.mesh = Mesh(await open(), red());
      final pages = await loaded();
      final off = _difference(whole, pages);
      printOnFailure('$off, ${scene.virtualGeometry.statistics}');
      expect(shadowTriangles, greaterThan(0));
      expect(off.share, lessThan(0.005));
    });
  });

  group('foliage', () {
    final leaf = PhysicallyBasedMaterial()
      ..baseColorFactor = vm.Vector4(0.8, 0.3, 0.1, 1)
      ..metallicFactor = 0
      ..roughnessFactor = 0.8
      ..doubleSided = true;
    late VirtualGeometry crown;
    final nearby = PerspectiveCamera(
      position: vm.Vector3(0.3, 0.8, 2.6),
      target: vm.Vector3.zero(),
    );

    Future<VirtualGeometry> bakeCrown({
      VirtualGeometryMask? mask,
      FoliageOptions options = const FoliageOptions(),
      int placements = 80,
      int fallbackTriangles = 1000000,
    }) {
      final twig = _twig(24);
      final random = math.Random(4);
      return VirtualGeometry.bakeFoliage(
        positions: twig.positions,
        normals: twig.normals,
        texCoords: twig.texCoords,
        indices: twig.indices,
        mask: mask,
        options: options,
        fallbackTriangles: fallbackTriangles,
        placements: [
          for (var i = 0; i < placements; i++)
            vm.Matrix4.translationValues(
                (random.nextDouble() - 0.5) * 1.5,
                (random.nextDouble() - 0.5) * 1.5,
                (random.nextDouble() - 0.5) * 1.5,
              )
              ..rotateY(random.nextDouble() * 6)
              ..scaleByDouble(i.isEven ? 1 : -1, 1.2, 0.9, 1),
        ],
        placementShades: [
          for (var i = 0; i < placements; i++) 0.5 + 0.5 * random.nextDouble(),
        ],
      );
    }

    // The colors of a picture together, less those of an empty one.
    Future<List<double>> light(Camera from) async {
      final pixels = await settled(from);
      final mesh = node.mesh;
      node.mesh = null;
      final empty = await settled(from);
      node.mesh = mesh;
      final sums = [0.0, 0.0, 0.0];
      for (var i = 0; i < pixels.length; i++) {
        if (i % 4 < 3) sums[i % 4] += (pixels[i] - empty[i]).abs();
      }
      return sums;
    }

    setUp(() async {
      crown = await bakeCrown();
      node.mesh = Mesh(crown, leaf);
    });

    test('matches the ordinary mesh up close', () async {
      await expectMatch(share: 0.06, from: nearby);
    });

    // The voxels cover and shade as the leaves they stand for do.
    Future<void> expectSameLight(double tolerance) async {
      final far = PerspectiveCamera(
        position: vm.Vector3(1, 3, 9),
        target: vm.Vector3.zero(),
        fovRadiansY: 0.3,
      );
      scene.virtualGeometry.pixelError = 24;
      final voxels = await light(far);
      expect(scene.virtualGeometry.statistics.clusters, greaterThan(0));
      expect(
        scene.virtualGeometry.statistics.triangles,
        lessThan(crown.sourceTriangleCount * 3 ~/ 5),
      );
      scene.virtualGeometry.enabled = false;
      final leaves = await light(far);
      printOnFailure('$voxels for $leaves');
      expect(leaves[0], greaterThan(50000));
      expect(voxels[0], closeTo(leaves[0], leaves[0] * tolerance));
      expect(voxels[1], closeTo(leaves[1], leaves[1] * tolerance));
    }

    test('stays as dense and bright from afar', () => expectSameLight(0.2));

    group('streamed', () {
      late VirtualGeometry crown;
      late Map<String, Uint8List> files;
      late List<String> loads;
      var isOffline = false;
      final afar = PerspectiveCamera(
        position: vm.Vector3(1, 3, 9),
        target: vm.Vector3.zero(),
        fovRadiansY: 0.3,
      );
      setUpAll(() async {
        crown = await bakeCrown(placements: 500);
        files = await crown.encodePages(pageBytes: 4096);
      });
      setUp(() {
        node.mesh = Mesh(crown, leaf);
        loads = [];
        isOffline = false;
      });

      Future<VirtualGeometry> open() => VirtualGeometry.open((name) async {
        if (isOffline) throw StateError('offline');
        loads.add(name);
        return files[name]!;
      });

      Future<Uint8List> loaded(Camera from) async {
        for (var i = 0; i < 200; i++) {
          await draw(from);
          final statistics = scene.virtualGeometry.statistics;
          if (i > 20 && statistics.pendingPages == 0) break;
        }
        return settled(from);
      }

      test('is drawn as the whole of it once its pages are there', () async {
        final near = await settled(nearby);
        scene.virtualGeometry.pixelError = 60;
        final far = await settled(afar);
        final geometry = await open();
        expect(geometry.isStreamed, isTrue);
        expect(geometry.sourceTriangleCount, crown.sourceTriangleCount);
        expect(geometry.fallbackError, crown.fallbackError);
        node.mesh = Mesh(geometry, leaf);
        expect(_difference(far, await loaded(afar)).share, lessThan(0.001));
        final before = loads.length;
        scene.virtualGeometry.pixelError = 0.25;
        final pages = await loaded(nearby);
        final off = _difference(near, pages);
        printOnFailure('$off, ${scene.virtualGeometry.statistics}, $loads');
        expect(off.share, lessThan(0.001));
        expect(before, lessThan(files.length));
        expect(loads.length, greaterThan(before));
        expect(loads.toSet(), hasLength(loads.length));
      });

      test('stays as dense while its pages are missing', () async {
        final whole = await light(nearby);
        final geometry = await open();
        isOffline = true;
        scene.virtualGeometry.onStreamingError = (_, _) {};
        node.mesh = Mesh(geometry, leaf);
        final coarse = await light(nearby);
        printOnFailure('$coarse for $whole');
        expect(coarse[0], closeTo(whole[0], whole[0] * 0.35));
      });

      test('casts the shadow of the whole of it', () async {
        scene
          ..directionalLight = DirectionalLight(
            direction: vm.Vector3(-0.3, -1, -0.2),
            intensity: 3,
            castsShadow: true,
          )
          ..virtualShadowMap = VirtualShadowMap()
          ..add(
            Node(
              mesh: Mesh(PlaneGeometry(width: 8, depth: 8), red()),
              localTransform: vm.Matrix4.translationValues(0, -1.2, 0),
            ),
          );
        final whole = await settled(nearby);
        node.mesh = Mesh(await open(), leaf);
        final pages = await loaded(nearby);
        final off = _difference(whole, pages);
        printOnFailure('$off, ${scene.virtualGeometry.statistics}');
        expect(shadowTriangles, greaterThan(0));
        expect(off.share, lessThan(0.01));
      });
    });

    test('does not flicker from afar', () async {
      PerspectiveCamera at(double x) => PerspectiveCamera(
        position: vm.Vector3(1 + x, 3, 9),
        target: vm.Vector3(x, 0, 0),
        fovRadiansY: 0.3,
      );
      // How much a pixel changes and changes back over three frames, while the
      // view creeps along.
      Future<double> flicker(double step) async {
        await settled(at(0));
        final frames = [for (var i = 0; i < 24; i++) await draw(at(i * step))];
        var sum = 0.0;
        for (var i = 1; i < 23; i++) {
          for (var p = 0; p < frames[i].length; p += 4) {
            final before = frames[i][p] - frames[i - 1][p];
            final after = frames[i][p] - frames[i + 1][p];
            if (before * after > 0) {
              sum += math.min(before.abs(), after.abs());
            }
          }
        }
        return sum / 22 / (_size * _size);
      }

      scene.virtualGeometry.pixelError = 4;
      expect(await flicker(0), lessThan(0.005));
      final clusters = await flicker(0.002);
      scene.virtualGeometry.enabled = false;
      expect(clusters, lessThan(await flicker(0.002) * 1.25));
    });

    test('takes the color of its texture from afar, with a cutout', () async {
      final pixels = Uint8List(32 * 32 * 4);
      for (var i = 0; i < 32 * 32; i++) {
        final x = i % 32 - 15.5, y = i ~/ 32 - 15.5;
        final on = x * x + y * y < 15 * 15;
        pixels.setAll(i * 4, [250, 120, 60, on ? 255 : 0]);
      }
      crown = await bakeCrown(
        mask: VirtualGeometryMask.fromRgba(pixels, width: 32, height: 32),
      );
      node.mesh = Mesh(
        crown,
        PhysicallyBasedMaterial()
          ..metallicFactor = 0
          ..roughnessFactor = 0.8
          ..doubleSided = true
          ..alphaMode = AlphaMode.mask
          ..baseColorTexture = Texture2D.fromPixels(pixels, 32, 32),
      );
      await expectSameLight(0.25);
    });

    test('matches without placements', () async {
      final twig = _twig(500, radius: 0.8);
      node.mesh = Mesh(
        await VirtualGeometry.bakeFoliage(
          positions: twig.positions,
          normals: twig.normals,
          indices: twig.indices,
          fallbackTriangles: 100000,
        ),
        leaf,
      );
      await expectMatch(share: 0.06, from: nearby);
    });

    test('draws the same from its bytes', () async {
      final before = await settled(nearby);
      node.mesh = Mesh(VirtualGeometry.fromBytes(crown.toBytes()), leaf);
      final after = await settled(nearby);
      expect(_difference(before, after).share, lessThan(0.002));
    });

    test('joins and leaves a scene that is drawn', () async {
      final alone = await settled(nearby);
      final other = Node(
        mesh: Mesh(await bakeCrown(placements: 1200), leaf),
        localTransform: vm.Matrix4.translationValues(40, 0, 0),
      );
      scene.add(other);
      await settled(nearby);
      scene.remove(other);
      expect(_difference(alone, await settled(nearby)).share, lessThan(0.002));
      scene.add(other..localTransform = vm.Matrix4.identity());
      expect(
        _difference(alone, await settled(nearby)).share,
        greaterThan(0.05),
      );
    });

    test('casts the shadow of the ordinary mesh', () async {
      final above = PerspectiveCamera(
        position: vm.Vector3(1.5, 3, 4),
        target: vm.Vector3(0, -0.6, 0),
      );
      scene
        ..virtualGeometry.shadowTexelError = 0.25
        ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
        ..directionalLight = DirectionalLight(
          direction: vm.Vector3(-1, -1.5, -0.7),
          intensity: 3,
          castsShadow: true,
          shadowMaxDistance: 20,
        )
        ..add(
          Node(
            mesh: Mesh(CuboidGeometry(vm.Vector3(8, 0.2, 8)), red()),
            localTransform: vm.Matrix4.translationValues(0, -1.4, 0),
          ),
        );
      final clusters = await settled(above);
      expect(shadowTriangles, greaterThan(0));
      scene.virtualGeometry.castsShadows = false;
      final mesh = await settled(above);
      node.shadowCastingMode = ShadowCastingMode.off;
      final none = await settled(above);
      expect(_difference(mesh, none).share, greaterThan(0.02));
      expect(_difference(clusters, mesh).share, lessThan(0.03));
    });

    test('checks what it is given', () {
      final twig = _twig(4);
      Future<void> bake({
        List<int>? leaves,
        List<vm.Matrix4>? placements,
        List<double>? shades,
        double? coverage,
      }) => VirtualGeometry.bakeFoliage(
        positions: twig.positions,
        indices: twig.indices,
        leafOfTriangle: leaves,
        placements: placements,
        placementShades: shades,
        leafCoverage: coverage,
      );
      expect(bake(leaves: [0]), throwsArgumentError);
      expect(bake(placements: []), throwsArgumentError);
      expect(bake(placements: [vm.Matrix4.zero()]), throwsArgumentError);
      expect(bake(shades: [1]), throwsArgumentError);
      expect(bake(coverage: 0), throwsArgumentError);
    });
  });

  test('bytes read back as the same geometry', () {
    final back = VirtualGeometry.fromBytes(ball.toBytes(), fallbackError: 0);
    expect(back.sourceTriangleCount, ball.sourceTriangleCount);
    expect(back.clusterCount, ball.clusterCount);
  });
}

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

  /// Draws a frame of [scene] and reads its velocity.
  Future<Float32List> draw(Scene scene, Camera camera) async {
    final recorder = ui.PictureRecorder();
    scene.render(
      camera,
      ui.Canvas(recorder),
      viewport: ui.Rect.fromLTWH(0, 0, _size.toDouble(), _size.toDouble()),
    );
    recorder.endRecording().dispose();
    final image = velocity!.asHostImage() as ui.Image;
    final bytes = await image.toByteData(
      format: ui.ImageByteFormat.rawExtendedRgba128,
    );
    image.dispose();
    return bytes!.buffer.asFloat32List();
  }
}

void _expectSameMotion(Float32List actual, Float32List expected) {
  var moving = 0, off = 0;
  for (var i = 0; i < expected.length; i += 4) {
    if (expected[i + 2] > 0.5) moving++;
    final isSame =
        (expected[i + 2] - actual[i + 2]).abs() < 0.5 &&
        (expected[i] - actual[i]).abs() < 0.001 &&
        (expected[i + 1] - actual[i + 1]).abs() < 0.001;
    if (!isSame) off++;
  }
  printOnFailure('$moving moving, $off off');
  expect(moving, greaterThan(expected.length ~/ 4 ~/ 10));
  expect(off, lessThan(moving ~/ 25));
}

int _covered(Uint8List pixels) {
  var n = 0;
  for (var i = 0; i < pixels.length; i += 4) {
    if (pixels[i] > pixels[i + 2] + 40) n++;
  }
  return n;
}

({double share, double mean}) _difference(Uint8List a, Uint8List b) {
  var off = 0, sum = 0;
  for (var i = 0; i < a.length; i += 4) {
    var worst = 0;
    for (var c = 0; c < 4; c++) {
      worst = math.max(worst, (a[i + c] - b[i + c]).abs());
    }
    sum += worst;
    if (worst > 12) off++;
  }
  return (share: off / (a.length ~/ 4), mean: sum / (a.length ~/ 4));
}

({
  Float32List positions,
  Float32List normals,
  Float32List texCoords,
  Uint32List indices,
})
_bumpyBall(int around, int up) {
  vm.Vector3 at(double u, double v) {
    final a = u * 2 * math.pi, b = v * math.pi;
    final r = 1 + 0.06 * math.sin(6 * a) * math.sin(b) * math.sin(5 * b);
    return vm.Vector3(
      r * math.sin(b) * math.cos(a),
      r * math.cos(b),
      -r * math.sin(b) * math.sin(a),
    );
  }

  final positions = <double>[], normals = <double>[], texCoords = <double>[];
  for (var j = 0; j <= up; j++) {
    for (var i = 0; i <= around; i++) {
      final u = i / around, v = j / up;
      final p = at(u, v);
      final inner = v.clamp(0.002, 0.998);
      final n = (at(u, inner + 0.001) - at(u, inner - 0.001)).cross(
        at(u + 0.001, inner) - at(u - 0.001, inner),
      )..normalize();
      if (n.dot(p) < 0) n.negate();
      positions.addAll([p.x, p.y, p.z]);
      normals.addAll([n.x, n.y, n.z]);
      texCoords.addAll([u, v]);
    }
  }
  final indices = <int>[];
  for (var j = 0; j < up; j++) {
    for (var i = 0; i < around; i++) {
      final a = j * (around + 1) + i, b = a + around + 1;
      if (j > 0) indices.addAll([a, b, a + 1]);
      if (j < up - 1) indices.addAll([a + 1, b, b + 1]);
    }
  }
  return (
    positions: Float32List.fromList(positions),
    normals: Float32List.fromList(normals),
    texCoords: Float32List.fromList(texCoords),
    indices: Uint32List.fromList(indices),
  );
}

/// [leaves] square leaves at every angle in a ball.
({
  Float32List positions,
  Float32List normals,
  Float32List texCoords,
  Uint32List indices,
})
_twig(int leaves, {double radius = 0.25}) {
  final random = math.Random(9);
  vm.Vector3 direction() {
    while (true) {
      final v = vm.Vector3(
        random.nextDouble() * 2 - 1,
        random.nextDouble() * 2 - 1,
        random.nextDouble() * 2 - 1,
      );
      if (v.length2 > 0.01 && v.length2 < 1) return v;
    }
  }

  final positions = <double>[], normals = <double>[], texCoords = <double>[];
  final indices = <int>[];
  for (var i = 0; i < leaves; i++) {
    final center = direction()..scale(radius);
    final normal = direction()..normalize();
    final right = normal.cross(direction())..normalize();
    final up = normal.cross(right);
    final first = positions.length ~/ 3;
    for (final (x, y) in const [(0, 0), (1, 0), (1, 1), (0, 1)]) {
      final p = center + right * ((x - 0.5) * 0.09) + up * ((y - 0.5) * 0.09);
      positions.addAll([p.x, p.y, p.z]);
      normals.addAll([normal.x, normal.y, normal.z]);
      texCoords.addAll([x.toDouble(), y.toDouble()]);
    }
    indices.addAll([
      for (final k in const [0, 1, 2, 0, 2, 3]) first + k,
    ]);
  }
  return (
    positions: Float32List.fromList(positions),
    normals: Float32List.fromList(normals),
    texCoords: Float32List.fromList(texCoords),
    indices: Uint32List.fromList(indices),
  );
}
