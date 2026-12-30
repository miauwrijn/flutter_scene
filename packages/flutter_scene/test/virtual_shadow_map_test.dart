// The scene's virtual shadow map on a real GPU context: asked for by the view,
// drawn page by page, kept while nothing moves, and dropped for cascades.
// Needs Flutter GPU (run with --enable-impeller).
@TestOn('vm')
library;

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_casters.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_marks.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_renderer.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

const _size = 128;

void main() {
  if (!gpuAvailable()) {
    test('virtual shadow map', () {}, skip: 'needs Flutter GPU');
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();
  late Scene scene;
  late Node box;
  late Node ground;
  late DirectionalLight sun;
  // Above the ground, looking straight down on a box that hovers beside the
  // spot its shadow falls on.
  final camera = PerspectiveCamera(
    position: vm.Vector3(0, 10, 0),
    target: vm.Vector3.zero(),
    up: vm.Vector3(0, 0, 1),
  );

  setUp(() async {
    await Scene.initializeStaticResources();
    sun = DirectionalLight(
      direction: vm.Vector3(1, -1, 0),
      castsShadow: true,
      intensity: 3,
      shadowMaxDistance: 30,
    );
    final white = PhysicallyBasedMaterial()
      ..metallicFactor = 0
      ..roughnessFactor = 1;
    box = Node(
      mesh: Mesh(CuboidGeometry(vm.Vector3(1, 0.2, 1)), white),
      localTransform: vm.Matrix4.translationValues(-1, 2, 0),
    );
    scene = Scene()
      ..virtualShadowMap = VirtualShadowMap(texelSize: 0.01, maxPages: 256)
      ..environmentIntensity = 0.2
      ..directionalLight = sun
      ..add(
        ground = Node(
          mesh: Mesh(CuboidGeometry(vm.Vector3(40, 0.1, 40)), white),
        ),
      )
      ..add(box);
  });
  tearDown(() => scene.dispose());

  Future<Uint8List> draw() async {
    final recorder = ui.PictureRecorder();
    scene.render(
      camera,
      ui.Canvas(recorder),
      viewport: ui.Rect.fromLTWH(0, 0, _size.toDouble(), _size.toDouble()),
    );
    final picture = recorder.endRecording();
    final image = await picture.toImage(_size, _size);
    final bytes = (await image.toByteData())!.buffer.asUint8List();
    image.dispose();
    picture.dispose();
    // The scene holds its frames while the GPU is behind, and readbacks land
    // in their own time.
    await Future<void>.delayed(const Duration(milliseconds: 5));
    return bytes;
  }

  // Now and then the test device reads back a frame with rows missing.
  bool isWhole(Uint8List pixels) {
    for (var i = 3; i < pixels.length; i += 4) {
      if (pixels[i] == 0) return false;
    }
    return true;
  }

  Future<Uint8List> drawUntil(bool Function(Uint8List pixels) done) async {
    final clock = Stopwatch()..start();
    while (true) {
      final pixels = await draw();
      if (done(pixels)) return pixels;
      if (clock.elapsed > const Duration(seconds: 25)) {
        fail('The frame never got there.');
      }
    }
  }

  // The brightness of the ground at world ([x], [z]).
  int brightness(Uint8List pixels, double x, double z) {
    final point = camera.worldToScreen(
      vm.Vector3(x, 0.05, z),
      const Size2D(_size * 1.0, _size * 1.0),
    )!;
    return pixels[(point.y.floor() * _size + point.x.floor()) * 4];
  }

  // The box is two units up and the sun falls at 45 degrees, so its shadow
  // lies two units along x from it.
  bool isShadowedAt(Uint8List pixels, double x) =>
      brightness(pixels, x, 0) < brightness(pixels, x, 2.5) - 30;

  VirtualShadowPageCache pages() => scene.debugVirtualShadowPages!;

  Iterable<VirtualShadowSlot> fine() =>
      pages().slots.values.where((slot) => slot.page.level < 2 && slot.isDrawn);

  test('shadows the ground, first coarse and then from fine pages', () async {
    final first = await drawUntil((_) => pages().slots.isNotEmpty);
    expect(first, isNotEmpty);
    final settled = await drawUntil((_) => fine().isNotEmpty);
    expect(settled, isNotEmpty);
    final pixels = await drawUntil((pixels) => isShadowedAt(pixels, 1));
    expect(isShadowedAt(pixels, 2.5), isFalse);
  });

  // Whether the last of two frames looked the sun's shadow up per pixel.
  Future<bool> drawsMask() async {
    await draw();
    await draw();
    return scene.renderStats.latest!.views.any(
      (view) => view.passes.any((pass) => pass.name == 'SunShadowMaskPass'),
    );
  }

  // The largest difference of a channel between two pictures, and the share of
  // pixels that differ by more than [most].
  (int, double) difference(Uint8List a, Uint8List b, int most) {
    var largest = 0, over = 0;
    for (var i = 0; i < a.length; i += 4) {
      final d = (a[i] - b[i]).abs();
      if (d > largest) largest = d;
      if (d > most) over++;
    }
    return (largest, over / (a.length ~/ 4));
  }

  for (final (name, occlusion) in [
    ('no occlusion', (Scene scene) {}),
    (
      'occlusion at half size',
      (Scene scene) => scene.ambientOcclusion
        ..enabled = true
        ..halfResolution = true,
    ),
    (
      'bent normals',
      (Scene scene) => scene.ambientOcclusion
        ..enabled = true
        ..method = AmbientOcclusionMethod.groundTruth
        ..bentNormals = true
        ..halfResolution = true,
    ),
    (
      'contact shadows',
      (Scene scene) => scene.directionalLight!.contactShadows = true,
    ),
  ]) {
    test('one lookup per pixel draws what the materials do, $name', () async {
      // Reflections have the prepass write normals. With multisampling each
      // material looks the shadow up.
      scene
        ..antiAliasingMode = AntiAliasingMode.none
        ..screenSpaceReflections.enabled = true;
      occlusion(scene);
      // Glass is not in the prepass, and looks its own shadow up.
      scene.add(
        Node(
          mesh: Mesh(
            CuboidGeometry(vm.Vector3(1.5, 0.02, 1.5)),
            PhysicallyBasedMaterial()
              ..metallicFactor = 0
              ..alphaMode = AlphaMode.blend
              ..baseColorFactor = vm.Vector4(1, 0.4, 0.4, 0.5),
          ),
          localTransform: vm.Matrix4.translationValues(0.8, 0.5, 0.6),
        ),
      );
      final settings = scene.virtualShadowMap!..sunPerPixel = false;
      await drawUntil((_) => fine().isNotEmpty);
      await drawUntil((pixels) => isShadowedAt(pixels, 1));
      for (var i = 0; i < 8; i++) {
        await draw();
      }
      final inMaterials = await drawUntil(isWhole);
      settings.sunPerPixel = true;
      expect(await drawsMask(), isTrue);
      final perPixel = await drawUntil(isWhole);
      expect(isShadowedAt(perPixel, 1), isTrue);
      final (largest, share) = difference(inMaterials, perPixel, 6);
      expect(share, lessThan(0.01), reason: 'largest difference $largest');
    });
  }

  test('the lookup per pixel needs normals in the prepass', () async {
    scene.antiAliasingMode = AntiAliasingMode.none;
    expect(await drawsMask(), isFalse);
    scene.screenSpaceReflections.enabled = true;
    expect(await drawsMask(), isTrue);
    scene.antiAliasingMode = AntiAliasingMode.msaa;
    expect(await drawsMask(), isFalse);
    scene.antiAliasingMode = AntiAliasingMode.none;
    scene.virtualShadowMap!.sunPerPixel = false;
    expect(await drawsMask(), isFalse);
  });

  test('draws only the pages under a caster that moves', () async {
    await drawUntil(
      (pixels) =>
          isShadowedAt(pixels, 1) &&
          fine().isNotEmpty &&
          pages().slots.values.every((slot) => slot.isDrawn && !slot.isStale),
    );
    // One more round, for the last requests on their way.
    for (var i = 0; i < 10; i++) {
      await draw();
    }
    final cache = pages();
    final before = cache.slots.length;
    cache.invalidate(
      vm.Aabb3.minMax(vm.Vector3(-1.5, 1.9, -0.5), vm.Vector3(-0.5, 2.1, 0.5)),
    );
    final stale = cache.slots.values.where((slot) => slot.isStale).length;
    expect(stale, greaterThan(0));
    expect(stale, lessThan(before));

    box.localTransform = vm.Matrix4.translationValues(-2.5, 2, 0);
    final moved = await drawUntil((pixels) => isShadowedAt(pixels, -0.5));
    expect(isShadowedAt(moved, 1), isFalse);
  });

  test('keeps the still casters under a moving one', () async {
    final statistics = scene.virtualShadowMap!.statistics;
    await drawUntil((pixels) => isShadowedAt(pixels, 1) && fine().isNotEmpty);
    var staticCached = 0;
    for (var i = 0; i < 40; i++) {
      box.localTransform = vm.Matrix4.translationValues(-1, 2, 0.02 * (i % 2));
      await draw();
      staticCached += statistics.staticCachedPages;
    }
    expect(statistics.dynamicCasters, 1);
    expect(staticCached, greaterThan(0));
    final pixels = await drawUntil((pixels) => isShadowedAt(pixels, 1));
    expect(isShadowedAt(pixels, 2.5), isFalse);
  });

  test(
    'traces contact-hardening shadows, or a hard one without rays',
    () async {
      sun
        ..shadowFilter = DirectionalShadowFilter.pcss
        ..angularRadius = 0.05
        ..shadowSoftness = 0.3;
      await drawUntil(
        (pixels) => isShadowedAt(pixels, 1) && !isShadowedAt(pixels, 2.5),
      );
      scene.virtualShadowMap!.rayCount = 0;
      await drawUntil(
        (pixels) => isShadowedAt(pixels, 1) && !isShadowedAt(pixels, 2.5),
      );
    },
  );

  test('every debug view draws, right of the split only', () async {
    final lit = await drawUntil(
      (pixels) =>
          isWhole(pixels) && isShadowedAt(pixels, 1) && fine().isNotEmpty,
    );
    final map = scene.virtualShadowMap!..debugSplit = 0.5;
    for (final view in VirtualShadowDebugView.values.skip(1)) {
      map.debugView = view;
      final pixels = await drawUntil(
        (pixels) => isWhole(pixels) && !listEquals(pixels, lit),
      );
      for (var y = 0; y < _size; y += 9) {
        final left = (y * _size + 10) * 4;
        expect(
          pixels.sublist(left, left + 4),
          lit.sublist(left, left + 4),
          reason: '$view',
        );
      }
    }
    map
      ..debugView = VirtualShadowDebugView.shadowMask
      ..debugSplit = null;
    final mask = await drawUntil((pixels) => brightness(pixels, 2.5, 0) > 250);
    expect(brightness(mask, 1, 0), lessThan(5));
  });

  // Straight above the ground, and the box between.
  void lightFromAbove(Component light) {
    scene.directionalLight = null;
    box.localTransform = vm.Matrix4.translationValues(1, 1, 0);
    scene.add(
      Node(localTransform: vm.Matrix4.translationValues(0, 5, 0))
        ..addComponent(light),
    );
  }

  Iterable<VirtualShadowSlot> fineLocal() => pages().slots.values.where(
    (slot) => slot.page.map > 0 && slot.page.level < 7 && slot.isDrawn,
  );

  // The box is one unit out and up, under a light five units up, so its shadow
  // ends a little farther out than itself.
  Future<void> expectLocalShadow() async {
    await drawUntil(
      (pixels) =>
          fineLocal().isNotEmpty &&
          brightness(pixels, 1.75, 0) < brightness(pixels, -1.75, 0) - 20,
    );
    expect(pages().slots.keys.every((page) => page.map > 0), isTrue);
  }

  test('a spot light has pages of its own', () async {
    final spot = SpotLightComponent(
      SpotLight(
        intensity: 60,
        direction: vm.Vector3(0, -1, 0),
        castsShadow: true,
        outerConeAngle: 0.7,
      ),
    );
    lightFromAbove(spot);
    await expectLocalShadow();
    final lit = await draw();
    scene.virtualShadowMap!.debugLight = spot;
    for (final view in VirtualShadowDebugView.values.skip(1)) {
      scene.virtualShadowMap!.debugView = view;
      await drawUntil((pixels) => !listEquals(pixels, lit));
    }
    scene.virtualShadowMap!.debugView = VirtualShadowDebugView.shadowMask;
    await drawUntil(
      (pixels) =>
          brightness(pixels, 1.75, 0) < 60 &&
          brightness(pixels, -1.75, 0) > 250,
    );
    scene.virtualShadowMap!.debugView = VirtualShadowDebugView.none;
    // It turns with the light, and goes with it.
    spot.node.localTransform = vm.Matrix4.translationValues(2, 5, 0);
    await drawUntil(
      (pixels) => brightness(pixels, 0.35, 0) < brightness(pixels, 2.5, 0) - 20,
    );
    spot.light.castsShadow = false;
    scene.directionalLight = sun;
    await drawUntil((_) => pages().slots.keys.every((page) => page.map == 0));
  });

  test('a point light has pages for the faces of a cube', () async {
    lightFromAbove(
      PointLightComponent(PointLight(intensity: 60, castsShadow: true)),
    );
    await expectLocalShadow();
    final maps = {for (final page in pages().slots.keys) page.map};
    expect(maps.length, 6);
  });

  test('a light too faint to see has no shadow', () async {
    lightFromAbove(
      PointLightComponent(PointLight(intensity: 60, castsShadow: true)),
    );
    await expectLocalShadow();
    final shadowed = await draw();
    // The light is 5 above the ground, so about 2.4 arrives.
    scene.virtualShadowMap!.faintestLight = 0.5;
    expect(
      brightness(await draw(), 1.75, 0),
      closeTo(brightness(shadowed, 1.75, 0), 3),
    );
    scene.virtualShadowMap!.faintestLight = 100;
    await drawUntil(
      (pixels) =>
          brightness(pixels, 1.75, 0) > brightness(shadowed, 1.75, 0) + 20,
    );
  });

  test('summed lights look like the lights one by one', () async {
    lightFromAbove(
      PointLightComponent(PointLight(intensity: 60, castsShadow: true)),
    );
    scene
      ..antiAliasingMode = AntiAliasingMode.none
      ..screenSpaceReflections.enabled = true
      ..add(
        Node(localTransform: vm.Matrix4.translationValues(-3, 4, 2))
          ..addComponent(
            SpotLightComponent(
              SpotLight(
                intensity: 40,
                direction: vm.Vector3(0.5, -1, -0.3),
                castsShadow: true,
              ),
            ),
          ),
      )
      ..add(
        Node(localTransform: vm.Matrix4.translationValues(3, 3, -2))
          ..addComponent(PointLightComponent(PointLight(intensity: 15))),
      );
    await expectLocalShadow();
    for (var i = 0; i < 8; i++) {
      await draw();
    }
    final oneByOne = await drawUntil(isWhole);
    scene.combinesLights = true;
    for (var i = 0; i < 4; i++) {
      await draw();
    }
    final summed = await drawUntil(isWhole);
    expect(listEquals(oneByOne, summed), isFalse);
    final (largest, share) = difference(oneByOne, summed, 8);
    expect(share, lessThan(0.03), reason: 'largest difference $largest');
  });

  test('the sun and a spot light share the pool', () async {
    scene.add(
      Node(localTransform: vm.Matrix4.translationValues(0, 6, 0))..addComponent(
        SpotLightComponent(
          SpotLight(
            intensity: 5,
            direction: vm.Vector3(0, -1, 0),
            castsShadow: true,
          ),
        ),
      ),
    );
    await drawUntil(
      (pixels) =>
          fine().isNotEmpty &&
          fineLocal().isNotEmpty &&
          isShadowedAt(pixels, 1),
    );
  });

  test('a rect area light casts with the edge its size gives', () async {
    final panel = RectAreaLightComponent(
      RectAreaLight(intensity: 20, castsShadow: true),
    );
    scene.directionalLight = null;
    box.localTransform = vm.Matrix4.translationValues(1, 1, 0);
    scene.add(
      Node(
        localTransform: vm.Matrix4.translationValues(0, 5, 0)
          ..rotateX(-1.5707963),
      )..addComponent(panel),
    );
    int lost(Uint8List pixels, double x) =>
        brightness(pixels, -x, 0) - brightness(pixels, x, 0);
    await drawUntil(
      (pixels) => fineLocal().isNotEmpty && lost(pixels, 1.75) > 15,
    );
    // Past where a point light's shadow ends, a wide panel still loses some.
    Future<int> outside() async {
      var sum = 0;
      for (var i = 0; i < 20; i++) {
        final pixels = await draw();
        for (final x in [1.95, 2.0, 2.05]) {
          sum += lost(pixels, x);
        }
      }
      return sum;
    }

    panel.light
      ..width = 0.05
      ..height = 0.05
      ..intensity = 8000;
    final narrow = await outside();
    panel.light
      ..width = 3
      ..height = 3
      ..intensity = 20 / 9;
    expect(await outside(), greaterThan(narrow + 60));
  });

  test('more lights cast than have tiles', () async {
    scene.directionalLight = null;
    for (var i = 0; i < 20; i++) {
      scene.add(
        Node(
          localTransform: vm.Matrix4.translationValues(i * 0.4 - 4, 4, 0),
        )..addComponent(
          i.isEven
              ? SpotLightComponent(
                  SpotLight(direction: vm.Vector3(0, -1, 0), castsShadow: true),
                )
              : PointLightComponent(PointLight(castsShadow: true)),
        ),
      );
    }
    scene.virtualShadowMap = VirtualShadowMap(
      texelSize: 0.01,
      maxSpotShadows: 64,
      maxPointShadows: 24,
      detailedSpotShadows: 64,
      detailedPointShadows: 24,
    );
    await drawUntil(
      (_) =>
          {
            for (final slot in fineLocal())
              if (slot.page.map <= 64)
                slot.page.map
              else
                64 + (slot.page.map - 65) ~/ 6,
          }.length ==
          20,
    );
  });

  for (final usesCompute in [true, false]) {
    test('lights past the detailed ones have small maps, '
        '${usesCompute ? 'with' : 'without'} compute', () async {
      virtualShadowComputeEnabled = usesCompute;
      addTearDown(() => virtualShadowComputeEnabled = true);
      lightFromAbove(
        SpotLightComponent(
          SpotLight(
            direction: vm.Vector3(0, -1, 0),
            intensity: 60,
            outerConeAngle: 0.7,
            castsShadow: true,
          ),
        ),
      );
      for (var i = 0; i < 3; i++) {
        scene.add(
          Node(localTransform: vm.Matrix4.translationValues(-3, 3.0 + i, -3))
            ..addComponent(
              PointLightComponent(
                PointLight(castsShadow: true, intensity: 0.01, range: 8),
              ),
            ),
        );
      }
      scene.virtualShadowMap = VirtualShadowMap(
        texelSize: 0.01,
        detailedSpotShadows: 0,
        detailedPointShadows: 1,
        lodBias: -2,
      );
      // A new scene's first frames are not lit yet.
      for (var i = 0; i < 3; i++) {
        await draw();
      }
      final pixels = await drawUntil((_) {
        final slots = pages().slots.values.where((slot) => slot.isDrawn);
        bool hasFine(int map) =>
            slots.any((slot) => slot.page.map == map && slot.page.level == 4);
        return hasFine(kVirtualShadowFirstSmallMap) &&
            {
                  for (final slot in slots)
                    if (slot.page.map > kVirtualShadowFirstSmallMap)
                      (slot.page.map - kVirtualShadowFirstSmallMap - 16) ~/ 6,
                }.length ==
                2;
      });
      // The shadow of the box, where the box does not hide it.
      expect(
        brightness(pixels, 1.75, 0),
        lessThan(brightness(pixels, -1.75, 0) - 30),
      );
    }, skip: usesCompute && !gpu.supportsCompute ? 'needs compute' : null);
  }

  for (final usesCompute in [true, false]) {
    test('every directional light casts, '
        '${usesCompute ? 'with' : 'without'} compute', () async {
      virtualShadowComputeEnabled = usesCompute;
      addTearDown(() => virtualShadowComputeEnabled = true);
      vm.Matrix4 facing(vm.Vector3 direction) => vm.Matrix4.compose(
        vm.Vector3.zero(),
        vm.Quaternion.fromTwoVectors(
          vm.Vector3(0, 0, -1),
          direction.normalized(),
        ),
        vm.Vector3.all(1),
      );
      final others = [
        for (final direction in [vm.Vector3(0, -1, -1), vm.Vector3(-1, -1, 0)])
          Node(localTransform: facing(direction))..addComponent(
            DirectionalLightComponent(
              DirectionalLight(
                castsShadow: true,
                intensity: 0.7,
                shadowMaxDistance: 30,
                angularRadius: 0.02,
              ),
            ),
          ),
      ];
      DirectionalLightComponent lightOf(Node node) =>
          node.getComponent<DirectionalLightComponent>()!;
      sun.intensity = 1;
      others.forEach(scene.add);
      final map = scene.virtualShadowMap!..maxDirectionalShadows = 3;
      // The box is over (-1, 0), and its shadows lie two units from there.
      bool isDark(Uint8List pixels, double x, double z) =>
          brightness(pixels, x, z) < brightness(pixels, 3, 3) - 15;
      bool hasFine(int index) => pages().slots.values.any(
        (slot) => slot.page.map == index && slot.page.level < 2 && slot.isDrawn,
      );
      await drawUntil(
        (pixels) =>
            isDark(pixels, 1, 0) &&
            isDark(pixels, -1, -2) &&
            isDark(pixels, -3, 0) &&
            !isDark(pixels, -1, 2) &&
            hasFine(kVirtualShadowFirstSunMap) &&
            hasFine(kVirtualShadowFirstSunMap + 1),
      );
      map
        ..debugView = VirtualShadowDebugView.shadowMask
        ..debugLight = lightOf(others.first);
      await drawUntil(
        (pixels) =>
            brightness(pixels, -1, -2) < 60 && brightness(pixels, 1, 0) > 250,
      );
      map
        ..debugView = VirtualShadowDebugView.none
        ..debugLight = null;
      // Without the primary one the rest go on, and one that turns takes its
      // shadow with it.
      sun.castsShadow = false;
      others.first.localTransform = facing(vm.Vector3(0, -1, 1));
      await drawUntil(
        (pixels) =>
            !isDark(pixels, 1, 0) &&
            !isDark(pixels, -1, -2) &&
            isDark(pixels, -1, 2) &&
            isDark(pixels, -3, 0),
      );
      lightOf(others.last).light.castsShadow = false;
      await drawUntil(
        (pixels) => !isDark(pixels, -3, 0) && isDark(pixels, -1, 2),
      );
      expect(pages().sunMaps.length, 1);
    }, skip: usesCompute && !gpu.supportsCompute ? 'needs compute' : null);
  }

  test('god rays read the pages', () async {
    await drawUntil((pixels) => isShadowedAt(pixels, 1) && fine().isNotEmpty);
    final clear = await draw();
    scene.godRays
      ..enabled = true
      ..intensity = 4
      ..density = 1;
    await drawUntil(
      (pixels) => brightness(pixels, 1, 0) > brightness(clear, 1, 0),
    );
    expect(pages().slots, isNotEmpty);
  });

  test('a node that never invalidates keeps its shadow in place', () async {
    box.shadowInvalidation = ShadowInvalidation.never;
    await drawUntil((pixels) => isShadowedAt(pixels, 1) && fine().isNotEmpty);
    for (var i = 0; i < 8; i++) {
      await draw();
    }
    box.localTransform = vm.Matrix4.translationValues(-2.5, 2, 0);
    for (var i = 0; i < 8; i++) {
      await draw();
    }
    expect(isShadowedAt(await draw(), 1), isTrue);
    box.shadowInvalidation = ShadowInvalidation.auto;
    await drawUntil(
      (pixels) => isShadowedAt(pixels, -0.5) && !isShadowedAt(pixels, 1),
    );
  });

  test('a caster beside the render items draws into the pages', () async {
    final caster = _CountingCaster();
    scene.renderScene.virtualShadowPageCasters.add(caster);
    await drawUntil((_) => caster.drawn > 0);
    expect(caster.prepared, greaterThan(0));
  });

  for (final usesCompute in [true, false]) {
    test(
      'finds the pages ${usesCompute ? 'with' : 'without'} compute',
      () async {
        virtualShadowComputeEnabled = usesCompute;
        addTearDown(() => virtualShadowComputeEnabled = true);
        for (final x in [-3.0, 3.0]) {
          scene.add(
            Node(
              localTransform: vm.Matrix4.translationValues(x, 5, 0),
            )..addComponent(
              PointLightComponent(PointLight(intensity: 5, castsShadow: true)),
            ),
          );
        }
        await drawUntil(
          (pixels) =>
              isShadowedAt(pixels, 1) &&
              fine().isNotEmpty &&
              // The faces that look down, of both lights.
              {
                    for (final slot in fineLocal()) (slot.page.map - 17) ~/ 6,
                  }.length ==
                  2 &&
              (!usesCompute || scene.debugVirtualShadowUsesCompute),
        );
        expect(scene.debugVirtualShadowUsesCompute, usesCompute);
      },
      skip: usesCompute && !gpu.supportsCompute ? 'needs compute' : null,
    );
  }

  for (final usesCompute in [true, false]) {
    test(
      'glass asks for pages ${usesCompute ? 'with' : 'without'} compute',
      () async {
        virtualShadowComputeEnabled = usesCompute;
        addTearDown(() => virtualShadowComputeEnabled = true);
        scene.virtualShadowMap!
          ..predictsPages = false
          ..lodBias = -4;
        // Nothing opaque is left around the box.
        ground.visible = false;
        final glass = Node(
          mesh: Mesh(
            CuboidGeometry(vm.Vector3(8, 0.1, 8)),
            PhysicallyBasedMaterial()
              ..alphaMode = AlphaMode.blend
              ..baseColorFactor = vm.Vector4(1, 1, 1, 0.5),
          ),
        );
        bool hasFinestAt(vm.Vector3 world) {
          final cache = pages();
          final at = cache.clipmap.worldToLight.transformed3(world);
          return cache.slots[cache.clipmap.pageAt(0, at.x, at.y)]?.isDrawn ??
              false;
        }

        final beside = vm.Vector3(2, 0.05, 2.5);
        for (var i = 0; i < 30; i++) {
          await draw();
        }
        expect(hasFinestAt(beside), isFalse);
        scene.add(glass);
        await drawUntil((_) => hasFinestAt(beside));
      },
      skip: usesCompute && !gpu.supportsCompute ? 'needs compute' : null,
    );
  }

  test('pages drawn together match those drawn alone', () async {
    addTearDown(() => virtualShadowGroupingEnabled = true);
    final map = scene.virtualShadowMap!..lodBias = -3;
    scene.add(
      Node(
        mesh: Mesh(SphereGeometry(radius: 0.8), PhysicallyBasedMaterial()),
        localTransform: vm.Matrix4.translationValues(-2, 1.5, 2),
      ),
    );
    Future<Uint8List> redrawn() async {
      pages().invalidate(null);
      for (var i = 0; i < 12; i++) {
        await draw();
      }
      return drawUntil(isWhole);
    }

    await drawUntil((pixels) => isShadowedAt(pixels, 1) && fine().length > 12);
    var grouped = 0;
    pages().invalidate(null);
    for (var i = 0; i < 12; i++) {
      await draw();
      grouped += map.statistics.groupedPages;
    }
    expect(grouped, greaterThan(0));
    final together = await redrawn();
    virtualShadowGroupingEnabled = false;
    final alone = await redrawn();
    expect(map.statistics.groupedPages, 0);
    expect(together, alone);
  });

  test('a caster takes the level of detail its shadow needs', () async {
    // The coarse level is only the left half, so its shadow gives it away.
    final coarse = MeshGeometry.fromArrays(
      positions: Float32List.fromList([
        -1, 0, -0.5, -1, 0, 0.5, 0, 0, 0.5, //
        -1, 0, -0.5, 0, 0, 0.5, 0, 0, -0.5, //
      ]),
      indices: [0, 1, 2, 3, 4, 5],
    );
    final material = PhysicallyBasedMaterial()..doubleSided = true;
    box.mesh = null;
    box.addComponent(
      LodComponent([
        LodLevel(
          geometry: CuboidGeometry(vm.Vector3(2, 0.2, 1)),
          material: material,
          screenSize: 0.9,
        ),
        LodLevel(geometry: coarse, material: material, screenSize: 0),
      ]),
    );
    final map = scene.virtualShadowMap!;
    await drawUntil(
      (pixels) => isShadowedAt(pixels, 0.6) && !isShadowedAt(pixels, 1.6),
    );
    map.casterLodBias = double.negativeInfinity;
    pages().invalidate(null);
    await drawUntil((pixels) => isShadowedAt(pixels, 1.6));
  });

  test('each screen view keeps its own pages', () async {
    Future<void> drawViews(int count) async {
      for (var i = 0; i < 6; i++) {
        final recorder = ui.PictureRecorder();
        scene.renderViews(
          [for (var view = 0; view < count; view++) RenderView(camera: camera)],
          ui.Canvas(recorder),
          region: ui.Rect.fromLTWH(0, 0, _size * 1.0, _size * 1.0),
        );
        recorder.endRecording().dispose();
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
    }

    await drawViews(2);
    expect(scene.debugVirtualShadowViews, 2);
    for (var i = 0; i < 30 && scene.debugVirtualShadowViews > 1; i++) {
      await drawViews(1);
    }
    expect(scene.debugVirtualShadowViews, 1);
  });

  test('the eyes of a stereo pair share their pages', () async {
    ExternalRenderTarget eye() => ExternalRenderTarget.texture(
      gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        _size,
        _size,
        format: gpu.PixelFormat.r8g8b8a8UNormInt,
      ),
    );
    final targets = [eye(), eye()];
    final clock = Stopwatch()..start();
    while (scene.debugVirtualShadowGroupPages?.slots.values.any(
          (slot) => slot.page.level < 2 && slot.isDrawn,
        ) !=
        true) {
      scene.renderViewsToTargets([
        RenderViewGroup([
          for (final (i, target) in targets.indexed)
            RenderView(
              camera: PerspectiveCamera(
                position: vm.Vector3(0.06 * i, 10, 0),
                target: vm.Vector3(0.06 * i, 0, 0),
                up: vm.Vector3(0, 0, 1),
              ),
              externalTarget: target,
            ),
        ]),
      ]);
      await Future<void>.delayed(const Duration(milliseconds: 5));
      expect(clock.elapsed, lessThan(const Duration(seconds: 25)));
    }
    expect(scene.debugVirtualShadowViews, 1);
  });

  test('a render texture keeps pages of its own while it is drawn', () async {
    final view = RenderView(
      camera: camera,
      target: RenderTexture(width: 64, height: 64),
    );
    scene.views.add(view);
    await drawUntil((_) => scene.debugVirtualShadowViews == 2);
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
    scene.views.remove(view);
    await drawUntil((_) => scene.debugVirtualShadowViews == 1);
  });

  test('an environment capture draws every page it needs at once', () async {
    await draw();
    scene.captureEnvironment(position: vm.Vector3(0, 1, 0), faceResolution: 32);
    final cache = scene.debugVirtualShadowCapturePages!;
    final last = cache.clipmap.levelCount - 1;
    expect(cache.slots.values.every((slot) => slot.isDrawn), isTrue);
    expect(cache.slots.keys.any((page) => page.level < last), isTrue);
    await drawUntil((_) => scene.debugVirtualShadowCapturePages == null);
  });

  test('a custom pass that reads the shadow map gets cascades', () async {
    final pass = _ShadowReader();
    scene.addRenderPass(pass);
    await drawUntil(
      (pixels) =>
          pass.shadowMap != null &&
          pages().slots.isNotEmpty &&
          fine().isNotEmpty,
    );
    expect(pass.shadowMap, isNot(same(pass.materialShadowMap)));
    expect(pass.cascadeCount, greaterThan(0));
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
  });

  test('an on-demand light keeps its shadow until it is told to', () async {
    sun.shadowRefreshMode = ShadowRefreshMode.onDemand;
    await drawUntil((pixels) => isShadowedAt(pixels, 1) && fine().isNotEmpty);
    // Until no page is on its way any more.
    for (var i = 0; i < 20; i++) {
      await draw();
    }
    box.localTransform = vm.Matrix4.translationValues(-2.5, 2, 0);
    for (var i = 0; i < 8; i++) {
      await draw();
    }
    expect(isShadowedAt(await draw(), 1), isTrue);
    sun.invalidateShadow();
    await drawUntil(
      (pixels) => isShadowedAt(pixels, -0.5) && !isShadowedAt(pixels, 1),
    );
  });

  test('a first frame has more than the coarsest pages', () async {
    bool hasFiner() {
      final last = pages().clipmap.levelCount - 1;
      return pages().slots.values.any(
        (slot) => slot.isDrawn && slot.page.level < last,
      );
    }

    // The first time around the shaders may still be on their way.
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
    Future<Uint8List> firstFrame({required bool predictsPages}) async {
      scene.virtualShadowMap = null;
      await drawUntil((_) => scene.debugVirtualShadowPages == null);
      scene.virtualShadowMap = VirtualShadowMap(
        texelSize: 0.01,
        maxPages: 256,
        predictsPages: predictsPages,
      );
      return drawUntil((_) => scene.debugVirtualShadowPages != null);
    }

    final pixels = await firstFrame(predictsPages: true);
    expect(hasFiner(), isTrue);
    expect(isShadowedAt(pixels, 1), isTrue);
    await firstFrame(predictsPages: false);
    expect(hasFiner(), isFalse);
  });

  test('shadows end at their distance', () async {
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
    // The ground is 10 from the eye. Pages drawn before are still there.
    sun.shadowMaxDistance = 9.5;
    await drawUntil((pixels) => isWhole(pixels) && !isShadowedAt(pixels, 1));
    for (var i = 0; i < 20; i++) {
      final pixels = await draw();
      if (isWhole(pixels)) expect(isShadowedAt(pixels, 1), isFalse);
    }
    sun.shadowMaxDistance = 30;
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
  });

  test('what lies past the end of the shadows asks for no pages', () async {
    // The shaders may still be on their way.
    await drawUntil((_) => fine().isNotEmpty);
    scene.virtualShadowMap = null;
    await drawUntil((_) => scene.debugVirtualShadowPages == null);
    // Predicted pages end there by themselves.
    scene.virtualShadowMap = VirtualShadowMap(
      texelSize: 0.01,
      maxPages: 256,
      predictsPages: false,
    );
    scene.remove(box);
    final view = PerspectiveCamera(
      position: vm.Vector3(0, 3, 0),
      target: vm.Vector3(0, 0, 60),
    );
    // The levels of the pages, once the ground starts [from] away.
    Future<Set<int>> levelsFor(double from) async {
      ground.localTransform = vm.Matrix4.translationValues(0, 0, from + 20);
      for (var i = 0; i < 40; i++) {
        final recorder = ui.PictureRecorder();
        scene.render(
          view,
          ui.Canvas(recorder),
          viewport: ui.Rect.fromLTWH(0, 0, _size * 1.0, _size * 1.0),
        );
        final picture = recorder.endRecording();
        (await picture.toImage(_size, _size)).dispose();
        picture.dispose();
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      return {for (final page in pages().slots.keys) page.level};
    }

    // They end at 30. The coarsest pages are always there.
    expect(await levelsFor(45), hasLength(1));
    expect((await levelsFor(5)).length, greaterThan(1));
  });

  test('blur under the depth of field asks for coarser pages', () async {
    int finest() => pages().slots.values
        .where((slot) => slot.isDrawn)
        .fold(
          99,
          (level, slot) => slot.page.level < level ? slot.page.level : level,
        );
    // Predicted pages do not know of the blur.
    scene.virtualShadowMap!.predictsPages = false;
    scene.depthOfField
      ..enabled = true
      ..focusDistance = 1
      ..fStop = 0.5;
    for (var i = 0; i < 30; i++) {
      await draw();
    }
    final blurred = finest();
    scene.depthOfField.enabled = false;
    await drawUntil((_) => finest() < blurred);
  });

  test('a vertex stage draws a shadow again only near the eye', () async {
    // The scene's own pages are not needed, so this counts what is dynamic.
    final item = RenderItem(
      geometry: box.mesh!.primitives.first.geometry,
      material: _MovingSurface(),
    );
    item
      ..visible = true
      ..worldBounds = vm.Aabb3.minMax(vm.Vector3.zero(), vm.Vector3.all(1));
    await draw();
    int dynamicAfter(ShadowInvalidation behavior, double distance) {
      item.shadowInvalidation = behavior;
      final casters = VirtualShadowCasters();
      for (var i = 0; i < 3; i++) {
        casters.update(
          [item],
          0xFF,
          pages(),
          eye: vm.Vector3(0, 0, 20),
          vertexAnimationDistance: distance,
        );
      }
      return casters.dynamicCount;
    }

    expect(dynamicAfter(ShadowInvalidation.auto, double.infinity), 1);
    expect(dynamicAfter(ShadowInvalidation.auto, 30), 1);
    expect(dynamicAfter(ShadowInvalidation.auto, 10), 0);
    expect(dynamicAfter(ShadowInvalidation.rigid, double.infinity), 0);
    expect(dynamicAfter(ShadowInvalidation.always, 10), 1);

    // The surface is 19 units from the eye.
    int redrawsWith(double falloff) {
      item.shadowInvalidation = ShadowInvalidation.auto;
      final casters = VirtualShadowCasters();
      var redraws = 0;
      for (var i = 0; i < 13; i++) {
        for (final slot in pages().slots.values) {
          slot.isStale = false;
        }
        casters.update(
          [item],
          0xFF,
          pages(),
          eye: vm.Vector3(0, 0, 20),
          vertexAnimationFalloff: falloff,
        );
        if (i > 0 && pages().slots.values.any((slot) => slot.isStale)) {
          redraws++;
        }
      }
      return redraws;
    }

    expect(redrawsWith(double.infinity), 12);
    expect(redrawsWith(10), 6);
    expect(redrawsWith(1), 3);
  });

  test('a pose draws a shadow again only when it changes', () async {
    // The scene's own pages are not needed, so this counts what is redrawn.
    final item = RenderItem(
      geometry: box.mesh!.primitives.first.geometry,
      material: box.mesh!.primitives.first.material,
    );
    item
      ..visible = true
      ..worldBounds = vm.Aabb3.minMax(vm.Vector3.zero(), vm.Vector3.all(1));
    await draw();
    // The surface is 19 units from the eye.
    int redrawsWith(double falloff, {required bool isMoving}) {
      final casters = VirtualShadowCasters();
      var redraws = 0;
      for (var i = 0; i < 13; i++) {
        for (final slot in pages().slots.values) {
          slot.isStale = false;
        }
        item.morphWeights = Float32List.fromList([isMoving ? i / 13 : 0]);
        casters.update(
          [item],
          0xFF,
          pages(),
          eye: vm.Vector3(0, 0, 20),
          vertexAnimationDistance: 10,
          vertexAnimationFalloff: falloff,
        );
        if (i > 0 && pages().slots.values.any((slot) => slot.isStale)) {
          redraws++;
        }
      }
      return redraws;
    }

    expect(redrawsWith(double.infinity, isMoving: false), 0);
    // However far, unlike what a vertex stage moves.
    expect(redrawsWith(double.infinity, isMoving: true), 12);
    expect(redrawsWith(10, isMoving: true), 6);
    expect(redrawsWith(1, isMoving: true), 3);

    // A move that falls between two draws is not lost.
    final casters = VirtualShadowCasters();
    void update() => casters.update(
      [item],
      0xFF,
      pages(),
      eye: vm.Vector3(0, 0, 20),
      vertexAnimationFalloff: 1,
    );
    item.morphWeights = Float32List(1);
    update();
    item.worldTransform.setTranslationRaw(1, 0, 0);
    for (var i = 0; i < 4; i++) {
      update();
    }
    expect(casters.dynamicCount, 1);
  });

  test('a scene without one goes back to cascades', () async {
    await drawUntil((pixels) => isShadowedAt(pixels, 1));
    scene.virtualShadowMap = null;
    await drawUntil(
      (pixels) =>
          scene.debugVirtualShadowPages == null && isShadowedAt(pixels, 1),
    );
  });
}

class _CountingCaster extends VirtualShadowPageCaster {
  int prepared = 0;
  int drawn = 0;

  @override
  void invalidate(VirtualShadowPageCache cache) {}

  @override
  bool hasMovingIn(VirtualShadowPage page, VirtualShadowSpace space) => false;

  @override
  void prepare(
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
    bool Function(RenderItem) isMoving,
  ) => prepared += pages.length;

  @override
  void draw(
    gpu.RenderPass pass,
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
  ) => drawn += pages.length;
}

// A material whose vertex stage may move the surface.
class _MovingSurface extends PhysicallyBasedMaterial {
  @override
  gpu.Shader? vertexShaderForGeometry(
    Geometry geometry, {
    bool depth = false,
  }) => geometry.vertexShader;
}

class _ShadowReader extends CustomRenderPass {
  gpu.Texture? shadowMap;
  gpu.Texture? materialShadowMap;
  double cascadeCount = 0;

  @override
  String get name => 'shadow_reader';

  @override
  RenderStage get stage => RenderStage.afterScene;

  @override
  Set<RenderInput> get inputs => const {RenderInput.shadowMap};

  @override
  void execute(RenderPassContext context) {
    shadowMap = context.shadowMap;
    materialShadowMap = context.materialShadowMap;
    // After four matrices, the splits, and the direction's x, y, and z.
    cascadeCount = context.shadowInfo!.getFloat32(71 * 4, Endian.host);
  }
}
