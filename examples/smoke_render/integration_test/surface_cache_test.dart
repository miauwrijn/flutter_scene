// Renders a two-room house without global illumination, with the traced
// irradiance field, and with the surface cache, and measures the cache: the
// GPU cost of each kernel, how fast a room entered for the first time lights
// up, and how much a still image changes. Saves the frames and
// surface_cache.json to build/smoke/.
//
// A kernel's cost comes from dispatching it several times in one command
// buffer and comparing completion times against a single dispatch, which
// cancels queueing and the frame's other work.
//
// Not part of the smoke matrix. Needs compute (Flutter 3.53 or newer on Metal
// or Vulkan, or WebGPU). Run on macOS:
//
//   flutter drive --driver=test_driver/integration_test.dart \
//     --target=integration_test/surface_cache_test.dart \
//     -d macos --enable-impeller --enable-flutter-gpu --profile

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/widgets.dart';
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
// ignore: implementation_imports
import 'package:scene3d/src/render/frame_transients.dart'
    show rendererSubmissions;
// ignore: implementation_imports
import 'package:scene3d/src/render/surface_cache.dart';
import 'package:vector_math/vector_math.dart' as vm;

const _width = 1920;
const _height = 1080;

const _kernels = [
  'SurfaceCacheEvict',
  'SurfaceCacheDefrag',
  'SurfaceCacheAllocate',
  'SurfaceCacheLights',
  'SurfaceCacheSelect',
  'SurfaceCacheTrace',
  'SurfaceCacheTraceCube',
  'SurfaceCacheEstimate',
  'SurfaceCacheFilter',
  'SurfaceCacheLookup',
  'SurfaceCacheDenoise',
  'SurfaceCacheResolve',
];

final Camera _livingRoom = PerspectiveCamera(
  position: vm.Vector3(-1, 1.7, 3.2),
  target: vm.Vector3(-4.5, 1.2, -4),
);
final Camera _bedroom = PerspectiveCamera(
  position: vm.Vector3(1, 1.7, 3.2),
  target: vm.Vector3(5, 1.2, -4),
);

void main() {
  final binding = IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('the surface cache lights a house', (tester) async {
    await tester.pumpWidget(const SizedBox.expand());
    await tester.pump();
    await tester.runAsync(() => Scene.preload(compute: true));
    final report = <String, Object?>{};
    final captures = <String, String>{};
    if (!GlobalIlluminationTechnique.surfaceCache.isSupported) return;

    Future<ui.Image> render(Scene scene, Camera camera) async {
      final recorder = ui.PictureRecorder();
      scene.render(
        camera,
        ui.Canvas(recorder),
        viewport: ui.Rect.fromLTWH(0, 0, _width * 1.0, _height * 1.0),
      );
      final picture = recorder.endRecording();
      final image = await picture.toImage(_width, _height);
      picture.dispose();
      while (rendererSubmissions.framesInFlight > 0) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      return image;
    }

    Future<void> frames(Scene scene, Camera camera, int count) async {
      for (var i = 0; i < count; i++) {
        (await render(scene, camera)).dispose();
      }
    }

    Future<Uint8List> capture(
      Scene scene,
      Camera camera, [
      String? name,
    ]) async {
      final image = await render(scene, camera);
      if (name != null) {
        final png = await image.toByteData(format: ui.ImageByteFormat.png);
        captures['surface_cache_$name.png'] = base64Encode(
          png!.buffer.asUint8List(),
        );
      }
      final rgba = (await image.toByteData())!.buffer.asUint8List();
      image.dispose();
      return rgba;
    }

    // Walks through the doorway at a normal pace. Motion alone changes the
    // image evenly from frame to frame, so what the middle of three frames
    // departs from its neighbors' mean by is mostly flicker. The mode without
    // global illumination shows how much is not.
    Future<Map<String, Object?>> flicker(Scene scene) async {
      Camera at(int frame) {
        final x = 1.0 - frame * 0.025;
        return PerspectiveCamera(
          position: vm.Vector3(x, 1.7, 1.6),
          target: vm.Vector3(x - 4, 1.3, -1),
        );
      }

      var sum = 0.0;
      var worst = 0;
      var count = 0;
      final last = <Uint8List>[];
      for (var frame = 0; frame < 100; frame++) {
        if (frame % 10 > 2) {
          await frames(scene, at(frame), 1);
          last.clear();
          continue;
        }
        last.add(await capture(scene, at(frame)));
        if (last.length < 3) continue;
        final between = Uint8List(last[0].length);
        for (var i = 0; i < between.length; i++) {
          between[i] = (last[0][i] + last[2][i] + 1) >> 1;
        }
        final departure = _difference(last[1], between);
        sum += departure['mean']! as double;
        worst = math.max(worst, departure['p999']! as int);
        count++;
      }
      return {'mean': sum / count, 'p999': worst};
    }

    await tester.runAsync(() async {
      for (final mode in ['off', 'field', 'cache']) {
        final scene = _house();
        scene.globalIllumination
          ..enabled = mode != 'off'
          ..feed = IrradianceFeed.rayTraced
          ..technique = mode == 'cache'
              ? GlobalIlluminationTechnique.surfaceCache
              : GlobalIlluminationTechnique.irradianceField;
        // The bottom levels build on another isolate, so wait for them.
        await frames(scene, _livingRoom, 60);
        await Future<void>.delayed(const Duration(seconds: 1));
        await frames(scene, _livingRoom, 200);
        await capture(scene, _livingRoom, '${mode}_living_room');

        final entered = <int, Uint8List>{};
        for (var i = 1; i <= 60; i++) {
          if (const [2, 5, 10, 20, 30, 60].contains(i)) {
            entered[i] = await capture(
              scene,
              _bedroom,
              i == 10 ? '${mode}_bedroom_10_frames' : null,
            );
          } else {
            await frames(scene, _bedroom, 1);
          }
        }
        await frames(scene, _bedroom, 300);
        final settled = await capture(scene, _bedroom, '${mode}_bedroom');
        final next = await capture(scene, _bedroom);
        await frames(scene, _bedroom, 28);
        final later = await capture(scene, _bedroom);
        report[mode] = {
          'entered': {
            for (final MapEntry(:key, :value) in entered.entries)
              '$key': _difference(value, settled),
          },
          'next_frame': _difference(settled, next),
          'after_30_frames': _difference(settled, later),
          'walking': await flicker(scene),
        };

        if (mode == 'cache') {
          report['cost_ms'] = {
            'settled': await _cost(() => frames(scene, _bedroom, 1)),
            // Every patch new on every frame.
            'filling': await _cost(() {
              scene.invalidateGlobalIllumination();
              return frames(scene, _bedroom, 1);
            }),
          };
          for (final view in SurfaceCacheDebugView.values.skip(1)) {
            scene.globalIllumination.surfaceCache.debugView = view;
            await frames(scene, _livingRoom, 8);
            await capture(scene, _livingRoom, 'view_${view.name}');
          }
        }
        scene.dispose();
      }
    });

    binding.reportData = {
      ...captures,
      'surface_cache.json': base64Encode(utf8.encode(jsonEncode(report))),
    };
    // ignore: avoid_print
    print('surface cache: ${jsonEncode(report)}');
    final cache = report['cache']! as Map<String, Object?>;
    final still = cache['next_frame']! as Map<String, Object?>;
    expect(still['mean'], lessThan(0.2));
  });
}

/// The GPU milliseconds of a whole cache update and of each kernel.
Future<Map<String, double>> _cost(Future<void> Function() frame) async {
  final samples = <double>[];
  debugOnSurfaceCacheCompleted = (elapsed) =>
      samples.add(elapsed.inMicroseconds / 1000.0);
  Future<double> median(String? kernel, [int repeats = 1]) async {
    debugSurfaceCacheRepeats = {?kernel: repeats};
    samples.clear();
    for (var i = 0; i < 21; i++) {
      await frame();
    }
    final sorted = [...samples]..sort();
    return sorted[sorted.length ~/ 2];
  }

  final single = await median(null);
  final costs = {'submission': single};
  for (final kernel in _kernels) {
    // Enough that the kernel does not drown in the noise.
    final low = await median(kernel, 9);
    costs[kernel] = (await median(kernel, 41) - low) / 32;
  }
  costs['sum'] = costs.entries
      .where((cost) => cost.key != 'submission')
      .fold(0, (sum, cost) => sum + cost.value);
  debugSurfaceCacheRepeats = {};
  debugOnSurfaceCacheCompleted = null;
  return costs;
}

/// How far two frames lie apart, in steps of 255: the mean over the color
/// channels, and the 99.9th percentile.
Map<String, Object?> _difference(Uint8List a, Uint8List b) {
  final histogram = List.filled(256, 0);
  var sum = 0;
  for (var i = 0; i < a.length; i++) {
    if (i % 4 == 3) continue;
    final d = (a[i] - b[i]).abs();
    histogram[d]++;
    sum += d;
  }
  final count = a.length ~/ 4 * 3;
  var above = count ~/ 1000;
  var worst = 255;
  while (worst > 0 && above >= histogram[worst]) {
    above -= histogram[worst];
    worst--;
  }
  return {'mean': sum / count, 'p999': worst};
}

/// Two rooms with a doorway between them. The left one gets the sun through a
/// window, the right one a lamp behind a screen and a glowing panel.
Scene _house() {
  final scene = Scene()
    ..antiAliasingMode = AntiAliasingMode.none
    ..directionalLight = DirectionalLight(
      direction: vm.Vector3(0.75, -0.55, 0.3),
      intensity: 6,
      castsShadow: true,
      shadowMaxDistance: 30,
    );
  PhysicallyBasedMaterial matte(double r, double g, double b) =>
      PhysicallyBasedMaterial()
        ..baseColorFactor = vm.Vector4(r, g, b, 1)
        ..metallicFactor = 0
        ..roughnessFactor = 0.9;
  final white = matte(0.8, 0.79, 0.76);
  final red = matte(0.7, 0.12, 0.08);
  final blue = matte(0.1, 0.2, 0.6);
  final wood = matte(0.45, 0.28, 0.15);

  // A box from one corner to the other.
  void box(List<double> low, List<double> high, Material material) {
    final a = vm.Vector3.array(low);
    final b = vm.Vector3.array(high);
    scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(b - a), material),
        localTransform: vm.Matrix4.translation((a + b) * 0.5),
      ),
    );
  }

  box([-8.3, -0.3, -4.3], [8.3, 0, 4.3], wood);
  box([-8.3, 3, -4.3], [8.3, 3.3, 4.3], white);
  box([-8.3, 0, -4.3], [8.3, 3, -4], white);
  box([-8.3, 0, 4], [8.3, 3, 4.3], white);
  box([8, 0, -4], [8.3, 3, 4], blue);
  // The window wall of the living room.
  box([-8.3, 0, -4], [-8, 0.8, 4], white);
  box([-8.3, 2.5, -4], [-8, 3, 4], white);
  box([-8.3, 0.8, -4], [-8, 2.5, -2], white);
  box([-8.3, 0.8, 1], [-8, 2.5, 4], white);
  // The wall between the rooms, with its doorway.
  box([-0.1, 0, -4], [0.1, 3, 1], red);
  box([-0.1, 0, 2.2], [0.1, 3, 4], red);
  box([-0.1, 2.1, 1], [0.1, 3, 2.2], red);
  // Furniture.
  box([-6, 0, -3.8], [-3.5, 0.8, -2.8], blue);
  box([-5.2, 0, -1.2], [-3.8, 0.45, -0.2], wood);
  box([3, 0, -3.9], [5.2, 0.5, -1.8], red);
  box([6.4, 0, -3.8], [7.6, 1.9, -3.1], wood);
  box([2, 0, -0.4], [2.1, 1.6, 0.8], white);
  final glow = matte(0.1, 0.1, 0.1)
    ..emissiveFactor = vm.Vector4(1, 0.75, 0.4, 1)
    ..emissiveStrength = 6;
  box([7.9, 1.4, 0.5], [8, 2, 1.6], glow);
  final sphere = SphereGeometry(radius: 0.18, segments: 64, rings: 32);
  for (var i = 0; i < 24; i++) {
    final side = i.isEven ? -1.0 : 1.0;
    scene.add(
      Node(
        mesh: Mesh(sphere, i % 3 == 0 ? red : white),
        localTransform: vm.Matrix4.translationValues(
          side * (2.6 + 4 * ((i * 0.618) % 1)),
          0.18,
          -2.6 + 5 * ((i * 0.414) % 1),
        ),
      ),
    );
  }
  scene.add(
    Node(localTransform: vm.Matrix4.translationValues(1.4, 1.2, 0.2))
      ..addComponent(
        PointLightComponent(
          PointLight(
            color: vm.Vector3(1, 0.8, 0.55),
            intensity: 5,
            castsShadow: true,
          ),
        ),
      ),
  );
  return scene;
}
