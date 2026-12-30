// Temporal anti-aliasing on a real GPU context, held against the same frames
// drawn at several times the size.
// Needs Flutter GPU (run with --enable-impeller).
@TestOn('vm')
@Timeout(Duration(minutes: 2))
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/gpu.dart' as gpu;
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/taa_pass.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

const _size = 128;

void main() {
  if (!gpuAvailable()) {
    test('temporal anti-aliasing', () {}, skip: 'needs Flutter GPU');
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();
  late Scene scene;
  setUpAll(Scene.initializeStaticResources);

  // Blades about a third of a pixel wide, at every angle.
  setUp(() {
    scene = Scene();
    final random = math.Random(3);
    final paint = UnlitMaterial()
      ..baseColorFactor = vm.Vector4(0.7, 0.8, 0.5, 1);
    for (var i = 0; i < 60; i++) {
      final at = vm.Vector3(
        random.nextDouble() * 4 - 2,
        random.nextDouble() * 4 - 2,
        random.nextDouble() - 0.5,
      );
      scene.add(
        Node(
          mesh: Mesh(CuboidGeometry(vm.Vector3(0.012, 1.2, 0.012)), paint),
          localTransform: vm.Matrix4.translation(at)
            ..rotateZ(random.nextDouble() * math.pi),
        ),
      );
    }
  });
  tearDown(() => scene.dispose());

  Future<Uint8List> draw(double x, [int size = _size]) async {
    final recorder = ui.PictureRecorder();
    scene.render(
      PerspectiveCamera(
        position: vm.Vector3(x, 0, 5),
        target: vm.Vector3(x, 0, 0),
      ),
      ui.Canvas(recorder),
      viewport: ui.Rect.fromLTWH(0, 0, size.toDouble(), size.toDouble()),
      pixelRatio: 1,
    );
    final picture = recorder.endRecording();
    final image = await picture.toImage(size, size);
    final bytes = (await image.toByteData())!.buffer.asUint8List();
    image.dispose();
    picture.dispose();
    return bytes;
  }

  // How far the green channel is from a reference drawn at 8 times the size,
  // summed over the pixels, once the camera has moved by [step] a frame.
  Future<({double without, double withTaa})> referenceError(double step) async {
    const frames = 40, scale = 8;
    Future<Uint8List> last(AntiAliasingMode mode) async {
      scene.antiAliasingMode = mode;
      for (var i = 0; i < frames; i++) {
        await draw(i * step);
      }
      // A picture can come out a frame late.
      return draw(frames * step);
    }

    final aliased = await last(AntiAliasingMode.none);
    final resolved = await last(AntiAliasingMode.taa);
    scene.antiAliasingMode = AntiAliasingMode.none;
    for (var i = 0; i < 4; i++) {
      await draw(frames * step, _size * scale);
    }
    final reference = await draw(frames * step, _size * scale);
    var without = 0.0, withTaa = 0.0;
    for (var p = 0; p < _size * _size; p++) {
      var sum = 0;
      for (var y = 0; y < scale; y++) {
        for (var x = 0; x < scale; x++) {
          final row = (p ~/ _size) * scale + y;
          sum +=
              reference[(row * _size * scale + (p % _size) * scale + x) * 4 +
                  1];
        }
      }
      final truth = sum / (scale * scale);
      without += (aliased[p * 4 + 1] - truth).abs();
      withTaa += (resolved[p * 4 + 1] - truth).abs();
    }
    printOnFailure('$withTaa with, $without without');
    return (without: without, withTaa: withTaa);
  }

  test('shows shapes thinner than a pixel', () async {
    final error = await referenceError(0);
    expect(error.withTaa, lessThan(error.without * 0.5));
  });

  test('shows thin shapes in slow motion', () async {
    final error = await referenceError(0.004);
    expect(error.withTaa, lessThan(error.without * 0.7));
  });

  test('sharpening does not build up in the history', () async {
    // The mean difference between neighbors once the picture is still.
    Future<double> contrast(double sharpness) async {
      scene
        ..antiAliasingMode = AntiAliasingMode.taa
        ..temporalAntiAliasing.sharpness = sharpness
        ..temporalAntiAliasing.minimumCurrentWeight = 0.05;
      late Uint8List pixels;
      for (var i = 0; i < 80; i++) {
        pixels = await draw(0);
      }
      var sum = 0;
      for (var i = 5; i < pixels.length; i += 4) {
        sum += (pixels[i] - pixels[i - 4]).abs();
      }
      return sum / (pixels.length ~/ 4);
    }

    final soft = await contrast(0), sharp = await contrast(0.3);
    printOnFailure('$sharp sharpened, $soft without');
    expect(sharp, greaterThan(soft));
    expect(sharp, lessThan(soft * 1.12));
  });

  test('the depth of the last frame is kept without a copy', () {
    final pool = TransientTexturePool();
    final state = TaaHistoryState()..ensureSize(8, 4);
    const depth = TransientTextureDescriptor.color(
      width: 8,
      height: 4,
      format: gpu.PixelFormat.r32Float,
      debugName: 'depth',
    );
    for (var frame = 0; frame < 4; frame++) {
      pool.beginFrame();
      final before = state.previousLinearDepth(pool);
      final now = pool.acquire(depth);
      expect(before, isNot(same(now)));
      expect(before, frame == 0 ? isNull : isNotNull);
      expect(state.keepDepth(pool, now), isNull);
    }
  });

  test('views that share a depth texture copy it instead', () {
    final pool = TransientTexturePool();
    final views = [
      for (var i = 0; i < 2; i++) TaaHistoryState()..ensureSize(8, 4),
    ];
    const depth = TransientTextureDescriptor.color(
      width: 8,
      height: 4,
      format: gpu.PixelFormat.r32Float,
      debugName: 'depth',
    );
    for (var frame = 0; frame < 4; frame++) {
      pool.beginFrame();
      for (final view in views) {
        final before = view.previousLinearDepth(pool);
        final copy = view.keepDepth(pool, pool.acquire(depth));
        if (view == views.last) continue;
        // The other view drew over it in the first frame.
        expect(copy, frame == 0 ? isNull : isNotNull);
        expect(before, frame < 2 ? isNull : same(copy));
      }
    }
  });
}
