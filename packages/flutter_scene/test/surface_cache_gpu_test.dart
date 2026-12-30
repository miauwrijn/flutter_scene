// The surface cache on a real GPU context: against a room whose answer is
// known, in a lamp-lit room with colored walls, while still, and switched on
// and off. Needs Flutter GPU with compute (run with --enable-impeller
// --enable-flutter-gpu).
@TestOn('vm')
@Timeout(Duration(minutes: 3))
library;

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/gi_scene.dart'
    show GiScene, giBuildOnIsolate;
import 'package:scene3d/src/render/range_buffer.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

const _size = 256;

final _coated = FmatMaterial.define(
  PhysicallyBasedMaterial.source,
  features: const {PhysicallyBasedFeature.clearcoat},
);

PhysicallyBasedMaterial _matte(
  double r,
  double g,
  double b, {
  double glow = 0,
}) => PhysicallyBasedMaterial()
  ..baseColorFactor = vm.Vector4(r, g, b, 1)
  ..metallicFactor = 0
  ..roughnessFactor = 1
  ..emissiveFactor = vm.Vector4(glow, glow, glow, 1);

/// The mean of the green channel.
double _mean(Uint8List pixels) {
  var sum = 0;
  for (var i = 1; i < pixels.length; i += 4) {
    sum += pixels[i];
  }
  return sum / (pixels.length ~/ 4);
}

/// A closed 8 by 4 by 8 room of solid walls: left, right, and the rest.
void _addRoom(Scene scene, Material left, Material right, Material rest) {
  void wall(vm.Vector3 size, vm.Vector3 center, Material material) => scene.add(
    Node(
      mesh: Mesh(CuboidGeometry(size), material),
      localTransform: vm.Matrix4.translation(center),
    ),
  );
  wall(vm.Vector3(0.5, 5, 9), vm.Vector3(-4.25, 2, 0), left);
  wall(vm.Vector3(0.5, 5, 9), vm.Vector3(4.25, 2, 0), right);
  wall(vm.Vector3(8, 0.5, 9), vm.Vector3(0, -0.25, 0), rest);
  wall(vm.Vector3(8, 0.5, 9), vm.Vector3(0, 4.25, 0), rest);
  wall(vm.Vector3(8, 4, 0.5), vm.Vector3(0, 2, -4.25), rest);
  wall(vm.Vector3(8, 4, 0.5), vm.Vector3(0, 2, 4.25), rest);
}

void main() {
  if (!gpuAvailable() || !gpu.supportsCompute) {
    test('surface cache', () {}, skip: 'needs Flutter GPU with compute');
    return;
  }

  TestWidgetsFlutterBinding.ensureInitialized();
  late Scene scene;
  late PerspectiveCamera camera;
  final dump = Platform.environment['SURFACE_CACHE_DUMP'];

  setUp(() async {
    giBuildOnIsolate = false;
    camera = PerspectiveCamera(
      position: vm.Vector3(0, 1.7, 3.5),
      target: vm.Vector3(0, 1.5, -4),
    );
    await Scene.initializeStaticResources();
    scene = Scene()
      ..antiAliasingMode = AntiAliasingMode.none
      ..toneMapping = ToneMappingMode.linear
      ..globalIllumination.enabled = true
      ..globalIllumination.technique = GlobalIlluminationTechnique.surfaceCache;
    await Scene.preload(compute: true);
  });
  tearDown(() {
    scene.dispose();
    giBuildOnIsolate = true;
  });

  Future<Uint8List> draw() async {
    final recorder = ui.PictureRecorder();
    scene.render(
      camera,
      ui.Canvas(recorder),
      viewport: const ui.Rect.fromLTWH(0, 0, _size * 1.0, _size * 1.0),
    );
    final picture = recorder.endRecording();
    final image = await picture.toImage(_size, _size);
    final bytes = (await image.toByteData())!.buffer.asUint8List();
    image.dispose();
    picture.dispose();
    await Future<void>.delayed(const Duration(milliseconds: 5));
    return bytes;
  }

  Future<Uint8List> drawFrames(int count, [String? name]) async {
    late Uint8List pixels;
    for (var i = 0; i < count; i++) {
      pixels = await draw();
    }
    if (dump != null && name != null) {
      final buffer = await ui.ImmutableBuffer.fromUint8List(pixels);
      final codec = await ui.ImageDescriptor.raw(
        buffer,
        width: _size,
        height: _size,
        pixelFormat: ui.PixelFormat.rgba8888,
      ).instantiateCodec();
      final image = (await codec.getNextFrame()).image;
      final png = await image.toByteData(format: ui.ImageByteFormat.png);
      File('$dump/$name.png').writeAsBytesSync(png!.buffer.asUint8List());
    }
    return pixels;
  }

  double linear(int value) {
    final s = value / 255;
    return s <= 0.04045
        ? s / 12.92
        : math.pow((s + 0.055) / 1.055, 2.4).toDouble();
  }

  // The mean linear color of a part of the image, in fractions of its size.
  vm.Vector3 mean(
    Uint8List pixels,
    double x0,
    double y0,
    double x1,
    double y1,
  ) {
    final sum = vm.Vector3.zero();
    var count = 0;
    for (var y = (y0 * _size).floor(); y < y1 * _size; y++) {
      for (var x = (x0 * _size).floor(); x < x1 * _size; x++) {
        final p = (y * _size + x) * 4;
        sum.add(
          vm.Vector3(
            linear(pixels[p]),
            linear(pixels[p + 1]),
            linear(pixels[p + 2]),
          ),
        );
        count++;
      }
    }
    return sum / count.toDouble();
  }

  // The largest and the mean change of a channel between two frames.
  (int, double) change(Uint8List a, Uint8List b) {
    var most = 0;
    var sum = 0;
    for (var i = 0; i < a.length; i++) {
      final d = (a[i] - b[i]).abs();
      most = math.max(most, d);
      sum += d;
    }
    return (most, sum / a.length);
  }

  test('gives a glowing closed room its exact light', () async {
    // Every surface glows with 0.2 and reflects half, so the light arriving
    // anywhere is 0.2 / (1 - 0.5), whatever the room's shape.
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, glow, glow, glow);
    scene.globalIllumination.surfaceCache.debugView =
        SurfaceCacheDebugView.irradiance;
    final pixels = await drawFrames(240, 'furnace');
    for (final (x, y) in const [(0.4, 0.4), (0.05, 0.4), (0.4, 0.85)]) {
      final light = mean(pixels, x, y, x + 0.1, y + 0.1);
      printOnFailure('$light');
      expect(light.g, closeTo(0.4, 0.02));
    }
  });

  test('keeps the reflection of the sky out of a closed room', () async {
    final glossy = PhysicallyBasedMaterial(definition: _coated)
      ..baseColorFactor = vm.Vector4(0.5, 0.5, 0.5, 1)
      ..metallicFactor = 0
      ..roughnessFactor = 0.3
      ..clearcoat = 1
      ..clearcoatRoughness = 0.1;
    _addRoom(scene, glossy, glossy, glossy);
    for (final screenSpace in const [false, true]) {
      scene.screenSpaceReflections
        ..enabled = screenSpace
        ..replaceEnvironmentSpecular = true;
      final light = mean(await drawFrames(120), 0.1, 0.1, 0.9, 0.9);
      printOnFailure('$light');
      expect(light.length, lessThan(0.003));
    }
  });

  test('fades into the environment at the end of its reach', () async {
    // A closed box is dark where the cache reaches and lit by the sky beyond.
    final white = _matte(0.8, 0.8, 0.8);
    void wall(vm.Vector3 size, vm.Vector3 center) => scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(size), white),
        localTransform: vm.Matrix4.translation(center),
      ),
    );
    for (final side in const [-1.0, 1.0]) {
      wall(vm.Vector3(1, 30, 62), vm.Vector3(30.5 * side, 0, 0));
      wall(vm.Vector3(62, 1, 62), vm.Vector3(0, 15.5 * side, 0));
      wall(vm.Vector3(62, 30, 1), vm.Vector3(0, 0, 30.5 * side));
    }
    // Reaches 16 m, which ends in the middle of the wall in view.
    scene.globalIllumination.surfaceCache
      ..cascadeCount = 3
      ..focus = vm.Vector3(-14, 0, -30);
    camera = PerspectiveCamera(
      position: vm.Vector3(0, 0, -5),
      target: vm.Vector3(0, 0, -30),
    );
    final pixels = await drawFrames(150, 'fade');
    final columns = [
      for (var x = 0; x < 32; x++)
        mean(pixels, x / 32, 0.4, (x + 1) / 32, 0.6).g,
    ];
    printOnFailure('$columns');
    final range = columns.last - columns.first;
    expect(range, greaterThan(0.1));
    for (var i = 1; i < columns.length; i++) {
      expect(columns[i] - columns[i - 1], lessThan(0.5 * range));
    }
  });

  test('lights every compartment of a bookcase', () async {
    // Boards closer together than a patch is wide, in the room where the light
    // is 0.4 on every surface.
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, glow, glow, glow);
    for (var i = 0; i < 10; i++) {
      scene.add(
        Node(
          mesh: Mesh(CuboidGeometry(vm.Vector3(2, 0.02, 0.3)), glow),
          localTransform: vm.Matrix4.translation(
            vm.Vector3(0, 0.9 + 0.13 * i, -3.85),
          ),
        ),
      );
    }
    camera = PerspectiveCamera(
      position: vm.Vector3(0.3, 1.6, -1.8),
      target: vm.Vector3(0, 1.5, -4),
    );
    scene.globalIllumination.surfaceCache.debugView =
        SurfaceCacheDebugView.irradiance;
    final pixels = await drawFrames(120, 'bookcase');
    var off = 0;
    for (var i = 1; i < pixels.length; i += 4) {
      if ((linear(pixels[i]) - 0.4).abs() > 0.06) off++;
    }
    expect(off / (_size * _size), lessThan(0.01));
  });

  test('reads the metalness of a surface from its texture', () async {
    // The same room, white, with the half of it that is not metal coming from
    // the texture. The factor stays at 1, as glTF leaves it.
    final glow = _matte(1, 1, 1, glow: 0.2)
      ..metallicFactor = 1
      ..metallicRoughnessTexture = Texture2D.fromPixels(
        Uint8List.fromList([
          for (var i = 0; i < 16; i++) ...[0, 255, 128, 255],
        ]),
        4,
        4,
        content: TextureContent.data,
      );
    _addRoom(scene, glow, glow, glow);
    scene.globalIllumination.surfaceCache.debugView =
        SurfaceCacheDebugView.irradiance;
    final pixels = await drawFrames(240);
    final light = mean(pixels, 0.4, 0.4, 0.5, 0.5);
    printOnFailure('$light');
    expect(light.g, closeTo(0.4, 0.02));
  });

  test('takes the color a material gives for traced light', () async {
    // Drawn half gray, but traced as one that reflects nothing, so a wall only
    // gets the 0.2 that the others glow with.
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2)
      ..globalIlluminationColor = vm.Vector3.zero();
    _addRoom(scene, glow, glow, glow);
    scene.globalIllumination.surfaceCache.debugView =
        SurfaceCacheDebugView.irradiance;
    final light = mean(await drawFrames(120), 0.4, 0.4, 0.5, 0.5);
    printOnFailure('$light');
    expect(light.g, closeTo(0.2, 0.01));
  });

  test('carries the colors of the walls through a lamp-lit room', () async {
    _addRoom(
      scene,
      _matte(0.8, 0.05, 0.05),
      _matte(0.05, 0.8, 0.05),
      _matte(0.8, 0.8, 0.8),
    );
    scene.add(
      Node(localTransform: vm.Matrix4.translation(vm.Vector3(0, 3.4, 0)))
        ..addComponent(PointLightComponent(PointLight(intensity: 12))),
    );
    final early = await drawFrames(30, 'room_early');
    final settled = await drawFrames(250, 'room');
    final left = mean(settled, 0.25, 0.45, 0.4, 0.6);
    final right = mean(settled, 0.6, 0.45, 0.75, 0.6);
    expect(left.r / left.g, greaterThan(right.r / right.g * 1.05));
    // Half a second in, the room is most of the way there.
    final (_, sinceEarly) = change(early, settled);
    expect(sinceEarly, lessThan(16));
    // A still camera sees a still image.
    final (most, average) = change(settled, await draw());
    expect(most, lessThanOrEqualTo(3));
    expect(average, lessThan(0.2));
    printOnFailure('left $left right $right early $sinceEarly');
    printOnFailure('change $most $average');
    for (final view in SurfaceCacheDebugView.values.skip(1)) {
      scene.globalIllumination.surfaceCache.debugView = view;
      await drawFrames(6, 'room_${view.name}');
    }
  });

  test('a mesh that joins the traced scene uploads alone', () {
    Float32List block(int records) => Float32List(records * 4);
    final buffer = RangeBuffer(16);
    final first = buffer.add(block(1000));
    // Growing uploads the first again, and leaves room.
    final second = buffer.add(block(100));
    var before = buffer.uploadedBytes;
    expect(buffer.add(block(50)), 1100);
    expect(buffer.uploadedBytes - before, 50 * 16);

    buffer.remove(second);
    expect(buffer.add(block(100)), 1150, reason: 'frames may still read it');
    for (var i = 0; i < 3; i++) {
      buffer.beginFrame();
    }
    before = buffer.uploadedBytes;
    expect(buffer.add(block(100)), second);
    expect(buffer.uploadedBytes - before, 100 * 16);
    expect(first, 0);
  });

  test('a node can stay out of the traced scene', () async {
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, glow, glow, glow);
    final cube = CuboidGeometry(vm.Vector3.all(0.2));
    final single = Node(mesh: Mesh(cube, glow));
    final many = Node()
      ..addComponent(
        InstancedMeshComponent(
          InstancedMesh(geometry: cube, material: glow)
            ..addInstance(vm.Matrix4.translation(vm.Vector3(1, 1, 0)))
            ..addInstance(vm.Matrix4.translation(vm.Vector3(-1, 1, 0))),
        ),
      );
    // Static nodes skip their refresh while nothing changes.
    for (final node in [single, many]) {
      scene.add(node..shadowStatic = true);
    }
    Future<int> traced() async {
      await drawFrames(3);
      return GiScene.debugLastFrame!.bounded;
    }

    expect(await traced(), 9);
    single.contributesToGlobalIllumination = false;
    expect(await traced(), 8);
    many.contributesToGlobalIllumination = false;
    expect(await traced(), 6);
    many.contributesToGlobalIllumination = true;
    expect(await traced(), 8);
  });

  test('gives the same light when it updates every other frame', () async {
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, glow, glow, glow);
    scene.globalIllumination.surfaceCache
      ..updateInterval = 2
      ..debugView = SurfaceCacheDebugView.irradiance;
    final updated = await drawFrames(480);
    final skipped = await draw();
    for (final pixels in [updated, skipped]) {
      expect(mean(pixels, 0.4, 0.4, 0.5, 0.5).g, closeTo(0.4, 0.02));
    }
  });

  test('keeps its light when the ray budget changes', () async {
    final glow = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, glow, glow, glow);
    final cache = scene.globalIllumination.surfaceCache
      ..debugView = SurfaceCacheDebugView.settled;
    // Greener with every ray a patch has gathered.
    Future<double> gathered(int frames) async =>
        mean(await drawFrames(frames), 0.4, 0.4, 0.5, 0.5).g;
    final fresh = await gathered(3);
    final before = await gathered(240);
    expect(before, greaterThan(fresh + 0.05));
    for (final budget in const [1 << 13, 1 << 17, 1 << 15]) {
      cache.maxRaysPerFrame = budget;
      final after = await gathered(3);
      printOnFailure('$budget: $fresh, $before, $after');
      expect(after, greaterThan(before - 0.02));
    }
  });

  test('keeps the light of a bright room out of the one next door', () async {
    final white = _matte(0.8, 0.8, 0.8);
    _addRoom(scene, white, white, white);
    Node lamp(vm.Vector3 position, double intensity) =>
        Node(localTransform: vm.Matrix4.translation(position))..addComponent(
          PointLightComponent(
            PointLight(intensity: intensity, castsShadow: true),
          ),
        );
    // A wall thinner than a patch, over a floor both rooms share.
    scene
      ..add(
        Node(
          mesh: Mesh(CuboidGeometry(vm.Vector3(0.1, 4, 8)), white),
          localTransform: vm.Matrix4.translation(vm.Vector3(0.06, 2, 0)),
        ),
      )
      ..add(lamp(vm.Vector3(-1, 1, 0), 12));
    scene.globalIllumination.surfaceCache.debugView =
        SurfaceCacheDebugView.irradiance;
    PerspectiveCamera inRoom(double side) => PerspectiveCamera(
      position: vm.Vector3(3.6 * side, 1.7, 3.5),
      target: vm.Vector3(0, 0.3, -2),
    );

    // The bright room first, so its patches are there to borrow from.
    camera = inRoom(-1);
    expect(_mean(await drawFrames(60)), greaterThan(100));
    camera = inRoom(1);
    expect(_mean(await drawFrames(10)), lessThan(1));

    // The dark room does have patches, which a lamp of its own lights.
    scene.add(lamp(vm.Vector3(2, 2, 0), 0.5));
    expect(_mean(await drawFrames(60)), greaterThan(30));
  });

  test('falls back to the irradiance field where it cannot run', () async {
    final grey = _matte(0.5, 0.5, 0.5);
    _addRoom(scene, grey, grey, grey);
    scene.globalIllumination.feed = IrradianceFeed.rayTraced;
    scene.debugSurfaceCacheScene.debugFail();
    await drawFrames(3);
    expect(
      scene.renderStats.latest!.views.first.passes.map((p) => p.name),
      allOf(
        contains('IrradianceTracePass'),
        isNot(contains('SurfaceCachePass')),
      ),
    );
  });

  test('gives each view a cache of its own', () async {
    final grey = _matte(0.5, 0.5, 0.5, glow: 0.2);
    _addRoom(scene, grey, grey, grey);
    // A frame held back while the GPU catches up would draw no views.
    scene.maxGpuFramesInFlight = 0;
    for (var i = 0; i < 3; i++) {
      final recorder = ui.PictureRecorder();
      scene.renderViews(
        [
          RenderView(
            camera: camera,
            viewport: const Rect2D.fromLTWH(0, 0, 0.5, 1),
          ),
          RenderView(
            camera: OrthographicCamera(
              position: vm.Vector3(0, 1.7, 3.5),
              target: vm.Vector3(0, 1.5, -4),
            ),
            viewport: const Rect2D.fromLTWH(0.5, 0, 0.5, 1),
          ),
        ],
        ui.Canvas(recorder),
        region: const ui.Rect.fromLTWH(0, 0, 256, 128),
        pixelRatio: 1.0,
      );
      final picture = recorder.endRecording();
      (await picture.toImage(256, 128)).dispose();
      picture.dispose();
      await Future<void>.delayed(const Duration(milliseconds: 5));
    }
    expect(
      scene.renderStats.latest!.views.map(
        (view) => view.passes.where((p) => p.name == 'SurfaceCachePass').length,
      ),
      [1, 1],
    );
    expect(scene.debugSurfaceCacheScene.failed, isFalse);
  });

  test('keeps nothing once it is off', () async {
    final grey = _matte(0.5, 0.5, 0.5);
    _addRoom(scene, grey, grey, grey);
    await drawFrames(3);
    expect(scene.debugHeldHistoryTargets, contains('surfaceCache'));
    expect(
      scene.renderStats.latest!.views.first.passes.map((p) => p.name),
      contains('SurfaceCachePass'),
    );
    scene.globalIllumination.enabled = false;
    await drawFrames(3);
    expect(scene.debugHeldHistoryTargets, isNot(contains('surfaceCache')));
    expect(
      scene.renderStats.latest!.views.first.passes.map((p) => p.name),
      isNot(anyOf(contains('SurfaceCachePass'), contains('DepthPrepass'))),
    );
  });
}
