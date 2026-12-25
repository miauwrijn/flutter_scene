// A runtime virtual texture on a real GPU context: baked by an app shader,
// asked for by pixels, drawn into, invalidated, and read back.
// Needs Flutter GPU (run with --enable-impeller) and impellerc.
@TestOn('vm')
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_gpu_shaders/build.dart'
    show shaderBundleImpellercArguments;
import 'package:flutter_gpu_shaders/environment.dart' show findImpellerC;
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/fmat/fmat_bytes_library.dart';
import 'package:scene3d/src/fmat/runtime_compile.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import 'support/gpu_available.dart';

// Bakes the position itself, 0.5 at the origin and a step per unit, and the
// layer and the app's own paint value in blue.
const _position = '''
#include <virtual_texture_bake.glsl>
uniform Paint { vec4 value; } paint;
out vec4 frag_color;
void main() {
  float blue = float(VirtualTextureLayer()) * 100.0 + paint.value.x;
  frag_color = vec4(0.5 + VirtualTexturePosition() / 255.0, blue / 255.0, 1.0);
}
''';

// Neither the layer nor the texel size, so it reflects no bake block.
const _plain = '''
precision highp float;
out vec4 frag_color;
void main() { frag_color = vec4(0.0, 0.0, 0.0, 1.0); }
''';

const _lookup = '''
uniform Lookup {
  highp vec4 area;
  highp vec4 pool;
  highp vec4 sampling;
} lookup_info;
uniform sampler2D pages;
in highp vec2 v_position;
out vec4 frag_color;
''';

// Reads the cache at the position of each pixel, and the level it found.
const _read =
    '''
precision highp float;
#include <virtual_texture.glsl>
$_lookup
uniform sampler2D layer;
void main() {
  VirtualTexture source = MakeVirtualTexture(
      lookup_info.area, lookup_info.pool, lookup_info.sampling);
  VirtualTextureLookup at = LookupVirtualTexture(
      source, pages, v_position, dFdx(v_position), dFdy(v_position));
  vec4 cached = SampleVirtualTexture(layer, at);
  frag_color = VirtualTextureReady(source)
      ? vec4(cached.rgb, at.level / 255.0)
      : vec4(0.0, 0.0, 1.0, 1.0);
}
''';

// The same lookup in the feedback variant.
const _ask =
    '''
precision highp float;
#define FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK
#include <virtual_texture.glsl>
$_lookup
void main() {
  VirtualTexture source = MakeVirtualTexture(
      lookup_info.area, lookup_info.pool, lookup_info.sampling);
  VirtualTextureLookup at = LookupVirtualTexture(
      source, pages, v_position, dFdx(v_position), dFdy(v_position));
  frag_color = virtual_texture_request + vec4(at.blend * 0.0);
}
''';

// Looked up by texture coordinates, so it works on any mesh.
const _material = '''
material {
  name: "Cached",
  shading_model: unlit,
  parameters: [
    { type: sampler2d, name: wall_color },
    { type: sampler2d, name: wall_pages },
    { type: vec4, name: wall_area },
    { type: vec4, name: wall_pool },
    { type: vec4, name: wall_sampling },
  ],
}
fragment {
  #include <virtual_texture.glsl>

  void Surface(inout MaterialInputs material) {
    VirtualTexture wall = MakeVirtualTexture(
        material_params.wall_area, material_params.wall_pool,
        material_params.wall_sampling);
    highp vec2 uv = GetUV0();
    VirtualTextureLookup at =
        LookupVirtualTexture(wall, wall_pages, uv, dFdx(uv), dFdy(uv));
    material.base_color = SampleVirtualTexture(wall_color, at);
    PrepareMaterial(material);
  }
}
''';

const _shaders = {
  'position': _position,
  'plain': _plain,
  'read': _read,
  'ask': _ask,
};

Future<gpu.ShaderLibrary> _compile(Uri impellerc, Directory shaders) async {
  final dir = Directory.systemTemp.createTempSync('virtual_texture_test_');
  try {
    for (final (name, source) in _shaders.entries.map(
      (e) => (e.key, e.value),
    )) {
      File('${dir.path}/$name.frag').writeAsStringSync(source);
    }
    final bundle = File('${dir.path}/test.shaderbundle');
    final result = await Process.run(
      impellerc.toFilePath(),
      shaderBundleImpellercArguments(
        outputBundleFilePath: bundle.uri,
        manifestJson: jsonEncode({
          for (final name in _shaders.keys)
            name: {'type': 'fragment', 'file': '${dir.path}/$name.frag'},
        }),
        manifestDirectory: dir.uri,
        shaderLibDirectory: impellerc.resolve('./shader_lib'),
        includeDirectories: [shaders.uri],
        glesLanguageVersion: 300,
      ),
    );
    if (result.exitCode != 0) {
      throw StateError('impellerc failed: ${result.stderr}${result.stdout}');
    }
    return (await gpu.loadShaderLibraryFromBytesAsync(
      ByteData.sublistView(bundle.readAsBytesSync()),
    ))!;
  } finally {
    dir.deleteSync(recursive: true);
  }
}

Future<Uint8List> _pixels(gpu.Texture texture) async {
  final image = texture.asImage();
  final bytes = (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
  image.dispose();
  return bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes);
}

void main() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  Uri? impellerc;
  try {
    impellerc = await findImpellerC();
  } catch (_) {
    impellerc = null;
  }
  final skip = !gpuAvailable()
      ? 'no GPU context in this environment'
      : impellerc == null
      ? 'impellerc not found in the SDK cache'
      : false;
  final shaders = Directory('../scene3d/shaders').absolute;

  late gpu.ShaderLibrary library;
  setUpAll(() async {
    if (skip != false) return;
    await Scene.initializeStaticResources();
    library = await _compile(impellerc!, shaders);
  });

  // 64 units, from 0.0625 units a texel: 16 pages a side and 5 levels.
  VirtualTextureLayout layout({int columns = 10, int rows = 10}) =>
      VirtualTextureLayout(
        extent: 64,
        finestTexelSize: 0.0625,
        pageSize: 64,
        poolColumns: columns,
        poolRows: rows,
      );

  RuntimeVirtualTexture create({
    VirtualTextureLayout? size,
    int pageBudget = 1000,
    String shader = 'position',
    List<VirtualTextureLayer> layers = const [VirtualTextureLayer()],
  }) {
    final texture = RuntimeVirtualTexture(
      bakeShader: library[shader]!,
      layout: size ?? layout(),
      layers: layers,
      pageBudget: pageBudget,
    );
    if (shader == 'position') {
      texture.setUniformBlockFromFloats('Paint', [0, 0, 0, 0]);
    }
    addTearDown(texture.dispose);
    return texture;
  }

  Texture2D solid(int r, int g, int b, int a) => Texture2D.fromPixels(
    Uint8List.fromList([
      for (var i = 0; i < 4; i++) ...[r, g, b, a],
    ]),
    2,
    2,
  );

  // Draws [side] units of the surface around ([u], [v]) into 32 by 32 pixels.
  Future<Uint8List> draw(
    RuntimeVirtualTexture texture,
    String shader,
    double u,
    double v,
    double side, {
    int layer = 0,
  }) {
    final target = gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      32,
      32,
    );
    final fragment = library[shader]!;
    final half = side / 2;
    final quad = Float32List.fromList([
      for (final (x, y) in const [
        (-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), //
        (-1.0, -1.0), (1.0, 1.0), (1.0, -1.0), //
      ]) ...[x, y, u + x * half, v - y * half],
    ]);
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(gpu.ColorAttachment(texture: target)),
    );
    gpu.BufferView upload(List<double> floats) {
      final buffer = gpu.gpuContext.createDeviceBufferWithCopy(
        ByteData.sublistView(Float32List.fromList(floats)),
      );
      return gpu.BufferView(
        buffer,
        offsetInBytes: 0,
        lengthInBytes: buffer.sizeInBytes,
      );
    }

    pass
      ..bindPipeline(
        gpu.gpuContext.createRenderPipeline(
          baseShaderLibrary['VirtualTextureBakeVertex']!,
          fragment,
        ),
      )
      ..bindVertexBuffer(upload(quad))
      ..bindUniform(
        fragment.getUniformSlot('Lookup'),
        upload(texture.lookupUniforms),
      )
      ..bindTexture(fragment.getUniformSlot('pages'), texture.pageTable);
    if (shader == 'read') {
      pass.bindTexture(
        fragment.getUniformSlot('layer'),
        texture.layerTexture(layer),
        sampler: gpu.SamplerOptions(
          minFilter: gpu.MinMagFilter.linear,
          magFilter: gpu.MinMagFilter.linear,
        ),
      );
    } else {
      pass.bindUniform(
        fragment.getUniformSlot('VirtualTextureFeedbackInfo'),
        upload([1, 0, 0, 0]),
      );
    }
    pass.draw(6);
    commandBuffer.submit();
    return _pixels(target);
  }

  // Asks for what the view shows, as a scene's feedback pass does, and bakes.
  Future<void> look(
    RuntimeVirtualTexture texture,
    double u,
    double v,
    double side,
  ) async {
    VirtualTextureFeedback.decode(await draw(texture, 'ask', u, v, side));
    texture.update();
  }

  test('pixels get the pages they ask for', () async {
    final texture = create();
    expect(texture.isReady, isFalse);
    expect((await draw(texture, 'read', 0, 0, 2)).sublist(0, 3), [0, 0, 255]);
    texture.update();
    expect(texture.isReady, isTrue);
    expect(texture.pool.residentCount, 1);

    // The whole area, a part at the origin, off center, and at the corner.
    for (final (u, v, side, level) in [
      (0.0, 0.0, 64.0, 4.0),
      (0.3, -0.2, 2.0, 0.0),
      (-13.7, 21.1, 4.0, 1.0),
      (30.9, 30.9, 2.0, 0.0),
    ]) {
      await look(texture, u, v, side);
      expect(texture.isSettled, isTrue);
      final pixels = await draw(texture, 'read', u, v, side);
      for (var y = 0; y < 32; y++) {
        for (var x = 0; x < 32; x++) {
          final at = (y * 32 + x) * 4;
          final wantU = 127.5 + u + ((x + 0.5) / 32 - 0.5) * side;
          final wantV = 127.5 + v + ((y + 0.5) / 32 - 0.5) * side;
          expect(pixels[at], closeTo(wantU, 1.6), reason: '($x, $y) of $side');
          expect(pixels[at + 1], closeTo(wantV, 1.6), reason: '($x, $y)');
          expect(pixels[at + 3], lessThanOrEqualTo(level + 1));
        }
      }
    }
  }, skip: skip);

  test('a missing page reads a coarser one in its place', () async {
    final texture = create()..update();
    final before = await draw(texture, 'read', 5, 5, 2);
    expect(before[3], 4);
    expect(before[0], closeTo(127.5 + 5, 1.6));
    await look(texture, 5, 5, 2);
    final after = await draw(texture, 'read', 5, 5, 2);
    expect(after[3], lessThanOrEqualTo(1));
  }, skip: skip);

  test('the budget spreads the bakes over updates', () async {
    final texture = create(pageBudget: 2)..update();
    await look(texture, 0, 0, 4);
    var updates = 1;
    while (!texture.isSettled && updates < 50) {
      texture.update();
      expect(texture.lastBaked.length, lessThanOrEqualTo(2));
      updates++;
    }
    expect(updates, greaterThan(1));
    expect(texture.isSettled, isTrue);
  }, skip: skip);

  test('a pool too small leaves out the finest levels', () async {
    final texture = create(size: layout(columns: 4, rows: 3))..update();
    texture
      ..requestRegion(-32, -32, 0, 0, texelSize: 0.0625)
      ..update();
    // Too many for the pool at once, so a coarser level stands in.
    expect(texture.isSettled, isTrue);
    for (var x = 0; x < 16; x++) {
      texture.requestPage(VirtualTexturePage(0, x, 0));
    }
    texture.update();
    expect(texture.residencyBias, greaterThan(0));
    expect(texture.isSettled, isTrue);
    for (var i = 0; i <= texture.requestLifetime; i++) {
      texture.update();
    }
    expect(texture.residencyBias, 0);
  }, skip: skip);

  test('repaints what changed', () async {
    final texture = create()..update();
    await look(texture, 0, 0, 2);
    texture
      ..setUniformBlockFromFloats('Paint', [9, 0, 0, 0])
      ..invalidate();
    expect((await draw(texture, 'read', 0, 0, 2))[2], 0);
    await look(texture, 0, 0, 2);
    expect((await draw(texture, 'read', 0, 0, 2))[2], 9);
  }, skip: skip);

  test('draws decals and meshes over the bake, in order', () async {
    final texture = create(
      shader: 'plain',
      layers: const [VirtualTextureLayer(), VirtualTextureLayer()],
    )..update();
    final red = VirtualTextureDraw.decal(
      center: vm.Vector2(4, 4),
      size: vm.Vector2(2, 2),
      layerTextures: [solid(255, 0, 0, 255), solid(0, 0, 255, 255)],
      order: 1,
    );
    final green = VirtualTextureDraw(
      mesh: MeshData(
        positions: Float32List.fromList([0, 0, 0, 10, 0, 0, 0, 0, 10]),
        vertexCount: 3,
      ),
      transform: VirtualTexturePlane.xz().transform,
      layerTextures: [solid(0, 255, 0, 255)],
      tint: vm.Vector4(1, 1, 1, 0.5),
    );
    texture
      ..add(red)
      ..add(green);
    expect(texture.draws, [green, red]);
    expect(() => texture.add(red), throwsArgumentError);

    Future<List<int>> at(double u, double v, {int layer = 0}) async {
      await look(texture, u, v, 0.5);
      final pixels = await draw(texture, 'read', u, v, 0.5, layer: layer);
      return pixels.sublist(16 * 33 * 4, 16 * 33 * 4 + 3);
    }

    expect(await at(4, 4), [255, 0, 0]);
    expect(await at(4, 4, layer: 1), [0, 0, 255]);
    expect(await at(1, 1), [0, closeTo(128, 1), 0]);
    expect(await at(1, 1, layer: 1), [0, 0, 0]);
    expect(await at(8, 8), [0, 0, 0]);

    red.transform = VirtualTextureDraw.decalTransform(
      center: vm.Vector2(8, 8),
      size: vm.Vector2(2, 2),
    );
    expect(await at(8, 8), [255, 0, 0]);
    expect(await at(4, 4), [0, closeTo(128, 1), 0]);
    expect(texture.remove(green), isTrue);
    expect(texture.remove(green), isFalse);
    expect(await at(4, 4), [0, 0, 0]);
  }, skip: skip);

  test('requests go to the texture that was read', () async {
    final a = create()..update();
    final b = create()..update();
    await look(b, 0, 0, 2);
    a.update();
    expect(a.pool.residentCount, 1);
    expect(b.pool.residentCount, greaterThan(1));
  }, skip: skip);

  test('hands onBakeLevel the area each draw covers', () {
    final calls = <(int, int)>[];
    create(layers: const [VirtualTextureLayer(), VirtualTextureLayer()])
      ..onBakeLevel = (bake) {
        calls.add((bake.layer, bake.level));
        expect(bake.touches(-0.1, -0.1, 0.1, 0.1), isTrue);
        expect(bake.touches(1e6, 1e6, 1e6 + 1, 1e6 + 1), isFalse);
      }
      ..update();
    expect(calls, [(0, 4), (1, 4)]);
  }, skip: skip);

  test('settings reach the shader, and bad ones are refused', () {
    final texture = create()
      ..lodBias = 1
      ..maxAnisotropy = 8
      ..update();
    expect(texture.lookupUniforms.sublist(8, 11), [2, 0.125, 4]);
    expect(() => texture.maxAnisotropy = 0, throwsRangeError);
    expect(() => texture.lodBias = double.nan, throwsArgumentError);
    expect(() => texture.requestLifetime = 0, throwsRangeError);
    final feedback = VirtualTextureFeedback();
    expect(() => feedback.pixelSpacing = 0, throwsRangeError);
    expect(() => feedback.frameInterval = 0, throwsRangeError);
    expect(() => feedback.maxInFlight = 0, throwsRangeError);
  }, skip: skip);

  test('dispose is final and frees its id', () {
    for (var i = 0; i < RuntimeVirtualTexture.maxTextures + 5; i++) {
      final texture = RuntimeVirtualTexture(
        bakeShader: library['plain']!,
        layout: VirtualTextureLayout(
          extent: 1,
          finestTexelSize: 1,
          pageSize: 16,
          poolColumns: 1,
          poolRows: 1,
        ),
      );
      texture
        ..dispose()
        ..dispose();
      expect(texture.isDisposed, isTrue);
      expect(texture.update, throwsStateError);
    }
  }, skip: skip);

  test('a scene asks for the pages of a wall by itself', () async {
    final cache = Directory.systemTemp.createTempSync('virtual_texture_fmat_');
    addTearDown(() => cache.deleteSync(recursive: true));
    final compiled = await FmatRuntimeCompiler(
      impellerc: impellerc!,
      shaderLibDirectory: impellerc.resolve('./shader_lib'),
      includeDirectories: [shaders.uri],
      cacheDirectory: cache,
    ).compile(_material);
    final materials = await FmatBytesLibrary.load(
      compiled.shaderBundle,
      compiled.sidecar,
    );
    final material = materials.createMaterial(compiled.entryName);

    final wall = RuntimeVirtualTexture(
      bakeShader: library['plain']!,
      layout: VirtualTextureLayout(
        extent: 1,
        finestTexelSize: 1 / 4096,
        pageSize: 64,
      ),
      center: vm.Vector2(0.5, 0.5),
      layers: const [VirtualTextureLayer()],
    );
    addTearDown(wall.dispose);
    wall.bind(material.parameters, name: 'wall', samplers: {'wall_color': 0});

    final scene = Scene();
    addTearDown(scene.dispose);
    scene
      ..virtualTextureFeedback.pixelSpacing = 4
      ..add(Node(mesh: Mesh(CuboidGeometry(vm.Vector3(4, 4, 0.1)), material)));
    final blocker = Node(
      mesh: Mesh(CuboidGeometry(vm.Vector3(4, 4, 0.1)), UnlitMaterial()),
      localTransform: vm.Matrix4.translationValues(0, 0, -1),
    )..visible = false;
    scene.add(blocker);
    final camera = PerspectiveCamera(
      position: vm.Vector3(0, 0, -3),
      target: vm.Vector3.zero(),
    );
    // Draws until [done]. The scene holds its frames while the GPU is behind,
    // and readbacks land in their own time.
    Future<void> drawUntil(bool Function() done) async {
      final clock = Stopwatch()..start();
      while (!done() && clock.elapsed < const Duration(seconds: 20)) {
        final recorder = ui.PictureRecorder();
        scene.render(
          camera,
          ui.Canvas(recorder),
          viewport: const ui.Rect.fromLTWH(0, 0, 128, 128),
        );
        final picture = recorder.endRecording();
        (await picture.toImage(128, 128)).dispose();
        picture.dispose();
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      expect(done(), isTrue);
    }

    await drawUntil(() => wall.pool.requestedCount > 5 && wall.isSettled);

    // Behind another object nothing is asked for.
    blocker.visible = true;
    await drawUntil(() => wall.pool.requestedCount == 1);
    scene.virtualTextureFeedback.occlusion = false;
    await drawUntil(() => wall.pool.requestedCount > 5);
  }, skip: skip);
}
