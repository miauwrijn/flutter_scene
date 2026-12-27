// Cutting an image into the pages of a streamed virtual texture, and loading
// them back. The parts that need no GPU.
@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:data_assets/data_assets.dart';
import 'package:flutter_scene/build_hooks.dart';
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks/hooks.dart';
import 'package:image/image.dart' as img;
import 'package:scene3d/src/virtual_texture/virtual_texture_chunks.dart';
import 'package:scene_core/src/generated_assets/generated_assets.dart';

/// Red counts across in steps of 8 texels, green down, and blue is 200.
Uint8List _ramp(int width, int height) => Uint8List.fromList([
  for (var y = 0; y < height; y++)
    for (var x = 0; x < width; x++) ...[x ~/ 8 % 256, y ~/ 8 % 256, 200, 255],
]);

Map<String, Uint8List> _encode(
  int width,
  int height, {
  bool repeat = false,
  Uint8List? pixels,
}) {
  final files = <String, Uint8List>{};
  encodeVirtualTexture(
    [pixels ?? _ramp(width, height)],
    width: width,
    height: height,
    contents: const [TextureContent.data],
    pageSize: 16,
    repeat: repeat,
    write: (name, bytes) => files[name] = bytes,
  );
  return files;
}

BuildInput _buildInput({
  required Uri packageRoot,
  required bool buildDataAssets,
}) {
  final builder = BuildInputBuilder()
    ..setupShared(
      packageRoot: packageRoot,
      packageName: 'example_app',
      outputDirectoryShared: packageRoot.resolve('.dart_tool/hook/'),
      outputFile: packageRoot.resolve('.dart_tool/hook/output.json'),
    )
    ..setupBuildInput();
  builder.config.setupBuild(linkingEnabled: false);
  if (buildDataAssets) {
    DataAssetsExtension().setupBuildInput(builder);
  }
  return builder.build();
}

void main() {
  test('every page has the texels of its place in the image', () async {
    const width = 300, height = 200;
    final files = _encode(width, height);
    final loaded = <String>[];
    final source = await ChunkedVirtualTextureSource.open((name) async {
      loaded.add(name);
      return files[name]!;
    });
    expect((source.width, source.height), (width, height));
    // 32 pages of 16 a side hold 300 texels, and each level halves that.
    final image = source.image;
    expect(image.levelCount, 6);
    expect((image.columns(0), image.rows(0)), (19, 13));
    expect((image.columns(5), image.rows(5)), (1, 1));

    for (final page in const [
      VirtualTexturePage(0, 0, 0),
      VirtualTexturePage(0, 18, 12),
      VirtualTexturePage(1, 4, 3),
      VirtualTexturePage(3, 1, 1),
      VirtualTexturePage(5, 0, 0),
    ]) {
      final [pixels] = await source.loadPage(page);
      expect(pixels, hasLength(24 * 24 * 4));
      final scale = 1 << page.level;
      for (final (x, y) in const [(0, 0), (12, 12), (23, 5), (23, 23)]) {
        final at = (y * 24 + x) * 4;
        double at0(int page, int texel, int size) =>
            ((page * 16 + texel - 4 + 0.5) * scale).clamp(0.5, size - 0.5) / 8 -
            0.5;
        final reason = '$page at ($x, $y)';
        expect(
          pixels[at],
          closeTo(at0(page.x, x, width), 1.5 + scale / 8),
          reason: reason,
        );
        expect(
          pixels[at + 1],
          closeTo(at0(page.y, y, height), 1.5 + scale / 8),
          reason: reason,
        );
        expect(pixels[at + 2], closeTo(200, 2), reason: reason);
        expect(pixels[at + 3], 255);
      }
    }
    // The coarse levels came with the index.
    expect(loaded, ['index', '0_0_0', '0_2_1', '1_0_0']);
    // Everything written is reachable.
    expect(files.keys.toSet(), {
      'index',
      for (var level = 0; level < image.levelCount; level++)
        ...image.chunksOf(level),
    });
  });

  test('a repeating image has the opposite edge in its borders', () async {
    final files = _encode(128, 64, repeat: true);
    final source = await ChunkedVirtualTextureSource.open(
      (name) async => files[name]!,
    );
    final [pixels] = await source.loadPage(const VirtualTexturePage(0, 0, 0));
    // Texel -4 is 124, and row -4 is 60.
    expect(pixels[0], closeTo(15, 1));
    expect(pixels[1], closeTo(7, 1));
    expect(() => _encode(100, 100, repeat: true), throwsArgumentError);
  });

  test(
    'neighboring pages share one download, and the cache is bounded',
    () async {
      final files = _encode(512, 512);
      var downloads = 0;
      final source = await ChunkedVirtualTextureSource.open((name) async {
        downloads++;
        await Future<void>.delayed(Duration.zero);
        return files[name]!;
      });
      downloads = 0;
      Future<void> load(int x, int y) =>
          source.loadPage(VirtualTexturePage(0, x, y));
      await Future.wait([load(0, 0), load(1, 0), load(7, 7)]);
      expect(downloads, 1);
      await load(3, 3);
      expect(downloads, 1);
      source.cacheBytes = 0;
      await load(8, 0);
      await load(8, 0);
      expect(downloads, 3);
    },
  );

  test('refuses files it cannot read', () async {
    final files = _encode(256, 256);
    Future<Object?> open(Uint8List index) => ChunkedVirtualTextureSource.open(
      (name) async => name == 'index' ? index : files[name]!,
    ).then<Object?>((_) => null, onError: (Object error) => error);
    final index = files['index']!;
    expect(await open(index), isNull);
    final wrong = isA<VirtualTextureFormatException>();
    expect(await open(Uint8List(4)), wrong);
    expect(await open(Uint8List(400)), wrong);
    expect(await open(index.sublist(0, index.length - 10)), wrong);
    expect(await open(Uint8List.fromList(index)..[4] = 9), wrong);
    expect(await open(files['0_0_0']!), wrong);
  });

  test('refuses images that do not fit', () {
    void encode({
      int size = 32,
      int page = 16,
      int border = 4,
      int layers = 1,
    }) => encodeVirtualTexture(
      [for (var i = 0; i < layers; i++) Uint8List(size * size * 4)],
      width: size,
      height: size,
      contents: const [TextureContent.color],
      pageSize: page,
      borderSize: border,
      write: (_, _) {},
    );
    encode();
    expect(() => encode(layers: 0), throwsArgumentError);
    expect(() => encode(layers: 2), throwsArgumentError);
    expect(() => encode(border: 3), throwsArgumentError);
    expect(() => encode(border: 0), throwsRangeError);
    expect(() => encode(page: 8), throwsRangeError);
  });

  test('the build hook writes the files once and drops them again', () {
    final temp = Directory.systemTemp.createTempSync('virtual_texture_build_');
    addTearDown(() => temp.deleteSync(recursive: true));
    File.fromUri(temp.uri.resolve('pubspec.yaml')).writeAsStringSync(
      'name: example_app\nflutter:\n  assets:\n    - $generatedAssetsEntry\n',
    );
    void paint(String name, int blue, {int size = 600}) {
      final image = img.Image(width: size, height: size);
      img.fill(image, color: img.ColorRgb8(10, 20, blue));
      File.fromUri(temp.uri.resolve('images/$name.png'))
        ..createSync(recursive: true)
        ..writeAsBytesSync(img.encodePng(image));
    }

    paint('wall', 30);
    paint('wall_normal', 255);
    const wall = VirtualTextureInput(
      name: 'wall',
      layers: {
        'images/wall.png': TextureContent.color,
        'images/wall_normal.png': TextureContent.normal,
      },
      pageSize: 32,
    );
    List<Uri> run(List<VirtualTextureInput> textures) {
      final output = BuildOutputBuilder();
      buildVirtualTextures(
        buildInput: _buildInput(packageRoot: temp.uri, buildDataAssets: false),
        buildOutput: output,
        textures: textures,
      );
      return output.build().dependencies;
    }

    Map<String, DateTime> files() => {
      for (final file in Directory.fromUri(
        temp.uri.resolve(generatedAssetsEntry),
      ).listSync().whereType<File>())
        if (file.path.endsWith('.fsvt')) file.path: file.lastModifiedSync(),
    };
    Set<String> ids() => {
      for (final entry in GeneratedAssetManifest.decode(
        File.fromUri(
          temp.uri.resolve('$generatedAssetsEntry$generatedManifestFileName'),
        ).readAsStringSync(),
      )!.entries)
        entry.id,
    };

    final dependencies = run([wall]);
    expect(dependencies, hasLength(2));
    final written = files();
    // 19 pages of 32 a side at the finest, then 10 and 5, then the index.
    expect(ids(), hasLength(9 + 4 + 1 + 1));
    expect(ids(), contains('wall#index'));
    expect(written, hasLength(ids().length));

    run([wall]);
    expect(files(), written);

    paint('wall', 90, size: 300);
    expect(() => run([wall]), throwsA(isA<Exception>()));
    paint('wall_normal', 250, size: 300);
    run([wall]);
    expect(ids(), hasLength(4 + 1 + 1));

    expect(() => run([wall, wall]), throwsArgumentError);
    run([]);
    expect(ids(), isEmpty);
  });
}
