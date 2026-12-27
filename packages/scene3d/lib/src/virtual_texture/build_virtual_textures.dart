import 'dart:io';
import 'dart:typed_data';

import 'package:hooks/hooks.dart';
import 'package:image/image.dart' as img;

import 'package:scene_core/src/generated_assets/generated_assets.dart';

import '../generated_assets/generated_tree.dart';
import '../importer/build_cache.dart';
import 'virtual_texture_encoder.dart';
import 'virtual_texture_input.dart';

export 'virtual_texture_encoder.dart' show encodeVirtualTexture;
export 'virtual_texture_input.dart' show VirtualTextureInput;

const String _extension = '.fsvt';

/// Cuts large images into pages an app streams with `loadVirtualTexture`.
///
/// Every level of detail is cut, and the files go into the app's
/// `flutter_scene_generated/` directory. An image is read whole here, which takes
/// 4 bytes of memory for each of its texels, and cut again only when it changes.
///
/// Call this from a consuming app's `hook/build.dart`:
///
/// ```dart
/// import 'package:hooks/hooks.dart';
/// import 'package:flutter_scene/build_hooks.dart';
///
/// void main(List<String> args) {
///   build(args, (config, output) async {
///     buildVirtualTextures(
///       buildInput: config,
///       buildOutput: output,
///       textures: [
///         VirtualTextureInput(
///           name: 'wall',
///           layers: {
///             'images/wall.png': TextureContent.color,
///             'images/wall_normal.png': TextureContent.normal,
///           },
///         ),
///       ],
///     );
///   });
/// }
/// ```
///
/// Keep the source images out of the directories the pubspec lists as assets, or
/// they ship too.
// TODO(virtual-texture-data-assets): register the files as data assets when
// asked to, as buildTextures does.
void buildVirtualTextures({
  required BuildInput buildInput,
  required BuildOutputBuilder buildOutput,
  required List<VirtualTextureInput> textures,
}) {
  final names = <String>{};
  for (final texture in textures) {
    if (texture.name.isEmpty || texture.name.contains('#')) {
      throw ArgumentError.value(
        texture.name,
        'name',
        'must not be empty or contain #',
      );
    }
    if (!names.add(texture.name)) {
      throw ArgumentError.value(texture.name, 'name', 'is used twice');
    }
    if (texture.layers.isEmpty) {
      throw ArgumentError('${texture.name} lists no layers');
    }
  }
  final options = HookOptions.of(buildInput);
  final packageRoot = buildInput.packageRoot;
  final tree = GeneratedAssetTree.open(
    packageRoot,
    buildInput.packageName,
    options: options,
  );
  const family = GeneratedAssetFamily.virtualTexture;
  if (textures.isNotEmpty || tree.hasFamily(family)) tree.requireAssetEntry();

  for (final texture in textures) {
    final sources = [
      for (final path in texture.layers.keys)
        File(packageRoot.resolve(path).toFilePath()),
    ];
    for (final (index, source) in sources.indexed) {
      if (source.existsSync()) continue;
      throw Exception(
        'Virtual texture source not found: '
        '${texture.layers.keys.elementAt(index)} (resolved to ${source.path})',
      );
    }
    final stamp = [
      'rev=$buildCacheRevision gen=${virtualTextureGeneratorFingerprint()}',
      'virtual texture page=${texture.pageSize}+${texture.borderSize}',
      'repeat=${texture.repeat}',
      for (final (index, content) in texture.layers.values.indexed)
        '${content.name}='
            '${sourceFingerprint(sources[index], strict: options.strictHashing)}',
    ].join(' ');
    final prefix = '${texture.name}#';
    final recorded = tree.idsOf(family).where((id) => id.startsWith(prefix));
    Uri uriOf(String id) =>
        tree.fileUri(family, nameId: id, extension: _extension);
    final fresh =
        recorded.isNotEmpty &&
        recorded.every((id) => tree.isFresh(family, id, stamp, [uriOf(id)]));
    if (!fresh) {
      stdout.writeln('flutter_scene: cutting ${texture.name} into pages');
      final stale = recorded.toSet();
      _encode(texture, sources, (name, bytes) {
        final id = '$prefix$name';
        final uri = uriOf(id);
        writeGeneratedBytes(uri, bytes);
        tree.recordFile(
          family: family,
          id: id,
          uri: uri,
          stamp: stamp,
          source: texture.layers.keys.first,
        );
        stale.remove(id);
      });
      for (final id in stale) {
        tree.drop(family, id);
      }
    }
    buildOutput.dependencies.addAll([for (final file in sources) file.uri]);
  }

  // What the hook no longer lists would ship otherwise.
  for (final id in tree.idsOf(family).toList()) {
    if (!names.contains(id.substring(0, id.lastIndexOf('#')))) {
      tree.drop(family, id);
    }
  }
  tree
    ..pruneMissingSources()
    ..save();
}

void _encode(
  VirtualTextureInput texture,
  List<File> sources,
  void Function(String name, Uint8List bytes) write,
) {
  (int, int)? size;
  final layers = <Uint8List>[];
  for (final source in sources) {
    final decoded = img.decodeImage(source.readAsBytesSync());
    if (decoded == null) {
      throw Exception('Could not decode image: ${source.path}');
    }
    size ??= (decoded.width, decoded.height);
    if (size != (decoded.width, decoded.height)) {
      throw Exception(
        'The layers of ${texture.name} must be the same size: ${source.path} '
        'is ${decoded.width}x${decoded.height}, and the first is '
        '${size.$1}x${size.$2}',
      );
    }
    layers.add(
      decoded
          .convert(numChannels: 4, format: img.Format.uint8, alpha: 255)
          .getBytes(order: img.ChannelOrder.rgba),
    );
  }
  encodeVirtualTexture(
    layers,
    width: size!.$1,
    height: size.$2,
    contents: texture.layers.values.toList(),
    pageSize: texture.pageSize,
    borderSize: texture.borderSize,
    repeat: texture.repeat,
    write: write,
  );
}
