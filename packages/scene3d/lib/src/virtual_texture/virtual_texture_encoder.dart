// Cuts images into the pages of a streamed virtual texture. Pure Dart, run by
// the build hook.

import 'dart:typed_data';

import 'package:scene3d/src/texture/block/universal_block.dart';
import 'package:scene3d/src/texture/mipmap.dart';
import 'package:scene3d/src/texture/supercompress/lz.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_chunks.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// Cuts RGBA8 [layers] of [width] by [height] texels into the files a
/// `ChunkedVirtualTextureSource` reads, and hands each to [write] by name.
///
/// [contents] says what each layer holds, which decides how it is averaged.
/// With [repeat] the borders at one edge hold the texels of the opposite one,
/// for an image that tiles.
///
/// The build hook's `buildVirtualTextures` calls this for an app's assets. Call
/// it yourself to put the files on a server.
void encodeVirtualTexture(
  List<Uint8List> layers, {
  required int width,
  required int height,
  required List<TextureContent> contents,
  required void Function(String name, Uint8List bytes) write,
  int pageSize = 128,
  int borderSize = 4,
  bool repeat = false,
}) {
  if (layers.isEmpty || layers.length != contents.length) {
    throw ArgumentError.value(
      contents.length,
      'contents',
      'must have one entry for each of the ${layers.length} layers',
    );
  }
  if (width < 1 || height < 1) {
    throw ArgumentError('An image of $width by $height has no texels');
  }
  for (final layer in layers) {
    if (layer.length != width * height * 4) {
      throw ArgumentError.value(
        layer.length,
        'layers',
        'must have 4 bytes for each of the $width by $height texels',
      );
    }
  }
  if (pageSize < 16) throw RangeError.range(pageSize, 16, null, 'pageSize');
  if (borderSize < 1) throw RangeError.range(borderSize, 1, null, 'borderSize');
  if ((pageSize + 2 * borderSize) % kBlockDim != 0) {
    throw ArgumentError(
      'A page with its borders must be a multiple of $kBlockDim texels a side, '
      'got ${pageSize + 2 * borderSize}',
    );
  }
  final image = VirtualTextureImage(
    width: width,
    height: height,
    pageSize: pageSize,
    borderSize: borderSize,
    hasAlpha: [for (final layer in layers) _hasAlpha(layer)],
  );
  if (image.levelCount > VirtualTextureLayout.maxLevels) {
    throw ArgumentError(
      'An image of $width by $height is too large for pages of $pageSize, at '
      'most ${pageSize << (VirtualTextureLayout.maxLevels - 1)} a side',
    );
  }
  final divisor = 1 << (image.levelCount - 1);
  if (repeat && (width % divisor != 0 || height % divisor != 0)) {
    throw ArgumentError(
      'A repeating image must be a multiple of $divisor texels a side, so that '
      'every level repeats too, got $width by $height',
    );
  }

  var levels = [for (final layer in layers) MipLevel(width, height, layer)];
  final packed = <VirtualTexturePage, List<Uint8List>>{};
  for (var level = 0; level < image.levelCount; level++) {
    List<Uint8List> pack(VirtualTexturePage page) => [
      for (final layer in levels)
        lzCompress(
          encodeUniversalBlocks(
            _cutPage(layer, page, image, repeat: repeat),
            image.paddedPageSize,
            image.paddedPageSize,
          ),
        ),
    ];
    final chunks = image.chunksOf(level);
    if (chunks.isEmpty) {
      for (var y = 0; y < image.rows(level); y++) {
        for (var x = 0; x < image.columns(level); x++) {
          final page = VirtualTexturePage(level, x, y);
          packed[page] = pack(page);
        }
      }
    } else {
      for (final name in chunks) {
        write(
          name,
          writeVirtualTextureChunk([
            for (final page in image.pagesOf(name)) pack(page),
          ]),
        );
      }
    }
    if (level < image.levelCount - 1) {
      levels = [
        for (final (index, layer) in levels.indexed)
          halveRoundingUp(layer, contents[index]),
      ];
    }
  }
  write(
    kVirtualTextureIndexName,
    writeVirtualTextureChunk([
      for (final page in image.pagesOf(kVirtualTextureIndexName)) packed[page]!,
    ], image: image),
  );
}

bool _hasAlpha(Uint8List pixels) {
  for (var i = 3; i < pixels.length; i += 4) {
    if (pixels[i] != 255) return true;
  }
  return false;
}

/// The texels of [page] and its border. Past the image's edge they repeat its
/// last ones, or with [repeat] start over.
Uint8List _cutPage(
  MipLevel source,
  VirtualTexturePage page,
  VirtualTextureImage image, {
  required bool repeat,
}) {
  final side = image.paddedPageSize;
  final from = Uint32List.sublistView(source.pixels);
  final to = Uint32List(side * side);
  int inside(int texel, int size) =>
      repeat ? texel % size : texel.clamp(0, size - 1);
  final left = page.x * image.pageSize - image.borderSize;
  final top = page.y * image.pageSize - image.borderSize;
  final columns = Int32List(side);
  for (var x = 0; x < side; x++) {
    columns[x] = inside(left + x, source.width);
  }
  for (var y = 0; y < side; y++) {
    final row = inside(top + y, source.height) * source.width;
    for (var x = 0; x < side; x++) {
      to[y * side + x] = from[row + columns[x]];
    }
  }
  return Uint8List.sublistView(to);
}
