// The files a streamed virtual texture is cut into. Pure Dart, shared by the
// build hook that writes them and the runtime that reads them.
//
// `index` holds the image's description and the coarsest pages. The others hold
// a square of pages of one level each, `<level>_<x>_<y>` counting squares.
// Files of many pages keep a large image to hundreds of files rather than tens
// of thousands, and need nothing of a server but plain downloads.

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/texture/block/universal_block.dart';
import 'package:scene3d/src/texture/supercompress/lz.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// The file with the description and the coarsest pages.
const String kVirtualTextureIndexName = 'index';

/// Pages a side of a chunk.
const int kVirtualTextureChunkPages = 8;

/// The levels of at most this many pages a side come with the index.
const int kVirtualTextureIndexPages = 4;

const int _magic = 0x54565346; // FSVT
const int _version = 1;

/// Thrown for a file that is not a chunk of a virtual texture, or of a newer
/// format.
class VirtualTextureFormatException implements Exception {
  const VirtualTextureFormatException(this.message);

  final String message;

  @override
  String toString() => 'VirtualTextureFormatException: $message';
}

/// What an image was cut into.
class VirtualTextureImage {
  VirtualTextureImage({
    required this.width,
    required this.height,
    required this.pageSize,
    required this.borderSize,
    required this.hasAlpha,
  }) : levelCount = levelCountFor(width, height, pageSize);

  /// The levels down to one page over an image of [width] by [height].
  static int levelCountFor(int width, int height, int pageSize) {
    var count = 1;
    while (pageSize << (count - 1) < math.max(width, height)) {
      count++;
    }
    return count;
  }

  final int width;
  final int height;
  final int pageSize;
  final int borderSize;
  final int levelCount;

  /// For each layer, whether it has transparent texels.
  final List<bool> hasAlpha;

  int get layerCount => hasAlpha.length;

  int get paddedPageSize => pageSize + 2 * borderSize;

  /// The bytes of one layer of a page, in the engine's 4x4 blocks.
  int get pageBytes {
    final blocks = (paddedPageSize + kBlockDim - 1) ~/ kBlockDim;
    return blocks * blocks * kBlockBytes;
  }

  int _pagesAcross(int texels, int level) {
    final size = (texels + (1 << level) - 1) >> level;
    return (size + pageSize - 1) ~/ pageSize;
  }

  /// How many pages of [level] the image reaches into, across and down.
  int columns(int level) => _pagesAcross(width, level);
  int rows(int level) => _pagesAcross(height, level);

  bool contains(VirtualTexturePage page) =>
      page.level >= 0 &&
      page.level < levelCount &&
      page.x >= 0 &&
      page.y >= 0 &&
      page.x < columns(page.level) &&
      page.y < rows(page.level);

  bool _isInIndex(int level) =>
      1 << (levelCount - 1 - level) <= kVirtualTextureIndexPages;

  /// The file [page] is in.
  String chunkOf(VirtualTexturePage page) => _isInIndex(page.level)
      ? kVirtualTextureIndexName
      : '${page.level}_${page.x ~/ kVirtualTextureChunkPages}_'
            '${page.y ~/ kVirtualTextureChunkPages}';

  /// The pages of the file [name], in the order they are stored.
  List<VirtualTexturePage> pagesOf(String name) {
    if (name == kVirtualTextureIndexName) {
      return [
        for (var level = levelCount - 1; level >= 0; level--)
          if (_isInIndex(level))
            for (var y = 0; y < rows(level); y++)
              for (var x = 0; x < columns(level); x++)
                VirtualTexturePage(level, x, y),
      ];
    }
    final [level, chunkX, chunkY] = name.split('_').map(int.parse).toList();
    const side = kVirtualTextureChunkPages;
    return [
      for (
        var y = chunkY * side;
        y < math.min((chunkY + 1) * side, rows(level));
        y++
      )
        for (
          var x = chunkX * side;
          x < math.min((chunkX + 1) * side, columns(level));
          x++
        )
          VirtualTexturePage(level, x, y),
    ];
  }

  /// The files of [level] besides the index.
  Iterable<String> chunksOf(int level) sync* {
    if (_isInIndex(level)) return;
    const side = kVirtualTextureChunkPages;
    for (var y = 0; y * side < rows(level); y++) {
      for (var x = 0; x * side < columns(level); x++) {
        yield '${level}_${x}_$y';
      }
    }
  }
}

/// Packs the [pages] of one file, each a list of its layers' compressed blocks.
/// The index passes the [image] it describes.
Uint8List writeVirtualTextureChunk(
  List<List<Uint8List>> pages, {
  VirtualTextureImage? image,
}) {
  final parts = [for (final page in pages) ...page];
  final header = image == null
      ? Uint8List(0)
      : utf8.encode(
          jsonEncode({
            'width': image.width,
            'height': image.height,
            'pageSize': image.pageSize,
            'borderSize': image.borderSize,
            'alpha': image.hasAlpha,
          }),
        );
  final words = ByteData(16 + parts.length * 4)
    ..setUint32(0, _magic, Endian.little)
    ..setUint32(4, _version, Endian.little)
    ..setUint32(8, header.length, Endian.little)
    ..setUint32(12, parts.length, Endian.little);
  for (final (index, part) in parts.indexed) {
    words.setUint32(16 + index * 4, part.length, Endian.little);
  }
  final out = BytesBuilder(copy: false)
    ..add(words.buffer.asUint8List())
    ..add(header);
  parts.forEach(out.add);
  return out.takeBytes();
}

/// One file read back.
class VirtualTextureChunk {
  VirtualTextureChunk._(this.image, this._bytes, this._parts);

  /// Reads the index, or another file of [image].
  factory VirtualTextureChunk.parse(
    Uint8List bytes, {
    String name = kVirtualTextureIndexName,
    VirtualTextureImage? image,
  }) {
    if (bytes.length < 16) {
      throw VirtualTextureFormatException('$name is cut short');
    }
    final words = ByteData.sublistView(bytes);
    if (words.getUint32(0, Endian.little) != _magic) {
      throw VirtualTextureFormatException('$name is not a virtual texture');
    }
    final version = words.getUint32(4, Endian.little);
    if (version != _version) {
      throw VirtualTextureFormatException(
        '$name has format $version, and this build reads $_version',
      );
    }
    final headerLength = words.getUint32(8, Endian.little);
    final partCount = words.getUint32(12, Endian.little);
    var offset = 16 + partCount * 4;
    if (offset + headerLength > bytes.length) {
      throw VirtualTextureFormatException('$name is cut short');
    }
    if (image == null && headerLength == 0) {
      throw VirtualTextureFormatException('$name has no description');
    }
    final described = image ?? _readHeader(bytes, offset, headerLength, name);
    offset += headerLength;
    final pages = described.pagesOf(name);
    if (pages.length * described.layerCount != partCount) {
      throw VirtualTextureFormatException(
        '$name does not hold the pages it should',
      );
    }
    final parts = <VirtualTexturePage, List<(int, int)>>{};
    var part = 0;
    for (final page in pages) {
      final layers = <(int, int)>[];
      for (var layer = 0; layer < described.layerCount; layer++) {
        final length = words.getUint32(16 + part++ * 4, Endian.little);
        layers.add((offset, offset += length));
      }
      parts[page] = layers;
    }
    if (offset > bytes.length) {
      throw VirtualTextureFormatException('$name is cut short');
    }
    return VirtualTextureChunk._(described, bytes, parts);
  }

  static VirtualTextureImage _readHeader(
    Uint8List bytes,
    int offset,
    int length,
    String name,
  ) {
    if (jsonDecode(
          utf8.decode(Uint8List.sublistView(bytes, offset, offset + length)),
        )
        case {
          'width': final int width,
          'height': final int height,
          'pageSize': final int pageSize,
          'borderSize': final int borderSize,
          'alpha': final List<Object?> alpha,
        }) {
      return VirtualTextureImage(
        width: width,
        height: height,
        pageSize: pageSize,
        borderSize: borderSize,
        hasAlpha: alpha.cast<bool>(),
      );
    }
    throw VirtualTextureFormatException('$name has no description');
  }

  final VirtualTextureImage image;
  final Uint8List _bytes;
  final Map<VirtualTexturePage, List<(int, int)>> _parts;

  int get lengthInBytes => _bytes.length;

  /// Each layer of [page], still compressed. Undo it with
  /// [unpackVirtualTexturePage].
  List<Uint8List> page(VirtualTexturePage page) => [
    for (final (start, end) in _parts[page]!)
      Uint8List.sublistView(_bytes, start, end),
  ];
}

/// The 4x4 blocks of one layer of a page of [blockBytes].
Uint8List unpackVirtualTexturePage(Uint8List packed, int blockBytes) =>
    lzDecompress(packed, blockBytes);
