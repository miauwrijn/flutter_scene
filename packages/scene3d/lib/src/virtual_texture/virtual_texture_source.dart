import 'dart:async';
import 'dart:collection';
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';

import 'package:scene3d/src/texture/block/universal_block.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_chunks.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// Where a `StreamedVirtualTexture` gets its pages.
///
/// Extend it to stream from a tile server or to decode pages from another
/// format. `loadVirtualTexture` and [ChunkedVirtualTextureSource] read the files
/// the `buildVirtualTextures` build hook writes.
/// {@category Rendering}
abstract class VirtualTextureSource {
  const VirtualTextureSource();

  /// The size of the whole image in texels.
  int get width;
  int get height;

  /// The texels a side of a page, and the ones around it that filtering may
  /// reach into.
  int get pageSize => 128;
  int get borderSize => 4;

  /// How many images of this size a page has a piece of, such as a color and a
  /// normal map.
  int get layerCount => 1;

  /// The RGBA8 texels of each layer of [page], its border included.
  ///
  /// Level 0 has the image's own texels and each level after it half as many a
  /// side. Texels past the image's edge should repeat its last ones. Called for
  /// several pages at once, coarse ones first. An error is reported and the page
  /// asked for again later.
  Future<List<Uint8List>> loadPage(VirtualTexturePage page);

  /// Called when the texture reading this is disposed.
  void dispose() {}
}

/// Reads an image cut into files by the `buildVirtualTextures` build hook or by
/// `encodeVirtualTexture`.
///
/// Give it a way to load a file by name, for files that are not assets:
///
/// ```dart
/// final source = await ChunkedVirtualTextureSource.open(
///   (name) => download('https://example.com/moon/$name'),
/// );
/// final moon = StreamedVirtualTexture(source);
/// ```
/// {@category Rendering}
class ChunkedVirtualTextureSource extends VirtualTextureSource {
  ChunkedVirtualTextureSource._(this._load, this._index, this.cacheBytes);

  /// Loads the index file, which has the coarsest pages too. Throws what [load]
  /// throws.
  ///
  /// A file holds many neighboring pages, so the ones read last are kept, up to
  /// [cacheBytes].
  static Future<ChunkedVirtualTextureSource> open(
    Future<Uint8List> Function(String name) load, {
    int cacheBytes = 32 << 20,
  }) async => ChunkedVirtualTextureSource._(
    load,
    VirtualTextureChunk.parse(await load(kVirtualTextureIndexName)),
    cacheBytes,
  );

  final Future<Uint8List> Function(String name) _load;
  final VirtualTextureChunk _index;

  /// How many bytes of files to keep in memory, besides the index.
  int cacheBytes;

  // Least recently used first.
  final LinkedHashMap<String, VirtualTextureChunk> _chunks = LinkedHashMap();
  final Map<String, Future<VirtualTextureChunk>> _loading = {};
  int _cachedBytes = 0;

  /// What the image was cut into.
  @internal
  VirtualTextureImage get image => _index.image;

  @override
  int get width => image.width;

  @override
  int get height => image.height;

  @override
  int get pageSize => image.pageSize;

  @override
  int get borderSize => image.borderSize;

  @override
  int get layerCount => image.layerCount;

  /// Each layer of [page] as stored.
  @internal
  Future<List<Uint8List>> loadPacked(VirtualTexturePage page) async {
    final name = image.chunkOf(page);
    if (name == kVirtualTextureIndexName) return _index.page(page);
    final cached = _chunks.remove(name);
    if (cached != null) {
      _chunks[name] = cached;
      return cached.page(page);
    }
    return (await (_loading[name] ??= _loadChunk(name))).page(page);
  }

  Future<VirtualTextureChunk> _loadChunk(String name) async {
    try {
      final chunk = VirtualTextureChunk.parse(
        await _load(name),
        name: name,
        image: image,
      );
      _chunks[name] = chunk;
      _cachedBytes += chunk.lengthInBytes;
      while (_cachedBytes > cacheBytes && _chunks.isNotEmpty) {
        _cachedBytes -= _chunks.remove(_chunks.keys.first)!.lengthInBytes;
      }
      return chunk;
    } finally {
      // Not awaited: this is the future being completed.
      unawaited(_loading.remove(name));
    }
  }

  @override
  Future<List<Uint8List>> loadPage(VirtualTexturePage page) async => [
    for (final packed in await loadPacked(page))
      decodeUniversalBlocksToRgba8(
        unpackVirtualTexturePage(packed, image.pageBytes),
        image.paddedPageSize,
        image.paddedPageSize,
      ),
  ];

  @override
  void dispose() {
    _chunks.clear();
    _cachedBytes = 0;
  }
}
