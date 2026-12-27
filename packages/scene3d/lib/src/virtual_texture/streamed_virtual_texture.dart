import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/assets.dart';
import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/generated_assets/generated_asset_lookup.dart';
import 'package:scene_core/src/generated_assets/generated_assets.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/texture/compressed_texture.dart';
import 'package:scene3d/src/texture/web_time_slicer.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_chunks.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_page_pool.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_source.dart';

/// An image too large for GPU memory, of which only the pages on screen are
/// loaded.
///
/// The build hook cuts the image into pages at every level of detail
/// (`buildVirtualTextures`), and [loadVirtualTexture] opens the result. Any other
/// [VirtualTextureSource] works too, such as one that asks a tile server. See
/// [VirtualTexture] for how pages are picked.
///
/// ```dart
/// final wall = await loadVirtualTexture('wall');
/// wall.bind(
///   material.parameters,
///   name: 'wall',
///   samplers: {'wall_color': 0, 'wall_normal': 1},
/// );
/// ```
///
/// Materials look it up by texture coordinates, 0 to 1 along the image's longer
/// side. Scale those of an image that is not square by [imageExtent].
/// {@category Rendering}
class StreamedVirtualTexture extends VirtualTexture {
  /// Allocates a pool of [poolColumns] by [poolRows] pages. Throws a
  /// [StateError] before `Scene.initializeStaticResources` completes or past
  /// [VirtualTexture.maxTextures], and an [ArgumentError] when the pool is larger
  /// than this GPU allows or the image has too many levels.
  ///
  /// [layers] says how each layer of [source] is filtered, linear by default.
  factory StreamedVirtualTexture(
    VirtualTextureSource source, {
    List<VirtualTextureLayer>? layers,
    int poolColumns = 20,
    int poolRows = 20,
    int pageBudget = 16,
    int maxConcurrentLoads = 32,
    int requestLifetime = 12,
    double lodBias = 0,
    int maxAnisotropy = 4,
    Duration fadeDuration = const Duration(milliseconds: 250),
  }) {
    if (source.width < 1 || source.height < 1) {
      throw ArgumentError.value(source, 'source', 'has no texels');
    }
    if (layers != null && layers.length != source.layerCount) {
      throw ArgumentError.value(
        layers.length,
        'layers',
        'must have one entry for each of the ${source.layerCount} layers',
      );
    }
    final image = source is ChunkedVirtualTextureSource
        ? source.image
        : VirtualTextureImage(
            width: source.width,
            height: source.height,
            pageSize: source.pageSize,
            borderSize: source.borderSize,
            hasAlpha: List.filled(source.layerCount, true),
          );
    final longSide = math.max(image.width, image.height);
    return StreamedVirtualTexture._(
      source,
      image,
      source is ChunkedVirtualTextureSource
          ? [
              for (final hasAlpha in image.hasAlpha)
                BlockRegionTarget(hasAlpha: hasAlpha),
            ]
          : null,
      layout: VirtualTextureLayout(
        extent: (image.pageSize << (image.levelCount - 1)) / longSide,
        // A little over, so rounding cannot add a level.
        finestTexelSize: 1.0001 / longSide,
        pageSize: image.pageSize,
        borderSize: image.borderSize,
        poolColumns: poolColumns,
        poolRows: poolRows,
      ),
      layers:
          layers ??
          [
            for (var i = 0; i < source.layerCount; i++)
              const VirtualTextureLayer(),
          ],
      pageBudget: pageBudget,
      maxConcurrentLoads: maxConcurrentLoads,
      requestLifetime: requestLifetime,
      lodBias: lodBias,
      maxAnisotropy: maxAnisotropy,
      fadeDuration: fadeDuration,
    );
  }

  StreamedVirtualTexture._(
    this.source,
    this._image,
    this._targets, {
    required super.layout,
    required super.layers,
    required super.pageBudget,
    required int maxConcurrentLoads,
    required super.requestLifetime,
    required super.lodBias,
    required super.maxAnisotropy,
    required super.fadeDuration,
  }) : super(
         atlasFormats: [
           for (var i = 0; i < layers.length; i++)
             _targets?[i].format ?? gpu.PixelFormat.r8g8b8a8UNormInt,
         ],
         origin: Vector2.zero(),
         isRendered: false,
       ) {
    this.maxConcurrentLoads = maxConcurrentLoads;
  }

  /// Where the pages come from. Disposed along with this.
  final VirtualTextureSource source;

  final VirtualTextureImage _image;

  // What each layer's stored blocks are turned into, or null for a source that
  // gives texels.
  final List<BlockRegionTarget>? _targets;

  /// How many pages may be on their way at once. Pages of one file share its
  /// download. Fewer reacts sooner when the camera turns away on a slow
  /// connection.
  int get maxConcurrentLoads => _maxConcurrentLoads;
  int _maxConcurrentLoads = 1;
  set maxConcurrentLoads(int value) {
    if (value < 1) throw RangeError.range(value, 1, null, 'maxConcurrentLoads');
    _maxConcurrentLoads = value;
  }

  /// How long to wait before asking again for a page that failed to load.
  Duration retryDelay = const Duration(seconds: 2);

  /// Called when a page fails to load. Prints the error by default.
  void Function(VirtualTexturePage page, Object error, StackTrace stackTrace)
  onLoadError = (page, error, stackTrace) =>
      debugPrint('Could not load $page of a virtual texture: $error');

  /// The size of the image in texture coordinates, 1 for its longer side.
  /// Multiply a mesh's 0 to 1 coordinates by it before the lookup.
  Vector2 get imageExtent {
    final longSide = math.max(_image.width, _image.height);
    return Vector2(_image.width / longSide, _image.height / longSide);
  }

  final Map<VirtualTexturePage, _PageLoad> _loads = {};
  Set<VirtualTexturePage> _wanted = const {};
  final Stopwatch _clock = Stopwatch()..start();
  bool _isDecoding = false;
  int _missingCount = 0;

  // Enough to make starting an isolate worth it, and on the web, where the
  // frame waits for it, a small share of the frame.
  static const int _decodeBatch = kIsWeb ? 2 : 16;

  /// How many of the pages asked for are not loaded yet.
  int get missingCount => _missingCount;

  @override
  bool get isSettled => super.isSettled && _missingCount == 0;

  @override
  bool hasPage(VirtualTexturePage page) => _image.contains(page);

  @override
  Set<VirtualTexturePage> preparePages(Set<VirtualTexturePage> requested) {
    _wanted = requested;
    _loads.removeWhere(
      (page, load) => !load.isOnItsWay && !requested.contains(page),
    );
    final available = <VirtualTexturePage>{};
    final missing = <VirtualTexturePage>[];
    for (final page in requested) {
      final load = _loads[page];
      if (pool.isResident(page)) {
        available.add(page);
      } else if (load?.layers != null) {
        // It fades in from the page over it, so it waits for one on its way.
        if (!_isLoading(page.parent)) available.add(page);
      } else if (load == null || load.shouldRetry(_clock.elapsed)) {
        missing.add(page);
      }
    }
    _missingCount = requested.length - available.length;
    var free =
        _maxConcurrentLoads - _loads.values.where((l) => l.isOnItsWay).length;
    if (free > 0 && missing.isNotEmpty) {
      // Coarse first, since a coarse page stands in for every finer one.
      missing.sort((a, b) => b.level.compareTo(a.level));
      for (final page in missing) {
        if (free-- == 0) break;
        final load = _loads[page] = _PageLoad();
        unawaited(_load(page, load));
      }
    }
    return available;
  }

  bool _isLoading(VirtualTexturePage page) =>
      !pool.isResident(page) && (_loads[page]?.isOnItsWay ?? false);

  Future<void> _load(VirtualTexturePage page, _PageLoad load) async {
    final source = this.source;
    try {
      if (source is ChunkedVirtualTextureSource) {
        load.packed = await source.loadPacked(page);
        if (!isDisposed) unawaited(_decode());
      } else {
        final layers = await source.loadPage(page);
        final bytes = _image.paddedPageSize * _image.paddedPageSize * 4;
        if (layers.length != _image.layerCount ||
            layers.any((layer) => layer.length != bytes)) {
          throw StateError(
            'expected ${_image.layerCount} layers of $bytes bytes',
          );
        }
        load.layers = layers;
      }
    } catch (error, stackTrace) {
      _fail(page, load, error, stackTrace);
    }
  }

  void _fail(
    VirtualTexturePage page,
    _PageLoad load,
    Object error,
    StackTrace stackTrace,
  ) {
    load
      ..packed = null
      ..retryAt = _clock.elapsed + retryDelay;
    if (!isDisposed) onLoadError(page, error, stackTrace);
  }

  // Turns what has arrived into texels or blocks, off the main thread where
  // there are isolates.
  Future<void> _decode() async {
    if (_isDecoding) return;
    _isDecoding = true;
    try {
      while (!isDisposed) {
        final batch = <(VirtualTexturePage, _PageLoad)>[];
        for (final MapEntry(key: page, value: load)
            in _loads.entries.toList()) {
          if (load.packed == null) continue;
          if (!_wanted.contains(page)) {
            _loads.remove(page);
          } else if (batch.length < _decodeBatch) {
            batch.add((page, load));
          }
        }
        if (batch.isEmpty) return;
        try {
          final decoded = await computeOrSlice(_decodePages, (
            // Copies, since sending a view sends the whole file it is in.
            pages: [
              for (final (_, load) in batch)
                [for (final layer in load.packed!) Uint8List.fromList(layer)],
            ],
            targets: _targets!,
            blockBytes: _image.pageBytes,
            side: _image.paddedPageSize,
          ));
          for (final (index, (_, load)) in batch.indexed) {
            load
              ..packed = null
              ..layers = decoded[index];
          }
        } catch (error, stackTrace) {
          for (final (page, load) in batch) {
            _fail(page, load, error, stackTrace);
          }
        }
      }
    } finally {
      _isDecoding = false;
    }
  }

  static List<List<Uint8List>> _decodePages(
    ({
      List<List<Uint8List>> pages,
      List<BlockRegionTarget> targets,
      int blockBytes,
      int side,
    })
    job,
  ) => [
    for (final layers in job.pages)
      [
        for (final (index, packed) in layers.indexed)
          job.targets[index].convert(
            unpackVirtualTexturePage(packed, job.blockBytes),
            job.side,
            job.side,
          ),
      ],
  ];

  @override
  void fillPages(List<VirtualTexturePoolEntry> entries) {
    // Copies start where every format and backend allows.
    int aligned(int bytes) => (bytes + 255) & ~255;
    final pages = [for (final entry in entries) _loads.remove(entry.page)!];
    final staging = Uint8List(
      pages.fold(
        0,
        (sum, load) =>
            load.layers!.fold(sum, (sum, layer) => sum + aligned(layer.length)),
      ),
    );
    final copies = <(int, int, gpu.TextureRegion)>[];
    var offset = 0;
    for (final (index, entry) in entries.indexed) {
      for (final (layer, bytes) in pages[index].layers!.indexed) {
        staging.setAll(offset, bytes);
        copies.add((
          offset,
          bytes.length,
          gpu.TextureRegion(
            layerTexture(layer),
            x: entry.column * layout.paddedPageSize,
            y: entry.row * layout.paddedPageSize,
            width: layout.paddedPageSize,
            height: layout.paddedPageSize,
          ),
        ));
        offset += aligned(bytes.length);
      }
    }
    final buffer = gpu.gpuContext.createDeviceBufferWithCopy(
      ByteData.sublistView(staging),
    );
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    for (final (start, length, region) in copies) {
      commandBuffer.copyBufferToTexture(
        gpu.BufferView(buffer, offsetInBytes: start, lengthInBytes: length),
        region,
      );
    }
    rendererSubmissions.submit(commandBuffer);
  }

  @override
  void dispose() {
    if (isDisposed) return;
    super.dispose();
    _loads.clear();
    source.dispose();
  }
}

/// A page between being asked for and going into the pool.
class _PageLoad {
  /// The stored bytes, waiting to be decoded.
  List<Uint8List>? packed;

  /// What to upload, once it is there.
  List<Uint8List>? layers;

  /// When to ask again, after an error.
  Duration? retryAt;

  bool get isOnItsWay => layers == null && retryAt == null;

  bool shouldRetry(Duration now) => switch (retryAt) {
    final at? => now >= at,
    null => false,
  };
}

/// Opens an image the `buildVirtualTextures` build hook cut into pages, by the
/// name it was given there.
///
/// The pages load from [bundle] (the app's assets by default) as they come into
/// view. Dispose the texture when no material reads it anymore. Pass [package]
/// when several packages have one by this name. The other arguments are those of
/// [StreamedVirtualTexture] and [ChunkedVirtualTextureSource.open].
/// {@category Assets and loading}
// TODO(virtual-texture-hot-reload): load the pages again when a hot reload cuts
// a changed image.
Future<StreamedVirtualTexture> loadVirtualTexture(
  String name, {
  String? package,
  AssetSource? bundle,
  List<VirtualTextureLayer>? layers,
  int poolColumns = 20,
  int poolRows = 20,
  int pageBudget = 16,
  int maxConcurrentLoads = 32,
  int cacheBytes = 32 << 20,
  int requestLifetime = 12,
  double lodBias = 0,
  int maxAnisotropy = 4,
  Duration fadeDuration = const Duration(milliseconds: 250),
}) async {
  final prefix = '$name#';
  final packages = <String>{};
  final keys = <String, String>{};
  for (final (:key, :entry) in (await loadGeneratedAssetIndex(
    bundle,
  )).entriesOf(GeneratedAssetFamily.virtualTexture)) {
    if (!entry.id.startsWith(prefix)) continue;
    if (package != null && entry.owner != package) continue;
    packages.add(entry.owner);
    keys.putIfAbsent(entry.id.substring(prefix.length), () => key);
  }
  if (packages.isEmpty) {
    throw StateError(
      'No virtual texture named "$name" was found. Make sure '
      'buildVirtualTextures lists it. '
      '${generatedAssetFixHint('virtual textures')}',
    );
  }
  if (packages.length > 1) {
    throw StateError(
      'Multiple virtual textures named "$name" were found in packages: '
      '${packages.join(', ')}. Pass package to disambiguate.',
    );
  }
  final assets = bundle ?? defaultAssetSource;
  final source = await ChunkedVirtualTextureSource.open((chunk) async {
    final key = keys[chunk];
    if (key == null) throw AssetNotFoundException('$name#$chunk');
    final data = await assets.load(key);
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }, cacheBytes: cacheBytes);
  return StreamedVirtualTexture(
    source,
    layers: layers,
    poolColumns: poolColumns,
    poolRows: poolRows,
    pageBudget: pageBudget,
    maxConcurrentLoads: maxConcurrentLoads,
    requestLifetime: requestLifetime,
    lodBias: lodBias,
    maxAnisotropy: maxAnisotropy,
    fadeDuration: fadeDuration,
  );
}
