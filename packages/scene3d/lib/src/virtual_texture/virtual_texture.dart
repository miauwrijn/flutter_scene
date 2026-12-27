import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/material/material_parameters.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_page_pool.dart';

/// One texture of a [VirtualTexture].
/// {@category Rendering}
@immutable
class VirtualTextureLayer {
  const VirtualTextureLayer({
    this.format = gpu.PixelFormat.r8g8b8a8UNormInt,
    this.filter = gpu.MinMagFilter.linear,
  });

  /// The texel format a [RuntimeVirtualTexture] bakes. It has to be one the GPU
  /// can render to, which on GLES and the web leaves out some float formats. A
  /// `StreamedVirtualTexture` picks its own.
  final gpu.PixelFormat format;

  /// How materials filter the layer. Use [gpu.MinMagFilter.nearest] for values
  /// that do not blend, such as material indices, and read them with
  /// `SampleVirtualTextureNearest`.
  final gpu.MinMagFilter filter;
}

/// A texture too large to keep whole, of which only the pages on screen are in
/// GPU memory.
///
/// The surface is divided into pages at several levels of detail (see
/// [VirtualTextureLayout]). Every frame the GPU writes down which pages the
/// visible pixels want (see `VirtualTextureFeedback`), and the missing ones are
/// filled into a pool of fixed size that drops the least recently used. The cost
/// follows what is on screen, not the size of the surface. Until a page is in,
/// its pixels read a coarser one.
///
/// Any surface can use one, since a texture knows nothing of the world: the
/// material looks it up at world positions for a landscape, or at the mesh's
/// own texture coordinates for a wall or a rock. Several materials can share
/// one, and a material can read several, of either kind:
///
///  * `RuntimeVirtualTexture` computes its pages with a shader.
///  * `StreamedVirtualTexture` loads them from files or a server.
///
/// The material includes `<virtual_texture.glsl>` to read it, described in
/// `doc/materials.md`.
/// {@category Rendering}
abstract class VirtualTexture {
  /// Allocates the pool, one atlas for each of [atlasFormats].
  @internal
  VirtualTexture({
    required this.layout,
    required List<VirtualTextureLayer> layers,
    required List<gpu.PixelFormat> atlasFormats,
    required this.origin,
    required bool isRendered,
    required this.pageBudget,
    required int requestLifetime,
    required double lodBias,
    required int maxAnisotropy,
    required Duration fadeDuration,
  }) : layers = List.unmodifiable(layers),
       pool = VirtualTexturePagePool(layout) {
    if (layers.isEmpty) {
      throw ArgumentError.value(layers, 'layers', 'must not be empty');
    }
    if (!isLayoutSupported(layout)) {
      throw ArgumentError.value(
        layout,
        'layout',
        'larger than the ${gpu.gpuContext.maxTextureSize} texels this GPU '
            'allows a side',
      );
    }
    this.requestLifetime = requestLifetime;
    this.lodBias = lodBias;
    this.maxAnisotropy = maxAnisotropy;
    this.fadeDuration = fadeDuration;
    _id = _claimId(this);
    for (final format in atlasFormats) {
      _atlases.add(
        _createTexture(
          layout.atlasWidth,
          layout.atlasHeight,
          format,
          isRendered: isRendered,
        ),
      );
    }
    final (width, height) = _pageTableSize(layout);
    _pageTable = _createTexture(
      width,
      height,
      gpu.PixelFormat.r8g8b8a8UNormInt,
      isRendered: true,
    );
    _packUniforms();
    // The weak reference lets a texture dropped without [dispose] be collected.
    final weakThis = WeakReference(this);
    _onContextLost = () => weakThis.target?.reset();
    gpu.graphicsContextLost.addListener(_onContextLost);
  }

  /// How many virtual textures can exist at once.
  static const int maxTextures = 255;

  // By id, from 1, since a feedback pixel of 0 asks for nothing.
  static final List<WeakReference<VirtualTexture>?> _byId = List.filled(
    maxTextures + 1,
    null,
  );

  static int _claimId(VirtualTexture texture) {
    for (var id = 1; id <= maxTextures; id++) {
      if (_byId[id]?.target != null) continue;
      _byId[id] = WeakReference(texture);
      return id;
    }
    throw StateError(
      'More than $maxTextures virtual textures. Dispose the ones no '
      'longer used.',
    );
  }

  /// The texture feedback pixels call [id], or null when it is gone.
  @internal
  static VirtualTexture? withId(int id) => _byId[id]?.target;

  /// Whether any material reads a virtual texture.
  @internal
  static bool get anyBound =>
      _byId.any((reference) => reference?.target?._bound.isNotEmpty ?? false);

  /// Updates every texture a material reads.
  @internal
  static void updateBound() {
    for (final reference in _byId) {
      final texture = reference?.target;
      if (texture != null && texture._bound.isNotEmpty) texture.update();
    }
  }

  /// Whether this GPU can make [layout]'s pool, for choosing a smaller one.
  static bool isLayoutSupported(VirtualTextureLayout layout) {
    final (width, height) = _pageTableSize(layout);
    final largest = [
      layout.atlasWidth,
      layout.atlasHeight,
      width,
      height,
    ].reduce(math.max);
    return largest <= gpu.gpuContext.maxTextureSize;
  }

  static gpu.Texture _createTexture(
    int width,
    int height,
    gpu.PixelFormat format, {
    required bool isRendered,
  }) => gpu.gpuContext.createTexture(
    gpu.StorageMode.devicePrivate,
    width,
    height,
    format: format,
    enableRenderTargetUsage: isRendered,
    enableShaderReadUsage: true,
  );

  // The finest level at the left, the others in a column beside it.
  static (int, int) _pageTableSize(VirtualTextureLayout layout) {
    final side = layout.pagesPerSide(0);
    return (side + side ~/ 2, side);
  }

  late final int _id;

  /// The levels, their pages, and the size of the pool.
  final VirtualTextureLayout layout;

  /// The textures a page is made of, which share its place in the pool.
  final List<VirtualTextureLayer> layers;

  /// The covered area's first corner.
  final Vector2 origin;

  /// Which pages are in, for debug views.
  final VirtualTexturePagePool pool;

  /// How many pages an [update] fills in at most, in every layer. Higher
  /// catches up with a fast camera sooner, for more work in those frames. Zero
  /// stops it. The first page is let in whatever the budget.
  int pageBudget;

  /// How many updates a page stays wanted after a pixel last asked for it. Long
  /// enough to bridge the frames a readback takes, and the frames in which the
  /// feedback misses a small surface.
  int get requestLifetime => _requestLifetime;
  int _requestLifetime = 1;
  set requestLifetime(int value) {
    if (value < 1) throw RangeError.range(value, 1, null, 'requestLifetime');
    _requestLifetime = value;
  }

  /// Added to the level a pixel's footprint asks for. Negative is sharper and
  /// may shimmer, positive is softer and needs fewer pages. One is a level of
  /// twice the texel size.
  double get lodBias => _lodBias;
  double _lodBias = 0;
  set lodBias(double value) {
    if (!value.isFinite) {
      throw ArgumentError.value(value, 'lodBias', 'must be finite');
    }
    _lodBias = value;
  }

  /// How stretched a pixel's footprint may be before its level follows the long
  /// side, 1 to 16. Higher keeps surfaces at a shallow angle sharper, for more
  /// samples and more pages. Filtering reaches up to twice the layout's border,
  /// so a border of half this makes good use of it.
  int get maxAnisotropy => _maxAnisotropy;
  int _maxAnisotropy = 1;
  set maxAnisotropy(int value) {
    RangeError.checkValueInInterval(value, 1, 16, 'maxAnisotropy');
    if (value == _maxAnisotropy) return;
    _maxAnisotropy = value;
    for (final bound in _bound) {
      bound.setTextures(this);
    }
  }

  /// How long a page that comes in takes to fade in over the coarser one it
  /// replaces, so that it does not pop. A page several levels finer than what is
  /// there takes a little longer. Zero shows pages at once.
  Duration get fadeDuration => _fadeDuration;
  Duration _fadeDuration = Duration.zero;
  set fadeDuration(Duration value) {
    if (value.isNegative) {
      throw ArgumentError.value(value, 'fadeDuration', 'must not be negative');
    }
    _fadeDuration = value;
  }

  // Since the last update.
  final Stopwatch _sinceUpdate = Stopwatch()..start();

  final List<gpu.Texture> _atlases = [];
  late final gpu.Texture _pageTable;
  final List<_BoundMaterial> _bound = [];
  late final void Function() _onContextLost;

  // When each page was last asked for, by update, and by a pixel.
  final Map<VirtualTexturePage, int> _requests = {};
  final Map<VirtualTexturePage, int> _seen = {};
  int _updates = 0;

  /// How many levels coarser everything is than asked for, because the pool
  /// cannot hold every page. Zero when it can. A larger pool lowers it.
  ///
  /// It follows what the pixels want a little at a time, so it does not show as
  /// a jump. More pages at once than fit leave out the finest levels until it
  /// has caught up.
  double get residencyBias => _pressure + _droppedLevels;
  double _pressure = 0;
  // When, by update, it may go down again.
  int _easeAt = 0;
  int _easeDelay = 60;
  bool _isEasing = false;
  int _droppedLevels = 0;

  /// The pages the last [update] filled in.
  List<VirtualTexturePage> get lastFilled => _lastFilled;
  List<VirtualTexturePage> _lastFilled = const [];

  /// The atlas of [layer], every page in it.
  gpu.Texture layerTexture(int layer) => _atlases[layer];

  /// Where each page is in the atlases, for a raw shader or a debug view.
  gpu.Texture get pageTable => _pageTable;

  /// Whether [dispose] has been called.
  bool get isDisposed => _isDisposed;
  bool _isDisposed = false;

  /// Whether the coarsest page is in, so there is something to read
  /// everywhere. False until the first [update].
  bool get isReady => pool.isReady;

  /// Whether every page asked for is in, up to date, and done fading in.
  bool get isSettled =>
      isReady && pool.pendingCount == 0 && pool.fadingCount == 0;

  /// Whether [page], its border included, overlaps the rectangle.
  @internal
  bool pageTouches(
    VirtualTexturePage page,
    double u0,
    double v0,
    double u1,
    double v1,
  ) {
    final (minU, minV, maxU, maxV) = pageRect(page);
    return minU < u1 && maxU > u0 && minV < v1 && maxV > v0;
  }

  /// The corners of [page], its border included.
  @internal
  (double, double, double, double) pageRect(VirtualTexturePage page) {
    final side = layout.pageExtent(page.level);
    final border = layout.borderSize * layout.texelSize(page.level);
    final u = origin.x + page.x * side;
    final v = origin.y + page.y * side;
    return (u - border, v - border, u + side + border, v + side + border);
  }

  /// Whether there is anything to see on [page].
  @protected
  bool hasPage(VirtualTexturePage page) => true;

  /// Asks for [page] and every coarser one over it, as a pixel does. Pages
  /// outside the layout are ignored.
  void requestPage(VirtualTexturePage page) {
    if (page.level < 0 || page.level >= layout.levelCount) return;
    final side = layout.pagesPerSide(page.level);
    if (page.x < 0 || page.y < 0 || page.x >= side || page.y >= side) return;
    if (!hasPage(page)) return;
    _request(page, _requests);
  }

  /// [requestPage], for a pixel that wants [page].
  @internal
  void requestSeenPage(VirtualTexturePage page) {
    requestPage(page);
    if (_requests[page] == _updates) _request(page, _seen);
  }

  void _request(VirtualTexturePage page, Map<VirtualTexturePage, int> into) {
    var wanted = page;
    while (into[wanted] != _updates) {
      into[wanted] = _updates;
      if (wanted.level == layout.levelCount - 1) break;
      wanted = wanted.parent;
    }
  }

  /// Asks for `[u0, u1) x [v0, v1)` at texels of [texelSize], ahead of the
  /// camera getting there. Call it every frame until then, since a request
  /// lapses after [requestLifetime]. What the pool cannot hold stays coarser.
  void requestRegion(
    double u0,
    double v0,
    double u1,
    double v1, {
    required double texelSize,
  }) {
    if (!(texelSize > 0)) {
      throw ArgumentError.value(texelSize, 'texelSize', 'must be positive');
    }
    int first(double value, double origin, double side, int count) =>
        ((value - origin) / side).floor().clamp(0, count - 1);
    int last(double value, double origin, double side, int count) =>
        (((value - origin) / side).ceil() - 1).clamp(0, count - 1);

    for (var level = 0; level < layout.levelCount; level++) {
      final isLast = level == layout.levelCount - 1;
      if (!isLast && layout.texelSize(level + 1) <= texelSize) continue;
      final side = layout.pageExtent(level);
      final count = layout.pagesPerSide(level);
      final x0 = first(u0, origin.x, side, count);
      final x1 = last(u1, origin.x, side, count);
      final y0 = first(v0, origin.y, side, count);
      final y1 = last(v1, origin.y, side, count);
      if (!isLast && (x1 - x0 + 1) * (y1 - y0 + 1) > layout.poolPageCount) {
        continue;
      }
      for (var y = y0; y <= y1; y++) {
        for (var x = x0; x <= x1; x++) {
          requestPage(VirtualTexturePage(level, x, y));
        }
      }
      return;
    }
  }

  /// Fills in what was asked for, within [pageBudget], and returns whether
  /// anything was.
  ///
  /// Every scene calls this at the start of its frame for the textures its
  /// materials read. Call it yourself only without a scene.
  bool update() {
    if (_isDisposed) {
      throw StateError('$runtimeType was used after dispose.');
    }
    if (gpu.graphicsContextLost.value) return false;
    requestPage(VirtualTexturePage(layout.levelCount - 1, 0, 0));
    final requested = _collectRequests();
    _updates++;
    final fade = _fadeDuration.inMicroseconds;
    final update = pool.update(
      preparePages(requested),
      budget: pageBudget,
      fadeStep: fade == 0 ? 1 : _sinceUpdate.elapsedMicroseconds / fade,
    );
    _sinceUpdate.reset();
    _lastFilled = [for (final entry in update.bakes) entry.page];
    if (update.bakes.isNotEmpty) fillPages(update.bakes);
    if (update.mappingChanged) {
      _drawPageTable([
        for (final entry in pool.entries)
          if (entry.fade > 0) entry,
      ]);
    } else if (update.faded.isNotEmpty) {
      _drawPageTable(update.faded);
    }
    _packUniforms();
    for (final bound in _bound) {
      bound.push(this);
    }
    return update.bakes.isNotEmpty;
  }

  /// The pages of [requested] that can be filled now or are in already.
  @protected
  Set<VirtualTexturePage> preparePages(Set<VirtualTexturePage> requested) =>
      requested;

  /// Writes [entries] into every layer's atlas.
  @protected
  void fillPages(List<VirtualTexturePoolEntry> entries);

  Set<VirtualTexturePage> _collectRequests() {
    bool isOver(VirtualTexturePage _, int asked) =>
        _updates - asked >= _requestLifetime;
    _requests.removeWhere(isOver);
    _seen.removeWhere(isOver);
    _followPressure();
    final perLevel = List.filled(layout.levelCount, 0);
    for (final page in _requests.keys) {
      perLevel[page.level]++;
    }
    // Leaves out the finest levels until the rest fits. Taking one back needs
    // some room to spare, or it would come and go.
    var bias = 0;
    var count = _requests.length;
    bool fits() =>
        count <= layout.poolPageCount * (bias < _droppedLevels ? 0.9 : 1);
    while (bias < layout.levelCount - 1 && !fits()) {
      count -= perLevel[bias];
      bias++;
    }
    _droppedLevels = bias;
    return {
      for (final page in _requests.keys)
        if (page.level >= bias) page,
    };
  }

  // Makes the pixels want coarser levels while the pages they ask for come close
  // to filling the pool, and finer ones again when there is room. What was asked
  // before a change counts until it lapses, so it takes slow steps, or it would
  // swing back and forth.
  void _followPressure() {
    final askedAhead = _requests.length - _seen.length;
    final room = math.max(
      layout.poolPageCount - askedAhead,
      layout.poolPageCount / 4,
    );
    final share = _seen.length / room;
    if (share > 0.9) {
      // Finer did not fit, so wait longer before trying it again.
      if (_isEasing) _easeDelay = math.min(_easeDelay * 2, 600);
      _isEasing = false;
      _easeAt = _updates + _easeDelay;
    } else if (_pressure == 0 || share >= 0.75) {
      return;
    } else if (share > 0.22 && _updates < _easeAt) {
      // Where all pixels want one level, the next finer one takes four times as
      // many pages at once.
      return;
    } else {
      _isEasing = true;
    }
    // A level up, a quarter as many pages cover the same pixels.
    final levels = (0.5 * math.log(math.max(share, 0.01) / 0.82) / math.ln2)
        .clamp(-1.0, 1.0);
    _pressure = (_pressure + levels / (2 * _requestLifetime)).clamp(
      0.0,
      layout.levelCount - 1.0,
    );
    if (_pressure == 0) _easeDelay = 60;
  }

  /// Keeps [parameters]'s samplers and uniforms pointed at this texture, until
  /// [unbind].
  ///
  /// [samplers] maps the material's sampler names to the layer each reads. A
  /// layer read in both the fragment and the vertex stage needs a sampler
  /// parameter for each. [name] prefixes the rest, which the material declares
  /// as `sampler2d` `<name>_pages` and `vec4` `<name>_area`, `<name>_pool`, and
  /// `<name>_sampling`. A vertex stage that reads the texture also needs a
  /// page table sampler of its own, listed in [pageTableSamplers].
  void bind(
    MaterialParameters parameters, {
    required String name,
    required Map<String, int> samplers,
    List<String> pageTableSamplers = const [],
  }) {
    for (final layer in samplers.values) {
      RangeError.checkValidIndex(layer, _atlases, 'samplers');
    }
    _bound.removeWhere(
      (bound) => identical(bound.parameters, parameters) && bound.name == name,
    );
    _packUniforms();
    _bound.add(
      _BoundMaterial(parameters, name, Map.of(samplers), [
          '${name}_pages',
          ...pageTableSamplers,
        ])
        ..setTextures(this)
        ..push(this),
    );
  }

  /// Stops updating [parameters].
  void unbind(MaterialParameters parameters) =>
      _bound.removeWhere((bound) => identical(bound.parameters, parameters));

  gpu.SamplerOptions _samplerFor(gpu.MinMagFilter filter) => gpu.SamplerOptions(
    minFilter: filter,
    magFilter: filter,
    // Anisotropic filtering needs every filter linear.
    mipFilter: filter == gpu.MinMagFilter.linear
        ? gpu.MipFilter.linear
        : gpu.MipFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
    maxAnisotropy: filter == gpu.MinMagFilter.linear ? _maxAnisotropy : 1,
  );

  static final gpu.SamplerOptions _pageTableSampler = gpu.SamplerOptions(
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  /// Releases the pool and unbinds every material. Materials that read it have
  /// to be dropped or given another texture first.
  ///
  /// Idempotent: calling [dispose] more than once is a no-op.
  @mustCallSuper
  void dispose() {
    if (_isDisposed) return;
    _isDisposed = true;
    gpu.graphicsContextLost.removeListener(_onContextLost);
    _byId[_id] = null;
    _bound.clear();
    _atlases.forEach(gpu.gpuHost.releaseTexture);
    gpu.gpuHost.releaseTexture(_pageTable);
  }

  /// Forgets every page, as after the GPU lost its textures.
  @protected
  @mustCallSuper
  void reset() {
    pool.reset();
    _pressure = 0;
  }

  /// What `virtual_texture.glsl` reads, for a raw shader's own uniform block of
  /// `vec4 area`, `vec4 pool`, and `vec4 sampling`. Refreshed by [update]; do
  /// not write to it.
  Float32List get lookupUniforms => _uniforms;
  final Float32List _uniforms = Float32List(12);
  final Float32List _packed = Float32List(12);
  int _uniformsVersion = 0;

  // Documented at the VirtualTexture struct in virtual_texture.glsl.
  void _packUniforms() {
    _packed
      ..[0] = origin.x
      ..[1] = origin.y
      ..[2] = layout.extent
      ..[3] = layout.pagesPerSide(0).toDouble()
      ..[4] = layout.pageSize.toDouble()
      ..[5] = layout.borderSize.toDouble()
      ..[6] = layout.atlasWidth.toDouble()
      ..[7] = layout.atlasHeight.toDouble()
      ..[8] = math.pow(2, _lodBias + _pressure).toDouble()
      ..[9] = 1 / _maxAnisotropy
      ..[10] = isReady ? layout.levelCount - 1 : -1
      ..[11] = _id.toDouble();
    // Setting a material parameter tells the renderer the material changed, so
    // leave them alone when nothing did.
    for (var i = 0; i < _packed.length; i++) {
      if (_packed[i] != _uniforms[i]) {
        _uniforms.setAll(0, _packed);
        _uniformsVersion++;
        return;
      }
    }
  }

  // Points every table entry under [entries] at them. Coarse pages go first, so
  // finer ones land on top.
  void _drawPageTable(List<VirtualTexturePoolEntry> entries) {
    final (width, height) = _pageTableSize(layout);
    entries.sort((a, b) => b.page.level.compareTo(a.page.level));
    final count = entries.fold(0, (sum, entry) => sum + entry.page.level + 1);
    final quads = VirtualTextureQuads(count, width, height);
    final finest = layout.pagesPerSide(0);
    for (final entry in entries) {
      final page = entry.page;
      final slot = (entry.column + entry.row * 256).toDouble();
      final level = page.level + 0.5 * entry.fade;
      for (var table = 0; table <= page.level; table++) {
        final cells = 1 << (page.level - table);
        final cornerX = table == 0 ? 0 : finest;
        final cornerY = table == 0
            ? 0
            : finest - 2 * layout.pagesPerSide(table);
        quads.add(cornerX + page.x * cells, cornerY + page.y * cells, cells, (
          slot,
          level,
          slot,
          level,
        ));
      }
    }
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(
          texture: _pageTable,
          // Never cleared, even to start over: the coarsest page covers every
          // entry. On Vulkan a texture first drawn with a clear is cleared again
          // by every later pass.
          loadAction: gpu.LoadAction.load,
        ),
      ),
    );
    pass.bindPipeline(
      resolvePipeline(
        baseShaderLibrary['VirtualTextureBakeVertex']!,
        baseShaderLibrary['VirtualTexturePagesFragment']!,
      ),
    );
    pass.setColorBlendEnable(false);
    pass.setCullMode(gpu.CullMode.none);
    pass.setPrimitiveType(gpu.PrimitiveType.triangle);
    if (count > 0) {
      bindVertexBufferCompat(pass, quads.upload(), count * 6);
      drawCompat(pass, count * 6);
    }
    rendererSubmissions.submit(commandBuffer);
  }
}

/// Squares of texels in a target, each corner with two values to interpolate.
@internal
class VirtualTextureQuads {
  VirtualTextureQuads(int count, this.width, this.height)
    : _vertices = Float32List(count * 6 * 4);

  final int width;
  final int height;
  final Float32List _vertices;
  int _offset = 0;

  void add(int x, int y, int side, (double, double, double, double) values) {
    final (a0, b0, a1, b1) = values;
    // Clip-space +y is texel row 0.
    final x0 = 2 * x / width - 1;
    final x1 = 2 * (x + side) / width - 1;
    final y0 = 1 - 2 * y / height;
    final y1 = 1 - 2 * (y + side) / height;
    _corner(x0, y0, a0, b0);
    _corner(x1, y0, a1, b0);
    _corner(x0, y1, a0, b1);
    _corner(x0, y1, a0, b1);
    _corner(x1, y0, a1, b0);
    _corner(x1, y1, a1, b1);
  }

  void _corner(double x, double y, double a, double b) {
    _vertices[_offset++] = x;
    _vertices[_offset++] = y;
    _vertices[_offset++] = a;
    _vertices[_offset++] = b;
  }

  gpu.BufferView upload() => gpu.BufferView(
    gpu.gpuContext.createDeviceBufferWithCopy(ByteData.sublistView(_vertices)),
    offsetInBytes: 0,
    lengthInBytes: _vertices.lengthInBytes,
  );
}

/// A material's parameters and the names of the ones a texture keeps current.
class _BoundMaterial {
  _BoundMaterial(
    this.parameters,
    this.name,
    this.samplers,
    this.pageTableSamplers,
  );

  final MaterialParameters parameters;
  final String name;
  final Map<String, int> samplers;
  final List<String> pageTableSamplers;
  int _version = -1;

  void setTextures(VirtualTexture texture) {
    for (final MapEntry(key: sampler, value: layer) in samplers.entries) {
      parameters.setTexture(
        sampler,
        texture._atlases[layer],
        sampler: texture._samplerFor(texture.layers[layer].filter),
      );
    }
    for (final sampler in pageTableSamplers) {
      parameters.setTexture(
        sampler,
        texture._pageTable,
        sampler: VirtualTexture._pageTableSampler,
      );
    }
  }

  void push(VirtualTexture texture) {
    if (_version == texture._uniformsVersion) return;
    _version = texture._uniformsVersion;
    final uniforms = texture._uniforms;
    for (final (index, kind) in const ['area', 'pool', 'sampling'].indexed) {
      parameters.setVec4(
        '${name}_$kind',
        Vector4.fromFloat32List(uniforms.sublist(index * 4, index * 4 + 4)),
      );
    }
  }
}
