import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/material/material_parameters.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shader_uniform_bindings.dart';
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_draw.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_page_pool.dart';

/// One texture a [RuntimeVirtualTexture] bakes.
/// {@category Rendering}
@immutable
class VirtualTextureLayer {
  const VirtualTextureLayer({
    this.format = gpu.PixelFormat.r8g8b8a8UNormInt,
    this.filter = gpu.MinMagFilter.linear,
  });

  /// The texel format. It has to be one the GPU can render to, which on GLES
  /// and the web leaves out some float formats.
  final gpu.PixelFormat format;

  /// How materials filter the layer. Use [gpu.MinMagFilter.nearest] for values
  /// that do not blend, such as material indices, and read them with
  /// `SampleVirtualTextureNearest`.
  final gpu.MinMagFilter filter;
}

/// The pages of one level that a bake draw fills, handed to
/// [RuntimeVirtualTexture.onBakeLevel].
/// {@category Rendering}
class VirtualTextureBake {
  VirtualTextureBake._(this._texture, this.level, this.layer, this.pages);

  final RuntimeVirtualTexture _texture;

  /// The level's index, finest first.
  final int level;

  /// The layer being written.
  final int layer;

  final List<VirtualTexturePage> pages;

  /// The side of a texel of the level.
  double get texelSize => _texture.layout.texelSize(level);

  /// Whether any of [pages] touches `[u0, u1) x [v0, v1)`, for leaving out what
  /// a draw cannot see.
  bool touches(double u0, double v0, double u1, double v1) =>
      pages.any((page) => _texture._touches(page, u0, v0, u1, v1));
}

/// A cache of a large surface's finished look, baked while the app runs for
/// the parts that are on screen.
///
/// A surface that blends many texture layers (painted terrain, roads, decals)
/// costs the same expensive blend in every pixel of every frame. A runtime
/// virtual texture runs that blend once per texel, in a bake shader the app
/// supplies, and the material only reads the result.
///
/// The surface is divided into pages at several levels of detail (see
/// [VirtualTextureLayout]). Every frame the GPU writes down which pages the
/// visible pixels want (see `VirtualTextureFeedback`), and the missing ones are
/// baked into a pool of fixed size that drops the least recently used. The cost
/// follows what is on screen, not the size of the surface. Until a page is in,
/// its pixels read a coarser one.
///
/// Any surface can use one, since a texture knows nothing of the world: the
/// material looks it up at world positions for a landscape, or at the mesh's
/// own texture coordinates for a wall or a rock. Several materials can share
/// one, and a material can read several.
///
/// ```dart
/// final ground = RuntimeVirtualTexture(
///   bakeShader: library['GroundBakeFragment']!,
///   layout: VirtualTextureLayout(extent: 500),
/// )..setTexture('splat', splatMap);
///
/// ground.bind(
///   material.parameters,
///   name: 'ground',
///   samplers: {'ground_albedo': 0, 'ground_normal': 1},
/// );
///
/// ground.add(
///   VirtualTextureDraw.decal(
///     center: Vector2(12, 40),
///     size: Vector2(3, 3),
///     layerTextures: [crackColor, crackNormal],
///   ),
/// );
/// ```
///
/// The bake shader includes `<virtual_texture_bake.glsl>` and returns the
/// surface at one position. The material includes `<virtual_texture.glsl>` to
/// read it back. Both are described in `doc/materials.md`.
/// {@category Rendering}
class RuntimeVirtualTexture {
  /// Allocates the pool. Throws a [StateError] before
  /// `Scene.initializeStaticResources` completes or past [maxTextures], and an
  /// [ArgumentError] when [layout] is larger than this GPU allows (see
  /// [isLayoutSupported]).
  ///
  /// [center] is the middle of the covered area, the origin by default. For a
  /// surface looked up by texture coordinates from 0 to 1, use an extent of 1
  /// around (0.5, 0.5).
  RuntimeVirtualTexture({
    required this.bakeShader,
    required this.layout,
    List<VirtualTextureLayer> layers = const [
      VirtualTextureLayer(),
      VirtualTextureLayer(),
    ],
    Vector2? center,
    this.pageBudget = 32,
    int requestLifetime = 12,
    double lodBias = 0,
    int maxAnisotropy = 4,
  }) : layers = List.unmodifiable(layers),
       origin = Vector2(
         (center?.x ?? 0) - layout.extent / 2,
         (center?.y ?? 0) - layout.extent / 2,
       ),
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
    _id = _claimId(this);
    for (final layer in layers) {
      _atlases.add(
        _createTarget(layout.atlasWidth, layout.atlasHeight, layer.format),
      );
    }
    final (width, height) = _pageTableSize(layout);
    _pageTable = _createTarget(width, height, gpu.PixelFormat.r8g8b8a8UNormInt);
    _packUniforms();
    // The weak reference lets a texture dropped without [dispose] be collected.
    final weakThis = WeakReference(this);
    _onContextLost = () => weakThis.target?._reset();
    gpu.graphicsContextLost.addListener(_onContextLost);
  }

  /// How many virtual textures can exist at once.
  static const int maxTextures = 255;

  // By id, from 1, since a feedback pixel of 0 asks for nothing.
  static final List<WeakReference<RuntimeVirtualTexture>?> _byId = List.filled(
    maxTextures + 1,
    null,
  );

  static int _claimId(RuntimeVirtualTexture texture) {
    for (var id = 1; id <= maxTextures; id++) {
      if (_byId[id]?.target != null) continue;
      _byId[id] = WeakReference(texture);
      return id;
    }
    throw StateError(
      'More than $maxTextures runtime virtual textures. Dispose the ones no '
      'longer used.',
    );
  }

  /// The texture feedback pixels call [id], or null when it is gone.
  @internal
  static RuntimeVirtualTexture? withId(int id) => _byId[id]?.target;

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

  static gpu.Texture _createTarget(
    int width,
    int height,
    gpu.PixelFormat format,
  ) => gpu.gpuContext.createTexture(
    gpu.StorageMode.devicePrivate,
    width,
    height,
    format: format,
    enableRenderTargetUsage: true,
    enableShaderReadUsage: true,
  );

  // The finest level at the left, the others in a column beside it.
  static (int, int) _pageTableSize(VirtualTextureLayout layout) {
    final side = layout.pagesPerSide(0);
    return (side + side ~/ 2, side);
  }

  late final int _id;

  /// The fragment shader that computes the surface, run once per layer. It
  /// reads which one from `VirtualTextureLayer()`. Baked texels keep their old
  /// value after a change until [invalidate].
  gpu.Shader bakeShader;

  /// The levels, their pages, and the size of the pool.
  final VirtualTextureLayout layout;

  /// The textures the bake writes. Two RGBA8 ones by default, for albedo and
  /// normal.
  final List<VirtualTextureLayer> layers;

  /// The covered area's first corner.
  final Vector2 origin;

  /// Which pages are in, for debug views.
  final VirtualTexturePagePool pool;

  /// How many pages an [update] bakes at most, in every layer. Higher catches
  /// up with a fast camera sooner, for more GPU time in the frames that bake.
  /// Zero stops baking. The first [update] bakes the coarsest page whatever the
  /// budget.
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
  /// samples and more pages. A border narrower than this blurs the difference.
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

  /// Called before each bake draw, to set uniforms that depend on the level or
  /// the area (a list of nearby lights, say). Runs once per level and layer.
  void Function(VirtualTextureBake bake)? onBakeLevel;

  final List<gpu.Texture> _atlases = [];
  late final gpu.Texture _pageTable;
  final ShaderUniformBindings _bindings = ShaderUniformBindings();
  final List<_BoundMaterial> _bound = [];
  final List<VirtualTextureDraw> _draws = [];
  late final void Function() _onContextLost;

  // When each page was last asked for, by update.
  final Map<VirtualTexturePage, int> _requests = {};
  int _updates = 0;

  /// How many of the finest levels are left out because the pool cannot hold
  /// every page asked for. Zero when it can. A larger pool lowers it.
  int get residencyBias => _residencyBias;
  int _residencyBias = 0;

  /// The pages the last [update] baked.
  List<VirtualTexturePage> get lastBaked => _lastBaked;
  List<VirtualTexturePage> _lastBaked = const [];

  /// The atlas of [layer], every page in it.
  gpu.Texture layerTexture(int layer) => _atlases[layer];

  /// Where each page is in the atlases, for a raw shader or a debug view.
  gpu.Texture get pageTable => _pageTable;

  /// Whether [dispose] has been called.
  bool get isDisposed => _isDisposed;
  bool _isDisposed = false;

  /// Whether the coarsest page is baked, so there is something to read
  /// everywhere. False until the first [update].
  bool get isReady => pool.isReady;

  /// Whether every page asked for is baked and up to date.
  bool get isSettled => isReady && pool.pendingCount == 0;

  /// The meshes and decals drawn into it, in the order they are drawn.
  List<VirtualTextureDraw> get draws => List.unmodifiable(_draws);

  /// Draws [draw] into the pages it touches from now on. A draw belongs to one
  /// texture at a time.
  void add(VirtualTextureDraw draw) {
    if (draw.onChange != null) {
      throw ArgumentError.value(draw, 'draw', 'already in a virtual texture');
    }
    for (final layer in draw.layersOf(layers.length)) {
      RangeError.checkValidIndex(layer, _atlases, 'draw.layers');
    }
    var index = _draws.length;
    while (index > 0 && _draws[index - 1].order > draw.order) {
      index--;
    }
    _draws.insert(index, draw);
    draw.onChange = _invalidateBounds;
    _invalidateBounds(draw.bounds);
  }

  /// Stops drawing [draw]. Returns whether it was there.
  bool remove(VirtualTextureDraw draw) {
    if (!_draws.remove(draw)) return false;
    draw.onChange = null;
    _invalidateBounds(draw.bounds);
    return true;
  }

  void _invalidateBounds(({Vector2 min, Vector2 max}) bounds) =>
      invalidateRect(bounds.min.x, bounds.min.y, bounds.max.x, bounds.max.y);

  /// Assigns a uniform block of [bakeShader] by name (std140 layout). Baked
  /// texels keep their old value until [invalidate].
  void setUniformBlock(String name, ByteData? bytes) =>
      _bindings.setUniformBlock(name, bytes);

  /// Convenience wrapper around [setUniformBlock] that packs floats.
  void setUniformBlockFromFloats(String name, List<double> floats) =>
      _bindings.setUniformBlockFromFloats(name, floats);

  /// Reads back a previously-set uniform block, or `null`.
  ByteData? getUniformBlock(String name) => _bindings.getUniformBlock(name);

  /// All currently-set uniform block names.
  Iterable<String> get uniformBlockNames => _bindings.uniformBlockNames;

  /// Assigns a texture of [bakeShader] by sampler name. Baked texels keep
  /// their old value until [invalidate].
  ///
  /// Sample it with `textureLod` at the mip `VirtualTextureLod()` gives, which
  /// is the same for every page of a level.
  void setTexture(
    String name,
    gpu.Texture? texture, {
    gpu.SamplerOptions? sampler,
  }) => _bindings.setTexture(name, texture, sampler: sampler);

  /// Reads back a previously-set texture, or `null`.
  gpu.Texture? getTexture(String name) => _bindings.getTexture(name);

  /// All currently-set sampler names.
  Iterable<String> get textureNames => _bindings.textureNames;

  /// Marks the whole surface changed. What is on screen is baked again under
  /// the budget, and the old look shows until the new one lands.
  void invalidate() => pool.invalidate((_) => true);

  /// Marks `[u0, u1) x [v0, v1)` changed, after painting into it for example.
  /// Include the reach of any filtering the bake does.
  void invalidateRect(double u0, double v0, double u1, double v1) =>
      pool.invalidate((page) => _touches(page, u0, v0, u1, v1));

  // Whether [page], its border included, overlaps the rectangle.
  bool _touches(
    VirtualTexturePage page,
    double u0,
    double v0,
    double u1,
    double v1,
  ) {
    final (minU, minV, maxU, maxV) = _pageRect(page);
    return minU < u1 && maxU > u0 && minV < v1 && maxV > v0;
  }

  (double, double, double, double) _pageRect(VirtualTexturePage page) {
    final side = layout.pageExtent(page.level);
    final border = layout.borderSize * layout.texelSize(page.level);
    final u = origin.x + page.x * side;
    final v = origin.y + page.y * side;
    return (u - border, v - border, u + side + border, v + side + border);
  }

  /// Asks for [page] and every coarser one over it, as a pixel does. Pages
  /// outside the layout are ignored.
  void requestPage(VirtualTexturePage page) {
    if (page.level < 0 || page.level >= layout.levelCount) return;
    final side = layout.pagesPerSide(page.level);
    if (page.x < 0 || page.y < 0 || page.x >= side || page.y >= side) return;
    var wanted = page;
    while (_requests[wanted] != _updates) {
      _requests[wanted] = _updates;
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

  /// Bakes what was asked for, within [pageBudget], and returns whether
  /// anything was baked.
  ///
  /// Every scene calls this at the start of its frame for the textures its
  /// materials read. Call it yourself only without a scene.
  bool update() {
    if (_isDisposed) {
      throw StateError('RuntimeVirtualTexture was used after dispose.');
    }
    if (gpu.graphicsContextLost.value) return false;
    requestPage(VirtualTexturePage(layout.levelCount - 1, 0, 0));
    final requested = _collectRequests();
    _updates++;
    final update = pool.update(requested, budget: pageBudget);
    _lastBaked = [for (final entry in update.bakes) entry.page];
    if (update.bakes.isNotEmpty) _bake(update.bakes);
    if (update.mappingChanged) _drawPageTable();
    _packUniforms();
    for (final bound in _bound) {
      bound.push(this);
    }
    return update.bakes.isNotEmpty;
  }

  Set<VirtualTexturePage> _collectRequests() {
    _requests.removeWhere((_, asked) => _updates - asked >= _requestLifetime);
    final perLevel = List.filled(layout.levelCount, 0);
    for (final page in _requests.keys) {
      perLevel[page.level]++;
    }
    // Leaves out the finest levels until the rest fits. Taking one back needs
    // some room to spare, or it would come and go.
    var bias = 0;
    var count = _requests.length;
    bool fits() =>
        count <= layout.poolPageCount * (bias < _residencyBias ? 0.9 : 1);
    while (bias < layout.levelCount - 1 && !fits()) {
      count -= perLevel[bias];
      bias++;
    }
    _residencyBias = bias;
    return {
      for (final page in _requests.keys)
        if (page.level >= bias) page,
    };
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
  void dispose() {
    if (_isDisposed) return;
    _isDisposed = true;
    gpu.graphicsContextLost.removeListener(_onContextLost);
    _byId[_id] = null;
    _bound.clear();
    for (final draw in _draws) {
      draw.onChange = null;
    }
    _draws.clear();
    _atlases.forEach(gpu.gpuHost.releaseTexture);
    gpu.gpuHost.releaseTexture(_pageTable);
  }

  void _reset() {
    pool.reset();
    for (final draw in _draws) {
      draw.dropBuffers();
    }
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
      ..[8] = math.pow(2, _lodBias).toDouble()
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

  void _bake(List<VirtualTexturePoolEntry> entries) {
    final byLevel = <int, List<VirtualTexturePoolEntry>>{};
    for (final entry in entries) {
      (byLevel[entry.page.level] ??= []).add(entry);
    }
    final quads = {
      for (final MapEntry(key: level, value: entries) in byLevel.entries)
        level: _pageQuads(entries),
    };
    // One pass per layer rather than several color targets, which native
    // OpenGL ES does not support.
    for (var layer = 0; layer < layers.length; layer++) {
      final commandBuffer = gpu.gpuContext.createCommandBuffer();
      final pass = commandBuffer.createRenderPass(
        gpu.RenderTarget.singleColor(
          gpu.ColorAttachment(
            texture: _atlases[layer],
            // The other pages are still in use.
            loadAction: gpu.LoadAction.load,
            storeAction: gpu.StoreAction.store,
          ),
        ),
      );
      pass.setCullMode(gpu.CullMode.none);
      pass.setPrimitiveType(gpu.PrimitiveType.triangle);
      pass.setColorBlendEnable(false);
      pass.bindPipeline(
        resolvePipeline(
          baseShaderLibrary['VirtualTextureBakeVertex']!,
          bakeShader,
        ),
      );
      for (final MapEntry(key: level, value: vertices) in quads.entries) {
        final pages = [for (final entry in byLevel[level]!) entry.page];
        onBakeLevel?.call(VirtualTextureBake._(this, level, layer, pages));
        _bindBakeInfo(pass, bakeShader, level, layer);
        _bindings.bind(pass, bakeShader, uniformTransients);
        bindVertexBufferCompat(pass, vertices, pages.length * 6);
        drawCompat(pass, pages.length * 6);
      }
      for (final draw in _draws) {
        if (draw.layersOf(layers.length).contains(layer)) {
          _encodeDraw(pass, draw, layer, entries);
        }
      }
      rendererSubmissions.submit(commandBuffer);
    }
  }

  void _encodeDraw(
    gpu.RenderPass pass,
    VirtualTextureDraw draw,
    int layer,
    List<VirtualTexturePoolEntry> entries,
  ) {
    final (:min, :max) = draw.bounds;
    final touched = [
      for (final entry in entries)
        if (_touches(entry.page, min.x, min.y, max.x, max.y)) entry,
    ];
    if (touched.isEmpty) return;
    final vertexShader = baseShaderLibrary['VirtualTextureDrawVertex']!;
    final shader = draw.activeShader;
    final buffers = draw.buffers;
    pass.clearBindings();
    pass.bindPipeline(resolvePipeline(vertexShader, shader));
    pass.setColorBlendEnable(true);
    pass.setColorBlendEquation(draw.blendEquation);
    bindVertexBufferCompat(pass, buffers.vertices, buffers.vertexCount);
    bindIndexBufferCompat(
      pass,
      buffers.indices,
      gpu.IndexType.int32,
      buffers.indexCount,
    );
    if (draw.shader == null) {
      final own = math.min(layer, draw.layerTextures.length - 1);
      for (final (sampler, source) in [
        ('layer_texture', draw.layerTextures[own]),
        ('coverage_texture', draw.layerTextures.first),
      ]) {
        final texture = source.sampledTexture;
        pass.bindTexture(
          shader.cachedUniformSlot(sampler),
          Material.whitePlaceholder(texture),
          sampler: samplerOrPlaceholder(texture, source.sampledSampler),
        );
      }
    } else {
      draw.bindings.bind(pass, shader, uniformTransients);
    }
    final info = Float32List(24)
      ..setAll(0, draw.transform.storage)
      ..setAll(20, draw.tint.storage);
    final padded = layout.paddedPageSize;
    for (final entry in touched) {
      final (u, v, _, _) = _pageRect(entry.page);
      final texelSize = layout.texelSize(entry.page.level);
      final x = entry.column * padded;
      final y = entry.row * padded;
      // Clip-space +y is texel row 0.
      final scaleX = 2 / (texelSize * layout.atlasWidth);
      final scaleY = -2 / (texelSize * layout.atlasHeight);
      info
        ..[16] = scaleX
        ..[17] = scaleY
        ..[18] = 2 * x / layout.atlasWidth - 1 - u * scaleX
        ..[19] = 1 - 2 * y / layout.atlasHeight - v * scaleY;
      pass.setScissor(gpu.Scissor(x: x, y: y, width: padded, height: padded));
      pass.bindUniform(
        vertexShader.cachedUniformSlot('VirtualTextureDrawInfo'),
        uniformTransients.emplace(ByteData.sublistView(info)),
      );
      _bindBakeInfo(pass, shader, entry.page.level, layer);
      drawIndexedCompat(pass, buffers.indexCount);
    }
    pass.setScissor(
      gpu.Scissor(width: layout.atlasWidth, height: layout.atlasHeight),
    );
  }

  // Shaders that read neither the layer nor the texel size, and so reflect no
  // such block.
  static final Expando<bool> _ignoresBakeInfo = Expando();

  void _bindBakeInfo(
    gpu.RenderPass pass,
    gpu.Shader shader,
    int level,
    int layer,
  ) {
    if (_ignoresBakeInfo[shader] ?? false) return;
    final info = Float32List(4)
      ..[0] = layout.texelSize(level)
      ..[1] = layer.toDouble()
      ..[2] = level.toDouble();
    try {
      pass.bindUniform(
        shader.cachedUniformSlot('VirtualTextureBakeInfo'),
        uniformTransients.emplace(ByteData.sublistView(info)),
      );
    } on Exception {
      _ignoresBakeInfo[shader] = true;
    } on StateError {
      // The same on the web.
      _ignoresBakeInfo[shader] = true;
    }
  }

  // Each page's square in the atlas, its corners carrying their position on
  // the surface.
  gpu.BufferView _pageQuads(List<VirtualTexturePoolEntry> entries) {
    final quads = _Quads(entries.length, layout.atlasWidth, layout.atlasHeight);
    final padded = layout.paddedPageSize;
    for (final entry in entries) {
      final (u0, v0, u1, v1) = _pageRect(entry.page);
      quads.add(entry.column * padded, entry.row * padded, padded, (
        u0,
        v0,
        u1,
        v1,
      ));
    }
    return quads.upload();
  }

  // Points every entry at the finest baked page over it. Coarse pages go
  // first, so finer ones land on top.
  void _drawPageTable() {
    final (width, height) = _pageTableSize(layout);
    final entries = pool.entries.toList()
      ..sort((a, b) => b.page.level.compareTo(a.page.level));
    final count = entries.fold(0, (sum, entry) => sum + entry.page.level + 1);
    final quads = _Quads(count, width, height);
    final finest = layout.pagesPerSide(0);
    for (final entry in entries) {
      final page = entry.page;
      final slot = (entry.column + entry.row * 256).toDouble();
      final level = page.level.toDouble();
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
        gpu.ColorAttachment(texture: _pageTable, clearValue: Vector4.zero()),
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
class _Quads {
  _Quads(int count, this.width, this.height)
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

  void setTextures(RuntimeVirtualTexture texture) {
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
        sampler: RuntimeVirtualTexture._pageTableSampler,
      );
    }
  }

  void push(RuntimeVirtualTexture texture) {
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
