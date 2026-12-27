import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shader_uniform_bindings.dart';
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_draw.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_page_pool.dart';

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
      pages.any((page) => _texture.pageTouches(page, u0, v0, u1, v1));
}

/// A cache of a large surface's finished look, baked while the app runs for
/// the parts that are on screen.
///
/// A surface that blends many texture layers (painted terrain, roads, decals)
/// costs the same expensive blend in every pixel of every frame. A runtime
/// virtual texture runs that blend once per texel, in a bake shader the app
/// supplies, and the material only reads the result.
///
/// Only the pages on screen are baked, as they come into view. See
/// [VirtualTexture] for how that works.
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
class RuntimeVirtualTexture extends VirtualTexture {
  /// Allocates the pool. Throws a [StateError] before
  /// `Scene.initializeStaticResources` completes or past
  /// [VirtualTexture.maxTextures], and an [ArgumentError] when [layout] is
  /// larger than this GPU allows (see [VirtualTexture.isLayoutSupported]).
  ///
  /// [center] is the middle of the covered area, the origin by default. For a
  /// surface looked up by texture coordinates from 0 to 1, use an extent of 1
  /// around (0.5, 0.5).
  RuntimeVirtualTexture({
    required this.bakeShader,
    required super.layout,
    super.layers = const [VirtualTextureLayer(), VirtualTextureLayer()],
    Vector2? center,
    super.pageBudget = 32,
    super.requestLifetime = 12,
    super.lodBias = 0,
    super.maxAnisotropy = 4,
    super.fadeDuration = const Duration(milliseconds: 250),
  }) : super(
         atlasFormats: [for (final layer in layers) layer.format],
         origin: Vector2(
           (center?.x ?? 0) - layout.extent / 2,
           (center?.y ?? 0) - layout.extent / 2,
         ),
         isRendered: true,
       );

  /// The fragment shader that computes the surface, run once per layer. It
  /// reads which one from `VirtualTextureLayer()`. Baked texels keep their old
  /// value after a change until [invalidate].
  gpu.Shader bakeShader;

  /// Called before each bake draw, to set uniforms that depend on the level or
  /// the area (a list of nearby lights, say). Runs once per level and layer.
  void Function(VirtualTextureBake bake)? onBakeLevel;

  final ShaderUniformBindings _bindings = ShaderUniformBindings();
  final List<VirtualTextureDraw> _draws = [];

  /// The meshes and decals drawn into it, in the order they are drawn.
  List<VirtualTextureDraw> get draws => List.unmodifiable(_draws);

  /// Draws [draw] into the pages it touches from now on. A draw belongs to one
  /// texture at a time.
  void add(VirtualTextureDraw draw) {
    if (draw.onChange != null) {
      throw ArgumentError.value(draw, 'draw', 'already in a virtual texture');
    }
    for (final layer in draw.layersOf(layers.length)) {
      RangeError.checkValidIndex(layer, layers, 'draw.layers');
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
      pool.invalidate((page) => pageTouches(page, u0, v0, u1, v1));

  @override
  void dispose() {
    if (isDisposed) return;
    for (final draw in _draws) {
      draw.onChange = null;
    }
    _draws.clear();
    super.dispose();
  }

  @override
  void reset() {
    super.reset();
    for (final draw in _draws) {
      draw.dropBuffers();
    }
  }

  @override
  void fillPages(List<VirtualTexturePoolEntry> entries) {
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
            texture: layerTexture(layer),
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
        if (pageTouches(entry.page, min.x, min.y, max.x, max.y)) entry,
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
      final (u, v, _, _) = pageRect(entry.page);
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
    final quads = VirtualTextureQuads(
      entries.length,
      layout.atlasWidth,
      layout.atlasHeight,
    );
    final padded = layout.paddedPageSize;
    for (final entry in entries) {
      final (u0, v0, u1, v1) = pageRect(entry.page);
      quads.add(entry.column * padded, entry.row * padded, padded, (
        u0,
        v0,
        u1,
        v1,
      ));
    }
    return quads.upload();
  }
}
