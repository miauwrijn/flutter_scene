import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/geometry/mesh_data.dart';
import 'package:scene3d/src/shader_uniform_bindings.dart';
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/texture/texture2d.dart';

/// A mesh or decal drawn into a [RuntimeVirtualTexture], on top of what its
/// bake shader writes: a road, a crack, a puddle, a painted line.
///
/// It is baked with the pages it touches, so it costs nothing per frame however
/// many there are. Add it with `RuntimeVirtualTexture.add`. Changing it bakes
/// its pages again.
///
/// Every layer it writes has a texture in [layerTextures], cut by the alpha of
/// the first. A [shader] of the app's own can do anything else, see
/// `virtual_texture_bake.glsl`.
/// {@category Rendering}
class VirtualTextureDraw {
  /// Draws [mesh], placed by [transform] into the texture's coordinates: x and
  /// y are the position on the surface, z the height above it. For a surface on
  /// a plane that is `plane.transform * node.globalTransform`.
  ///
  /// [order] sorts overlapping draws, higher on top, and equal ones by when
  /// they were added. [layers] are the layers to write, by default every one
  /// with a texture, or all of them for a [shader] without any.
  VirtualTextureDraw({
    required MeshData mesh,
    Matrix4? transform,
    List<TextureSource> layerTextures = const [],
    this.shader,
    Vector4? tint,
    this.order = 0,
    List<int>? layers,
    gpu.ColorBlendEquation? blendEquation,
  }) : _mesh = mesh,
       _transform = transform?.clone() ?? Matrix4.identity(),
       _tint = tint?.clone() ?? Vector4(1, 1, 1, 1),
       layerTextures = List.unmodifiable(layerTextures),
       layers = layers == null ? null : List.unmodifiable(layers),
       blendEquation = blendEquation ?? _defaultBlendEquation {
    if (mesh.primitiveType != gpu.PrimitiveType.triangle) {
      throw ArgumentError.value(
        mesh.primitiveType,
        'mesh',
        'must be a triangle list',
      );
    }
    if (shader == null && layerTextures.isEmpty) {
      throw ArgumentError.value(
        layerTextures,
        'layerTextures',
        'must not be empty without a shader',
      );
    }
  }

  /// Draws a rectangle of [size] around [center], turned by [rotation]
  /// radians, with texture coordinates from 0 to 1.
  factory VirtualTextureDraw.decal({
    required Vector2 center,
    required Vector2 size,
    double rotation = 0,
    List<TextureSource> layerTextures = const [],
    gpu.Shader? shader,
    Vector4? tint,
    int order = 0,
    List<int>? layers,
    gpu.ColorBlendEquation? blendEquation,
  }) => VirtualTextureDraw(
    mesh: _square,
    transform: decalTransform(center: center, size: size, rotation: rotation),
    layerTextures: layerTextures,
    shader: shader,
    tint: tint,
    order: order,
    layers: layers,
    blendEquation: blendEquation,
  );

  /// The [transform] of a decal, for moving one.
  static Matrix4 decalTransform({
    required Vector2 center,
    required Vector2 size,
    double rotation = 0,
  }) => Matrix4.translationValues(center.x, center.y, 0)
    ..rotateZ(rotation)
    ..scaleByVector3(Vector3(size.x, size.y, 1));

  static final MeshData _square = MeshData(
    positions: Float32List.fromList([
      ...[-0.5, -0.5, 0],
      ...[0.5, -0.5, 0],
      ...[0.5, 0.5, 0],
      ...[-0.5, 0.5, 0],
    ]),
    texCoords: Float32List.fromList([0, 0, 1, 0, 1, 1, 0, 1]),
    indices: const [0, 1, 2, 0, 2, 3],
    vertexCount: 4,
  );

  // Premultiplied over, with the layer's own alpha left alone, since a layer
  // may keep a value there.
  static final gpu.ColorBlendEquation _defaultBlendEquation =
      gpu.ColorBlendEquation(
        sourceAlphaBlendFactor: gpu.BlendFactor.zero,
        destinationAlphaBlendFactor: gpu.BlendFactor.one,
      );

  /// The mesh drawn. Only its positions, texture coordinates, and colors
  /// matter.
  MeshData get mesh => _mesh;
  MeshData _mesh;
  set mesh(MeshData value) {
    if (value.primitiveType != gpu.PrimitiveType.triangle) {
      throw ArgumentError.value(
        value.primitiveType,
        'mesh',
        'must be a triangle list',
      );
    }
    _change(() {
      _mesh = value;
      _buffers = null;
      _bounds = null;
    });
  }

  /// Places the mesh. Returns a copy; assign a new one to move the draw.
  Matrix4 get transform => _transform.clone();
  Matrix4 _transform;
  set transform(Matrix4 value) => _change(() {
    _transform = value.clone();
    _bounds = null;
  });

  /// Multiplies the first layer's color, and in alpha the coverage of all.
  Vector4 get tint => _tint.clone();
  Vector4 _tint;
  set tint(Vector4 value) => _change(() => _tint = value.clone());

  /// The texture for each layer, the first also giving the coverage. A
  /// [Texture2D] brings its own mips and sampling, which keep coarse pages from
  /// aliasing.
  final List<TextureSource> layerTextures;

  /// The app's own fragment shader, or null for the engine's.
  final gpu.Shader? shader;

  final int order;

  /// The layers written, or null for the default.
  final List<int>? layers;

  /// How it blends with what is baked under it.
  final gpu.ColorBlendEquation blendEquation;

  final ShaderUniformBindings _bindings = ShaderUniformBindings();

  /// Assigns a uniform block of [shader] by name (std140 layout).
  void setUniformBlock(String name, ByteData? bytes) =>
      _change(() => _bindings.setUniformBlock(name, bytes));

  /// Convenience wrapper around [setUniformBlock] that packs floats.
  void setUniformBlockFromFloats(String name, List<double> floats) =>
      _change(() => _bindings.setUniformBlockFromFloats(name, floats));

  /// Reads back a previously-set uniform block, or `null`.
  ByteData? getUniformBlock(String name) => _bindings.getUniformBlock(name);

  /// Assigns a texture of [shader] by sampler name.
  void setTexture(
    String name,
    gpu.Texture? texture, {
    gpu.SamplerOptions? sampler,
  }) => _change(() => _bindings.setTexture(name, texture, sampler: sampler));

  /// Reads back a previously-set texture, or `null`.
  gpu.Texture? getTexture(String name) => _bindings.getTexture(name);

  /// The rectangle it covers, in the texture's coordinates.
  ({Vector2 min, Vector2 max}) get bounds => _bounds ??= _measure();
  ({Vector2 min, Vector2 max})? _bounds;

  ({Vector2 min, Vector2 max}) _measure() {
    var minX = double.infinity, minY = double.infinity;
    var maxX = double.negativeInfinity, maxY = double.negativeInfinity;
    final positions = _mesh.positions;
    final point = Vector3.zero();
    for (var i = 0; i + 2 < positions.length; i += 3) {
      point.setValues(positions[i], positions[i + 1], positions[i + 2]);
      _transform.transform3(point);
      minX = math.min(minX, point.x);
      minY = math.min(minY, point.y);
      maxX = math.max(maxX, point.x);
      maxY = math.max(maxY, point.y);
    }
    return (min: Vector2(minX, minY), max: Vector2(maxX, maxY));
  }

  // Set by the texture it is added to, to bake its pages again.
  @internal
  void Function(({Vector2 min, Vector2 max}) bounds)? onChange;

  void _change(void Function() apply) {
    final notify = onChange;
    final before = notify == null ? null : bounds;
    apply();
    if (notify == null) return;
    notify(before!);
    notify(bounds);
  }

  /// The layers it writes in a texture of [layerCount].
  @internal
  Iterable<int> layersOf(int layerCount) =>
      layers ??
      Iterable.generate(
        layerTextures.isEmpty
            ? layerCount
            : math.min(layerTextures.length, layerCount),
      );

  /// Its vertices as the draw's vertex stage reads them, uploaded once.
  @internal
  VirtualTextureDrawBuffers get buffers => _buffers ??= _upload();
  VirtualTextureDrawBuffers? _buffers;

  /// Forgets the uploaded vertices, whose GPU context is gone.
  @internal
  void dropBuffers() => _buffers = null;

  VirtualTextureDrawBuffers _upload() {
    const stride = 9;
    final count = _mesh.vertexCount;
    final vertices = Float32List(count * stride);
    final texCoords = _mesh.texCoords;
    final colors = _mesh.colors;
    for (var i = 0; i < count; i++) {
      final at = i * stride;
      vertices.setRange(at, at + 3, _mesh.positions, i * 3);
      if (texCoords != null) {
        vertices.setRange(at + 3, at + 5, texCoords, i * 2);
      }
      if (colors != null) {
        vertices.setRange(at + 5, at + 9, colors, i * 4);
      } else {
        vertices.fillRange(at + 5, at + 9, 1);
      }
    }
    final indices = Uint32List.fromList(
      _mesh.indices ?? List.generate(count, (i) => i),
    );
    gpu.BufferView upload(TypedData data) => gpu.BufferView(
      gpu.gpuContext.createDeviceBufferWithCopy(ByteData.sublistView(data)),
      offsetInBytes: 0,
      lengthInBytes: data.lengthInBytes,
    );
    return VirtualTextureDrawBuffers(
      upload(vertices),
      count,
      upload(indices),
      indices.length,
    );
  }

  /// The shader it draws with.
  @internal
  gpu.Shader get activeShader =>
      shader ?? baseShaderLibrary['VirtualTextureDrawFragment']!;

  /// The app's uniforms and textures for [shader].
  @internal
  ShaderUniformBindings get bindings => _bindings;
}

/// A [VirtualTextureDraw]'s vertices on the GPU.
@internal
class VirtualTextureDrawBuffers {
  const VirtualTextureDrawBuffers(
    this.vertices,
    this.vertexCount,
    this.indices,
    this.indexCount,
  );

  final gpu.BufferView vertices;
  final int vertexCount;
  final gpu.BufferView indices;
  final int indexCount;
}
