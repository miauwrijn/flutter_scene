import 'dart:typed_data';

import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/scene_pass.dart'
    show kSceneColorBlackboardKey;
import 'package:scene3d/src/render/temporal_anti_aliasing.dart';
import 'package:scene3d/src/render/velocity_pass.dart'
    show kVelocityBlackboardKey;
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:vector_math/vector_math.dart';
import 'package:scene3d/src/render/uniform_slots.dart';

final gpu.SamplerOptions _nearestClamp = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.nearest,
  magFilter: gpu.MinMagFilter.nearest,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);

final gpu.SamplerOptions _linearClamp = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.linear,
  magFilter: gpu.MinMagFilter.linear,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);

// Fullscreen NDC triangles for the TAA resolve.
final gpu.DeviceBuffer _taaFullscreenBuffer = gpu.gpuContext
    .createDeviceBufferWithCopy(
      ByteData.sublistView(
        Float32List.fromList(<double>[
          -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
          -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
        ]),
      ),
    );
final gpu.BufferView _taaFullscreenView = gpu.BufferView(
  _taaFullscreenBuffer,
  offsetInBytes: 0,
  lengthInBytes: 6 * 2 * 4,
);

/// Persistent state of the temporal anti-aliasing history across frames.
class TaaHistoryState {
  gpu.Texture? _historyA;
  gpu.Texture? _historyB;
  gpu.Texture? _previousLinearDepth;
  bool _historyIsA = true;
  int _width = 0;
  int _height = 0;
  bool _hasHistory = false;

  Matrix4? previousViewTransform;

  /// Frames this history has rendered, which indexes the jitter sequence.
  int frameIndex = 0;
  Vector2 previousJitterNdc = Vector2.zero();
  Vector2 previousJitterUv = Vector2.zero();

  gpu.Texture get currentHistory => _historyIsA ? _historyA! : _historyB!;
  gpu.Texture get writeHistory => _historyIsA ? _historyB! : _historyA!;
  // When the pool handed out the depth of the last frame, or null where it is a
  // copy of our own.
  int? _depthHandedOut;
  bool _copiesDepth = false;

  /// The depth of the last frame, or null without one.
  gpu.Texture? previousLinearDepth(TransientTexturePool pool) {
    final depth = _previousLinearDepth;
    if (depth == null || _depthHandedOut == null) return depth;
    final handedOut = pool.handedOut(depth);
    if (handedOut == _depthHandedOut) return depth;
    // Another view of this size draws into the same texture.
    if (handedOut != null) _copiesDepth = true;
    _previousLinearDepth = null;
    return null;
  }

  /// Remembers [depth] for the next frame. The pool draws the next frame into
  /// another texture, so this one keeps what it holds. Returns the texture to
  /// copy it into where that does not go, or null.
  gpu.Texture? keepDepth(TransientTexturePool pool, gpu.Texture depth) {
    final handedOut = pool.framesInFlight > 1 && !_copiesDepth
        ? pool.handedOut(depth)
        : null;
    if (handedOut != null) {
      if (_depthHandedOut == null && _previousLinearDepth != null) {
        gpu.gpuHost.releaseTexture(_previousLinearDepth!);
      }
      _previousLinearDepth = depth;
      _depthHandedOut = handedOut;
      return null;
    }
    if (_depthHandedOut != null) _previousLinearDepth = null;
    _depthHandedOut = null;
    return _previousLinearDepth ??= gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      _width,
      _height,
      format: gpu.PixelFormat.r32Float,
      enableRenderTargetUsage: true,
      enableShaderReadUsage: true,
    );
  }

  bool get hasHistory => _hasHistory;

  void ensureSize(int width, int height) {
    if (_width == width && _height == height && _historyA != null) return;
    _width = width;
    _height = height;
    _historyA = gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      width,
      height,
      format: gpu.PixelFormat.r16g16b16a16Float,
      enableRenderTargetUsage: true,
      enableShaderReadUsage: true,
    );
    _historyB = gpu.gpuContext.createTexture(
      gpu.StorageMode.devicePrivate,
      width,
      height,
      format: gpu.PixelFormat.r16g16b16a16Float,
      enableRenderTargetUsage: true,
      enableShaderReadUsage: true,
    );
    if (_previousLinearDepth case final copy? when _depthHandedOut == null) {
      gpu.gpuHost.releaseTexture(copy);
    }
    _previousLinearDepth = null;
    _historyIsA = true;
    _hasHistory = false;
  }

  void finishResolve() {
    _historyIsA = !_historyIsA;
    _hasHistory = true;
  }

  void invalidate() {
    _hasHistory = false;
  }

  void dispose() {
    _historyA = null;
    _historyB = null;
    _previousLinearDepth = null;
    _hasHistory = false;
    _width = 0;
    _height = 0;
  }
}

/// Render-graph pass resolving temporal anti-aliasing on HDR scene color.
class TaaPass extends RenderGraphPass {
  TaaPass({
    required this.dimensions,
    required this.settings,
    required this.state,
    required this.currentToPreviousViewProjection,
    required this.projection,
    required this.currentJitterNdc,
    required this.previousJitterNdc,
  });

  final Size2D dimensions;
  final TemporalAntiAliasingSettings settings;
  final TaaHistoryState state;
  final Matrix4 currentToPreviousViewProjection;
  final ProjectionParams projection;
  final Vector2 currentJitterNdc;
  final Vector2 previousJitterNdc;

  static final gpu.Shader _vertexShader =
      baseShaderLibrary['FullscreenVertex']!;
  static final gpu.Shader _sharpening = baseShaderLibrary['TaaFragment']!;
  static final gpu.Shader _unsharpened =
      baseShaderLibrary['TaaUnsharpenedFragment']!;

  @override
  String get name => 'TaaPass';

  @override
  void execute(RenderGraphContext context) {
    final currentColor = context.blackboard.get<gpu.Texture>(
      kSceneColorBlackboardKey,
    );
    final depthNormal = context.blackboard.get<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    if (currentColor == null || depthNormal == null) return;

    final width = dimensions.width.toInt();
    final height = dimensions.height.toInt();
    state.ensureSize(width, height);

    final velocityTexture = context.blackboard.get<gpu.Texture>(
      kVelocityBlackboardKey,
    );
    final velocity = velocityTexture ?? depthNormal;

    final writeHistory = state.writeHistory;
    final readHistory = state.hasHistory ? state.currentHistory : currentColor;
    final prevDepth =
        state.previousLinearDepth(context.texturePool) ?? depthNormal;

    // The rest of the frame reads this one, the next frame the unsharpened
    // history. They are the same without sharpening.
    final sharpens = settings.sharpness > 0;
    final fragmentShader = sharpens ? _sharpening : _unsharpened;
    final sharpenedColor = sharpens
        ? context.texturePool.acquireScoped(
            TransientTextureDescriptor.color(
              width: width,
              height: height,
              format: gpu.PixelFormat.r16g16b16a16Float,
            ),
          )
        : writeHistory;

    final commandBuffer = context.beginCommandBuffer();
    final renderPass = commandBuffer.createRenderPass(
      gpu.RenderTarget(
        colorAttachments: [
          for (final texture in {sharpenedColor, writeHistory})
            gpu.ColorAttachment(
              texture: texture,
              loadAction: gpu.LoadAction.clear,
              clearValue: Vector4.zero(),
            ),
        ],
      ),
    );

    renderPass.setColorBlendEnable(false);
    if (sharpens) {
      renderPass.setColorBlendEnable(false, colorAttachmentIndex: 1);
    }
    renderPass.setCullMode(gpu.CullMode.none);
    renderPass.setPrimitiveType(gpu.PrimitiveType.triangle);
    renderPass.bindPipeline(resolvePipeline(_vertexShader, fragmentShader));
    bindVertexBufferCompat(renderPass, _taaFullscreenView, 6);

    final infoData = Float32List(36);
    infoData.setRange(0, 16, currentToPreviousViewProjection.storage);
    infoData[16] = projection.scaleX;
    infoData[17] = projection.scaleY;
    infoData[18] = projection.far;
    infoData[19] = projection.near;
    infoData[20] = currentJitterNdc.x;
    infoData[21] = currentJitterNdc.y;
    infoData[22] = previousJitterNdc.x;
    infoData[23] = previousJitterNdc.y;
    infoData[24] = state.hasHistory ? settings.minimumCurrentWeight : 1.0;
    infoData[25] = settings.varianceGamma;
    infoData[26] = settings.sharpness;
    infoData[27] = (settings.objectMotion && velocityTexture != null)
        ? 1.0
        : 0.0;
    infoData[28] = width.toDouble();
    infoData[29] = height.toDouble();
    infoData[30] = 1.0 / width;
    infoData[31] = 1.0 / height;
    infoData[32] = projection.offsetX;
    infoData[33] = projection.offsetY;
    infoData[34] = projection.orthographicFlag;

    renderPass.bindUniform(
      fragmentShader.cachedUniformSlot('TaaInfo'),
      context.transientsBuffer.emplace(ByteData.sublistView(infoData)),
    );

    renderPass.bindTexture(
      fragmentShader.cachedUniformSlot('current_color'),
      currentColor,
      sampler: _nearestClamp,
    );
    renderPass.bindTexture(
      fragmentShader.cachedUniformSlot('history_color'),
      readHistory,
      sampler: _linearClamp,
    );
    renderPass.bindTexture(
      fragmentShader.cachedUniformSlot('velocity_texture'),
      velocity,
      sampler: _nearestClamp,
    );
    renderPass.bindTexture(
      fragmentShader.cachedUniformSlot('current_depth'),
      depthNormal,
      sampler: _nearestClamp,
    );
    renderPass.bindTexture(
      fragmentShader.cachedUniformSlot('previous_depth'),
      prevDepth,
      sampler: _nearestClamp,
    );

    drawCompat(renderPass, 6);

    final prevDepthTexture = state.keepDepth(context.texturePool, depthNormal);
    if (prevDepthTexture != null) {
      final depthCopyPass = commandBuffer.createRenderPass(
        gpu.RenderTarget.singleColor(
          gpu.ColorAttachment(
            texture: prevDepthTexture,
            loadAction: gpu.LoadAction.clear,
            clearValue: Vector4.zero(),
          ),
        ),
      );
      depthCopyPass.setColorBlendEnable(false);
      depthCopyPass.setCullMode(gpu.CullMode.none);
      depthCopyPass.setPrimitiveType(gpu.PrimitiveType.triangle);
      final copyPipeline = resolvePipeline(
        _vertexShader,
        baseShaderLibrary['CopyFragment']!,
      );
      depthCopyPass.bindPipeline(copyPipeline);
      bindVertexBufferCompat(depthCopyPass, _taaFullscreenView, 6);
      depthCopyPass.bindTexture(
        baseShaderLibrary['CopyFragment']!.cachedUniformSlot('source_texture'),
        depthNormal,
        sampler: _nearestClamp,
      );
      drawCompat(depthCopyPass, 6);
    }

    context.finishCommandBuffer(commandBuffer);
    context.texturePool.releaseScoped(currentColor);
    state.finishResolve();
    context.blackboard.set(kSceneColorBlackboardKey, sharpenedColor);
  }
}
