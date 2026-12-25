import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/readback_ring.dart';
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show encodeVirtualTextureFeedback;
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/viewport_camera.dart';
import 'package:scene3d/src/virtual_texture/runtime_virtual_texture.dart';
import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// How a [Scene] finds out which pages of its runtime virtual textures are on
/// screen. Reached through `Scene.virtualTextureFeedback`.
///
/// Each view draws the surfaces that read a [RuntimeVirtualTexture] once more
/// into a small target, where every pixel writes the page it wants. The CPU
/// reads that back a few frames later without waiting for it, and the textures
/// bake what is missing. It works for any surface, since the material's own
/// lookup decides. A scene with no such texture bound does none of this.
/// {@category Rendering}
class VirtualTextureFeedback {
  /// Whether views ask for pages. When false, textures keep what they have and
  /// bake only what `RuntimeVirtualTexture.requestRegion` asks for.
  bool enabled = true;

  /// How many screen pixels a feedback pixel spans a side. Higher is cheaper
  /// and slower to notice small surfaces. The sampled spot moves every frame,
  /// so each is found within a few.
  int get pixelSpacing => _pixelSpacing;
  int _pixelSpacing = 8;
  set pixelSpacing(int value) {
    if (value < 1) throw RangeError.range(value, 1, null, 'pixelSpacing');
    _pixelSpacing = value;
  }

  /// Draws the feedback once every this many frames.
  int get frameInterval => _frameInterval;
  int _frameInterval = 1;
  set frameInterval(int value) {
    if (value < 1) throw RangeError.range(value, 1, null, 'frameInterval');
    _frameInterval = value;
  }

  /// How many readbacks each view may be waiting for. A frame past that skips
  /// its feedback.
  int get maxInFlight => _maxInFlight;
  int _maxInFlight = 3;
  set maxInFlight(int value) {
    if (value < 1) throw RangeError.range(value, 1, null, 'maxInFlight');
    _maxInFlight = value;
  }

  /// Whether the rest of the scene is drawn too, so hidden surfaces ask for
  /// nothing. Turning it off saves drawing the scene's geometry again and
  /// spends pool space on what is out of sight.
  bool occlusion = true;

  final Map<int, _ViewFeedback> _views = {};
  int _frame = 0;

  /// Bakes what earlier frames asked for. Called once a frame, before any view
  /// draws.
  @internal
  void beginFrame() {
    if (!RuntimeVirtualTexture.anyBound) return;
    _frame++;
    RuntimeVirtualTexture.updateBound();
  }

  /// The pass for one view, or null when this frame needs none.
  @internal
  RenderGraphPass? passFor({
    required int viewIndex,
    required Camera camera,
    required RenderScene renderScene,
    required Size2D dimensions,
    required Vector3 cameraForward,
    required int layerMask,
    required List<Plane> cullingPlanes,
    required Frustum? cullingFrustum,
  }) {
    if (!enabled ||
        !RuntimeVirtualTexture.anyBound ||
        _frame % _frameInterval != 0) {
      return null;
    }
    return _VirtualTextureFeedbackPass(
      this,
      _views[viewIndex] ??= _ViewFeedback(),
      camera: camera,
      renderScene: renderScene,
      dimensions: dimensions,
      cameraForward: cameraForward,
      layerMask: layerMask,
      cullingPlanes: cullingPlanes,
      cullingFrustum: cullingFrustum,
      primaryView: viewIndex >= 0,
    );
  }

  /// Hands each page in [pixels] to its texture. A pixel is the texture's id,
  /// the low bytes of x and y, then their high bits and the level.
  @visibleForTesting
  static void decode(Uint8List pixels) {
    // A view of whole pixels needs an aligned offset.
    final aligned = pixels.offsetInBytes % 4 == 0
        ? pixels
        : Uint8List.fromList(pixels);
    final words = Uint32List.sublistView(
      aligned,
      0,
      aligned.length - aligned.length % 4,
    );
    final seen = <int>{};
    var previous = 0;
    for (final word in words) {
      // Neighbors mostly want the same page.
      if (word == previous) continue;
      previous = word;
      if (word & 0xff == 0 || !seen.add(word)) continue;
      final high = word >> 24;
      RuntimeVirtualTexture.withId(word & 0xff)?.requestPage(
        VirtualTexturePage(
          high >> 4,
          ((word >> 8) & 0xff) | ((high & 3) << 8),
          ((word >> 16) & 0xff) | (((high >> 2) & 3) << 8),
        ),
      );
    }
  }

  /// Drops readbacks still on their way and releases the targets.
  @internal
  void dispose() {
    for (final view in _views.values) {
      view.dispose();
    }
    _views.clear();
  }
}

/// A feedback texture and its depth attachment.
///
/// Backends cache a framebuffer per color texture (flutter/flutter#192538), so
/// a kept texture has to keep the depth it was first drawn with too.
class _FeedbackTarget {
  _FeedbackTarget(int width, int height, gpu.PixelFormat depthFormat)
    : color = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        width,
        height,
        format: gpu.PixelFormat.r8g8b8a8UNormInt,
        enableRenderTargetUsage: true,
        enableShaderReadUsage: true,
      ),
      depth = gpu.gpuContext.createTexture(
        gpu.StorageMode.deviceTransient,
        width,
        height,
        format: depthFormat,
        enableRenderTargetUsage: true,
        enableShaderReadUsage: false,
      );

  final gpu.Texture color;
  final gpu.Texture depth;

  bool fits(int width, int height, gpu.PixelFormat? depthFormat) =>
      color.width == width &&
      color.height == height &&
      depth.format == depthFormat;

  void release() {
    gpu.gpuHost.releaseTexture(color);
    gpu.gpuHost.releaseTexture(depth);
  }
}

/// One view's feedback targets, each busy until its readback lands.
class _ViewFeedback {
  final List<_FeedbackTarget> _free = [];
  int _width = 0;
  int _height = 0;
  gpu.PixelFormat? _depthFormat;
  GpuReadbackRing? _ring;
  bool _isDisposed = false;

  _FeedbackTarget? acquire(
    int width,
    int height,
    gpu.PixelFormat depthFormat,
    int maxInFlight,
  ) {
    if (width != _width || height != _height || depthFormat != _depthFormat) {
      _releaseFree();
      _width = width;
      _height = height;
      _depthFormat = depthFormat;
      _ring?.dispose();
      _ring = null;
    }
    final ring = _ring;
    if (ring == null || ring.maxInFlight != maxInFlight) {
      ring?.dispose();
      _ring = GpuReadbackRing(
        byteLength: width * height * 4,
        maxInFlight: maxInFlight,
        onData: (bytes, _) => VirtualTextureFeedback.decode(bytes),
      );
    }
    if (_ring!.inFlightCount >= maxInFlight) return null;
    if (_free.isNotEmpty) return _free.removeLast();
    return _FeedbackTarget(width, height, depthFormat);
  }

  void read(_FeedbackTarget target, int frame) {
    _ring!.requestCustom(() async {
      try {
        return await gpu.readTextureAsync(target.color);
      } finally {
        if (_isDisposed || !target.fits(_width, _height, _depthFormat)) {
          target.release();
        } else {
          _free.add(target);
        }
      }
    }, frameIndex: frame);
  }

  void dispose() {
    _isDisposed = true;
    _ring?.dispose();
    _releaseFree();
  }

  void _releaseFree() {
    for (final target in _free) {
      target.release();
    }
    _free.clear();
  }
}

/// Draws the scene's geometry once more, small, to collect the page requests.
// TODO(flutter-gpu-fragment-storage): once flutter_gpu can bind writable
// storage buffers to fragment shaders, let the color pass write the requests
// while it shades and drop this pass there. That also needs early depth tests
// forced on, so hidden pixels ask for nothing, and a buffer readback. Keep the
// pass for backends without fragment storage writes, such as WebGL2.
class _VirtualTextureFeedbackPass extends RenderGraphPass {
  _VirtualTextureFeedbackPass(
    this._settings,
    this._view, {
    required this.camera,
    required this.renderScene,
    required this.dimensions,
    required this.cameraForward,
    required this.layerMask,
    required this.cullingPlanes,
    required this.cullingFrustum,
    required this.primaryView,
  });

  final VirtualTextureFeedback _settings;
  final _ViewFeedback _view;
  final Camera camera;
  final RenderScene renderScene;
  final Size2D dimensions;
  final Vector3 cameraForward;
  final int layerMask;
  final List<Plane> cullingPlanes;
  final Frustum? cullingFrustum;
  final bool primaryView;

  @override
  String get name => 'VirtualTextureFeedback';

  @override
  void execute(RenderGraphContext context) {
    final spacing = _settings._pixelSpacing;
    final width = math.max((dimensions.width / spacing).ceil(), 1);
    final height = math.max((dimensions.height / spacing).ceil(), 1);
    final raster = depthRasterOf(camera);
    final target = _view.acquire(
      width,
      height,
      raster.depthStencilFormat,
      _settings._maxInFlight,
    );
    if (target == null) return;
    // Its own command buffer, since it has to be submitted before the read.
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final renderPass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(texture: target.color, clearValue: Vector4.zero()),
        depthStencilAttachment: gpu.DepthStencilAttachment(
          texture: target.depth,
          depthClearValue: raster.clearDepth,
        ),
      ),
    );
    // A different spot of each feedback pixel's block every frame.
    final frame = _settings._frame;
    final jitter = Vector2(
      (2 * _halton(frame % 64 + 1, 2) - 1) / width,
      (2 * _halton(frame % 64 + 1, 3) - 1) / height,
    );
    final cameraTransform =
        Matrix4.translationValues(jitter.x, jitter.y, 0) *
                rasterViewTransformOf(camera, dimensions)
            as Matrix4;
    encodeVirtualTextureFeedback(
      renderPass,
      transientsBuffer: context.transientsBuffer,
      renderScene: renderScene,
      cameraTransform: cameraTransform,
      frustum: cullingFrustum ?? cullingFrustumOf(camera, dimensions),
      raster: raster,
      cameraPosition: camera.position,
      cameraForward: cameraForward,
      feedback: Float32List(4)
        ..[0] = dimensions.width / width
        ..[1] = (frame % 64).toDouble(),
      layerMask: layerMask,
      cullingPlanes: cullingPlanes,
      occlusion: _settings.occlusion,
      primaryView: primaryView,
    );
    rendererSubmissions.submit(commandBuffer);
    _view.read(target, frame);
  }

  static double _halton(int index, int base) {
    var result = 0.0;
    var fraction = 1.0;
    for (var i = index; i > 0; i ~/= base) {
      fraction /= base;
      result += fraction * (i % base);
    }
    return result;
  }
}
