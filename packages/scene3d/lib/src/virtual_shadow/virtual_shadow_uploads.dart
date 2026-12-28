import 'dart:typed_data';

import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

import 'package:scene3d/src/render/frame_transients.dart'
    show rendererSubmissions;

class _Upload {
  _Upload(this.texture);

  final gpu.Texture texture;

  /// The last submission that may read it, or null while more may follow.
  int? lastUse;
}

/// Host-visible textures written by the CPU and read by the GPU, reused once no
/// submission can read them.
class VirtualShadowUploads {
  final List<_Upload> _uploads = [];

  /// Lets go of what was handed out so far. Only work recorded until now may
  /// read it.
  void recycle() {
    // What is recorded but not submitted goes out with the next submission.
    final last = rendererSubmissions.latestSubmission + 1;
    for (final upload in _uploads) {
      upload.lastUse ??= last;
    }
  }

  /// A texture of [width] by [height] that holds [data].
  gpu.Texture upload(
    TypedData data,
    int width,
    int height,
    gpu.PixelFormat format,
  ) {
    final completed = rendererSubmissions.completedThrough;
    _Upload? found;
    for (final upload in _uploads) {
      final texture = upload.texture;
      final lastUse = upload.lastUse;
      if (lastUse != null &&
          lastUse <= completed &&
          texture.width == width &&
          texture.height == height &&
          texture.format == format) {
        found = upload;
        break;
      }
    }
    if (found == null) {
      found = _Upload(
        gpu.gpuContext.createTexture(
          gpu.StorageMode.hostVisible,
          width,
          height,
          format: format,
          enableRenderTargetUsage: false,
        ),
      );
      _uploads.add(found);
    }
    found.lastUse = null;
    debugCountTraffic('upload shadow tables', data.lengthInBytes);
    return found.texture..overwrite(ByteData.sublistView(data));
  }

  /// Releases the textures.
  void dispose() {
    for (final upload in _uploads) {
      gpu.gpuHost.releaseTexture(upload.texture);
    }
    _uploads.clear();
  }
}
