import 'dart:math' as math;

import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

// A reduced row is a multiple of this many half float texels, since a copy
// from a buffer wants rows of a multiple of 256 bytes.
const int _rowAlignment = 32;

/// What a lit draw needs to read the surface cache.
class SurfaceCacheBinding {
  const SurfaceCacheBinding({
    required this.texture,
    required this.width,
    required this.height,
    required this.intensity,
  });

  /// The environment's coefficient strip in rows 0 and 1, then four images of
  /// [width] by [height], two by two: the light with the view depth, and how
  /// its red, green, and blue turn with the normal.
  final gpu.Texture texture;

  /// The reduced resolution.
  final int width;
  final int height;

  /// Scales the cache's contribution to indirect diffuse.
  final double intensity;
}

/// The resolution the cache is read at for a view of [pixelSize].
(int, int) surfaceCacheResolution(Size2D pixelSize, double scale) {
  final width = math.max(1, (pixelSize.width * scale).round());
  final height = math.max(1, (pixelSize.height * scale).round());
  return ((width + _rowAlignment - 1) ~/ _rowAlignment * _rowAlignment, height);
}
