import 'dart:math' as math;
import 'dart:typed_data';

/// A height map that moves the surface of a `VirtualGeometry` in and out.
///
/// Triangles are split where the map needs more of them, so the shape is real:
/// it has an outline and casts shadows. There are two ways to use one:
///
///  * `VirtualGeometry.bake` makes it part of the mesh. Rays and the simplified
///    mesh have the shape too, and hard edges stay closed.
///  * `VirtualGeometry.displacement` splits the triangles while they are drawn.
///    It takes the memory of the map alone, however often that repeats, which
///    suits a large terrain.
///
/// ```dart
/// final wall = await VirtualGeometry.bake(
///   positions: positions,
///   normals: normals,
///   texCoords: texCoords,
///   indices: indices,
///   displacement: SurfaceDisplacement.fromRgba(
///     pixels,
///     width: 1024,
///     height: 1024,
///     scale: 0.05,
///   ),
/// );
/// ```
/// {@category Geometry}
class SurfaceDisplacement {
  /// Creates a displacement from [heights], usually 0 to 1, with the top row
  /// first.
  SurfaceDisplacement(
    this.heights, {
    required this.width,
    required this.height,
    required this.scale,
    this.middle = 0.5,
    this.repeat = 1.0,
    this.error,
    this.maxTriangles = 2000000,
  }) {
    if (width <= 0 || height <= 0 || heights.length != width * height) {
      throw ArgumentError('heights must hold a value for each pixel');
    }
    if (!scale.isFinite) {
      throw ArgumentError.value(scale, 'scale', 'must be finite');
    }
    if (!(repeat > 0.0) || !repeat.isFinite) {
      throw ArgumentError.value(repeat, 'repeat', 'must be positive');
    }
    if (error != null && !(error! > 0.0)) {
      throw ArgumentError.value(error, 'error', 'must be positive');
    }
    RangeError.checkNotNegative(maxTriangles, 'maxTriangles');
  }

  /// Creates a displacement from the red of [rgba], four bytes a pixel.
  factory SurfaceDisplacement.fromRgba(
    Uint8List rgba, {
    required int width,
    required int height,
    required double scale,
    double middle = 0.5,
    double repeat = 1.0,
    double? error,
    int maxTriangles = 2000000,
  }) {
    if (rgba.length != width * height * 4) {
      throw ArgumentError('rgba must hold four bytes for each pixel');
    }
    return SurfaceDisplacement(
      Float32List.fromList([
        for (var i = 0; i < rgba.length; i += 4) rgba[i] / 255,
      ]),
      width: width,
      height: height,
      scale: scale,
      middle: middle,
      repeat: repeat,
      error: error,
      maxTriangles: maxTriangles,
    );
  }

  /// The heights, row by row.
  final Float32List heights;

  /// The size of [heights] in pixels.
  final int width, height;

  /// How far a height of 1 lies from one of 0, in the local units of the mesh.
  /// Negative turns the map inside out.
  final double scale;

  /// The height that leaves the surface where it is.
  final double middle;

  /// How often the map repeats over a unit of the first texture channel.
  final double repeat;

  /// How far the triangles may lie from the map, in local units, or null for a
  /// fiftieth of [scale]. Only a bake uses it.
  final double? error;

  /// Splitting stops before there are more triangles than this. What was split
  /// by then follows the map less closely. Only a bake uses it.
  final int maxTriangles;

  /// The furthest that any point moves.
  late final double reach = () {
    var least = double.infinity, most = double.negativeInfinity;
    for (final height in heights) {
      least = math.min(least, height);
      most = math.max(most, height);
    }
    return math.max((least - middle).abs(), (most - middle).abs()) *
        scale.abs();
  }();

  /// How far a point moves along its normal.
  double offsetAt(double u, double v) {
    final x = u * repeat * width - 0.5, y = v * repeat * height - 0.5;
    final x0 = x.floor(), y0 = y.floor();
    final fx = x - x0, fy = y - y0;
    double at(int x, int y) => heights[(y % height) * width + x % width];
    final top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx;
    final bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx;
    return (top * (1 - fy) + bottom * fy - middle) * scale;
  }

  /// The pixels between two texture coordinates that are this far apart.
  double pixelsBetween(double du, double dv) =>
      math.max((du * repeat * width).abs(), (dv * repeat * height).abs());
}
