import 'package:vector_math/vector_math.dart';

/// What the surface cache draws over the lit image, for tuning it.
/// {@category Lighting and environment}
enum SurfaceCacheDebugView {
  /// The lit image.
  off,

  /// The indirect light each pixel receives, before the surface's color.
  irradiance,

  /// Each patch in a color of its own, magenta where a surface has none. Along
  /// the bottom, the memory they share: green for live patches, red for
  /// dropped ones not yet reclaimed.
  patches,

  /// The cascade each surface reads, blue for the finest to red for the
  /// coarsest. Dark blue beyond them all.
  cascades,

  /// The light of each patch before the filters.
  unfiltered,

  /// How many rays each patch averages, red for a new patch to green for a
  /// settled one.
  settled,
}

/// Settings of [GlobalIlluminationTechnique.surfaceCache], reached through
/// [GlobalIlluminationSettings.surfaceCache].
///
/// The cache divides surfaces into square patches, each holding the light
/// that arrives there. Patches lie in cascades, boxes centered on the camera
/// that double in size and in patch size, so detail is spent up close. Every
/// patch traces a few rays per frame, and the light they find includes what
/// the cache holds where they land, which adds up to many bounces over a few
/// frames. The screen reads the patches at a quarter of its resolution, so the
/// cost follows the number of patches more than that of pixels.
///
/// A patch cut by a thin wall holds the light of the side the camera sees.
/// Smaller patches keep the two sides further apart.
/// {@category Lighting and environment}
class SurfaceCacheSettings {
  static double _inRange(double value, String name, double low, double high) {
    if (!(value >= low && value <= high)) {
      throw ArgumentError.value(value, name, 'must be in $low..$high');
    }
    return value;
  }

  static int _intInRange(int value, String name, int low, int high) {
    if (value < low || value > high) {
      throw ArgumentError.value(value, name, 'must be in $low..$high');
    }
    return value;
  }

  /// The world-space edge length of the finest cascade's box. Each further
  /// cascade is twice as large. A patch of the finest cascade measures [size]
  /// over [resolution].
  double get size => _size;
  double _size = 8.0;
  set size(double value) {
    if (!(value > 0.0 && value.isFinite)) {
      throw ArgumentError.value(value, 'size', 'must be positive and finite');
    }
    _size = value;
  }

  /// Patches along the edge of each cascade's box, an even number from 8 to
  /// 64. The cache takes 64 bytes of GPU memory per cascade for the cube of
  /// this, 2 MB at 32 and 16 MB at 64.
  int get resolution => _resolution;
  int _resolution = 32;
  set resolution(int value) {
    _intInRange(value, 'resolution', 8, 64);
    if (value.isOdd) {
      throw ArgumentError.value(value, 'resolution', 'must be even');
    }
    _resolution = value;
  }

  /// How many cascades surround the camera, from 1 to 8. Surfaces beyond the
  /// last one are lit by the environment.
  int get cascadeCount => _cascadeCount;
  int _cascadeCount = 5;
  set cascadeCount(int value) =>
      _cascadeCount = _intInRange(value, 'cascadeCount', 1, 8);

  /// The world-space point the cascades center on, or null for the camera.
  /// An orbiting view of one object keeps its patches when this is set to
  /// the object.
  Vector3? focus;

  /// Rays a patch traces per frame, from 1 to 64. Patches the camera does not
  /// see trace on every fourth frame once they have settled.
  int get raysPerPatch => _raysPerPatch;
  int _raysPerPatch = 4;
  set raysPerPatch(int value) =>
      _raysPerPatch = _intInRange(value, 'raysPerPatch', 1, 64);

  /// How many times as many rays a new patch traces, from 1 to 16, so newly
  /// seen surfaces settle fast. A patch never traces more than 64 per frame.
  int get warmUpRayMultiplier => _warmUpRayMultiplier;
  int _warmUpRayMultiplier = 8;
  set warmUpRayMultiplier(int value) =>
      _warmUpRayMultiplier = _intInRange(value, 'warmUpRayMultiplier', 1, 16);

  /// The most rays traced per frame, from 1024 to 1048576, which bounds the
  /// cost of a view full of new patches. Settled ones use far fewer. Can be
  /// changed from frame to frame up to 131072. A larger budget than any before
  /// it starts the cache over.
  int get maxRaysPerFrame => _maxRaysPerFrame;
  int _maxRaysPerFrame = 65536;
  set maxRaysPerFrame(int value) =>
      _maxRaysPerFrame = _intInRange(value, 'maxRaysPerFrame', 1024, 1 << 20);

  /// The most patches the cache holds, a power of two from 4096 to 262144.
  /// Each takes about 180 bytes of GPU memory. Patches nothing asks for are
  /// dropped sooner as it fills up.
  int get maxPatches => _maxPatches;
  int _maxPatches = 32768;
  set maxPatches(int value) {
    _intInRange(value, 'maxPatches', 4096, 1 << 18);
    if (value & (value - 1) != 0) {
      throw ArgumentError.value(value, 'maxPatches', 'must be a power of two');
    }
    _maxPatches = value;
  }

  /// Whether light bounces more than once. Off, surfaces receive only light
  /// from emitters, the sky, and directly lit surfaces.
  bool multiBounce = true;

  /// Whether surfaces the camera has not seen get patches where rays land on
  /// them, so further bounces off them are not lost. Costs the rays of those
  /// patches.
  bool bouncePatchAllocation = true;

  /// How slowly a settled patch follows changes in the light, from 0 to 1.
  /// Higher is steadier. A patch that finds the light has changed catches up
  /// faster by itself.
  double get temporalSmoothing => _temporalSmoothing;
  double _temporalSmoothing = 0.8;
  set temporalSmoothing(double value) =>
      _temporalSmoothing = _inRange(value, 'temporalSmoothing', 0.0, 1.0);

  /// How many frames share one update of the patches, from 1 to 4. The screen
  /// still reads them in every frame.
  ///
  /// At 2 the rays cost half as much on average, and light takes twice as many
  /// frames to settle. A change of the light always updates them at once.
  int get updateInterval => _updateInterval;
  int _updateInterval = 1;
  set updateInterval(int value) =>
      _updateInterval = _intInRange(value, 'updateInterval', 1, 4);

  /// The most boxes of the traced scene a ray visits, or 0 for no limit.
  ///
  /// The slowest ray holds up all others, so in a dense scene such as a forest
  /// a few of them take most of the time. A ray that runs out keeps the nearest
  /// hit so far, or sees the sky, so a low limit lets light leak in.
  int get maxRaySteps => _maxRaySteps;
  int _maxRaySteps = 0;
  set maxRaySteps(int value) =>
      _maxRaySteps = _intInRange(value, 'maxRaySteps', 0, 1 << 20);

  /// Neighboring patches averaged into each patch, from 0 for none to 32.
  int get spatialSampleCount => _spatialSampleCount;
  int _spatialSampleCount = 8;
  set spatialSampleCount(int value) =>
      _spatialSampleCount = _intInRange(value, 'spatialSampleCount', 0, 32);

  /// How far those neighbors lie, in patches, from 0 to 8. Only patches that
  /// adjoin are averaged, so past 2 more of the samples go unused.
  double get spatialRadius => _spatialRadius;
  double _spatialRadius = 1.5;
  set spatialRadius(double value) =>
      _spatialRadius = _inRange(value, 'spatialRadius', 0.0, 8.0);

  /// Whether the filtered light is also blended over a few frames.
  bool temporalPostFiltering = true;

  /// Patches read around each pixel, from 0 to 16, which hides the borders
  /// between patches. At 0 a pixel reads only its own.
  int get lookupSampleCount => _lookupSampleCount;
  int _lookupSampleCount = 8;
  set lookupSampleCount(int value) =>
      _lookupSampleCount = _intInRange(value, 'lookupSampleCount', 0, 16);

  /// Smoothing passes over the screen after the patches are read, from 0 to
  /// 5. Each reaches twice as far as the one before it.
  int get denoisePassCount => _denoisePassCount;
  int _denoisePassCount = 3;
  set denoisePassCount(int value) =>
      _denoisePassCount = _intInRange(value, 'denoisePassCount', 0, 5);

  /// The resolution the cache is read at along each axis, as a fraction of
  /// the view's, from 0.25 to 1. The lit surfaces fill in the rest, following
  /// their depth and normals. Some debug views draw at full resolution.
  double get resolutionScale => _resolutionScale;
  double _resolutionScale = 0.25;
  set resolutionScale(double value) =>
      _resolutionScale = _inRange(value, 'resolutionScale', 0.25, 1.0);

  /// Draws the state of the cache over the image.
  SurfaceCacheDebugView debugView = SurfaceCacheDebugView.off;
}
