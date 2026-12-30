import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/surface_cache.dart'
    show surfaceCacheLightChange;
import 'package:scene3d/src/render/surface_cache_binding.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

void main() {
  test('a scene uses the irradiance field unless asked otherwise', () {
    final settings = GlobalIlluminationSettings();
    expect(settings.enabled, isFalse);
    expect(settings.technique, GlobalIlluminationTechnique.irradianceField);
    expect(settings.surfaceCache.debugView, SurfaceCacheDebugView.off);
  });

  test('only the surface cache depends on compute', () {
    expect(GlobalIlluminationTechnique.irradianceField.isSupported, isTrue);
    if (!gpu.supportsCompute) {
      expect(GlobalIlluminationTechnique.surfaceCache.isSupported, isFalse);
    }
  });

  test('settings out of range are refused and leave the old value', () {
    final cache = SurfaceCacheSettings();
    for (final set in <void Function()>[
      () => cache.size = 0,
      () => cache.size = double.nan,
      () => cache.size = double.infinity,
      () => cache.resolution = 66,
      () => cache.resolution = 33,
      () => cache.cascadeCount = 0,
      () => cache.cascadeCount = 9,
      () => cache.updateInterval = 0,
      () => cache.updateInterval = 5,
      () => cache.raysPerPatch = 0,
      () => cache.raysPerPatch = 65,
      () => cache.warmUpRayMultiplier = 0,
      () => cache.maxPatches = 5000,
      () => cache.maxPatches = 1 << 19,
      () => cache.temporalSmoothing = -0.1,
      () => cache.temporalSmoothing = double.nan,
      () => cache.spatialSampleCount = 33,
      () => cache.spatialRadius = -1,
      () => cache.lookupSampleCount = 17,
      () => cache.denoisePassCount = 6,
      () => cache.resolutionScale = 0,
    ]) {
      expect(set, throwsArgumentError);
    }
    expect(cache.size, 8);
    expect(cache.resolution, 32);
    expect(cache.raysPerPatch, 4);
    expect(cache.maxPatches, 32768);
    cache
      ..raysPerPatch = 64
      ..maxPatches = 1 << 18
      ..resolutionScale = 1;
    expect(cache.raysPerPatch, 64);
  });

  test('the reduced screen keeps rows a buffer copy takes', () {
    expect(surfaceCacheResolution(const Size2D(1920, 1080), 0.25), (480, 270));
    expect(surfaceCacheResolution(const Size2D(1000, 700), 0.5), (512, 350));
    expect(surfaceCacheResolution(const Size2D(1, 1), 0.25), (32, 1));
  });

  test('a light change counts by its share of the light', () {
    const sun = [10.0, 0.0, -1.0, 0.0];
    const torch = [0.5, 2.0, 1.0, 0.0];
    double change(List<List<double>> now) =>
        surfaceCacheLightChange(const [sun, torch], now);
    expect(change(const [sun, torch]), 0);
    // The torch goes out.
    expect(
      change(const [
        sun,
        [0.0, 2.0, 1.0, 0.0],
      ]),
      closeTo(0.5 / 10.5, 1e-9),
    );
    // The sun jumps, which cannot change more light than it gives.
    expect(
      change(const [
        [10.0, 5.0, 0.0, 0.0],
        torch,
      ]),
      closeTo(10 / 10.5, 1e-9),
    );
    expect(change(const [sun]), 1);
    expect(surfaceCacheLightChange(const [], const []), 0);
  });

  test('rays have no limit unless one is set', () {
    final settings = SurfaceCacheSettings();
    expect(settings.maxRaySteps, 0);
    settings.maxRaySteps = 256;
    expect(settings.maxRaySteps, 256);
    expect(() => settings.maxRaySteps = -1, throwsA(isA<Error>()));
  });
}
