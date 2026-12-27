import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/generated_assets/generated_asset_lookup.dart';
import 'package:scene_core/src/generated_assets/generated_assets.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/material/shader_interface.dart'
    show markEngineShaderLibrary;

/// The engine's compute shaders (`shaders/compute.shaderbundle.json`), loaded
/// on first request and only where the device supports compute, so a device
/// without it never reads the bundle.
abstract final class EngineComputeShaders {
  static final EngineComputeBundle _shared = EngineComputeBundle._('compute');

  /// The shaders of virtual geometry, in a bundle of their own that only an app
  /// with a `VirtualGeometry` loads.
  static final EngineComputeBundle virtualGeometry = EngineComputeBundle._(
    'virtual_geometry',
  );

  /// See [EngineComputeBundle.request].
  static gpu.ShaderLibrary? request() => _shared.request();

  /// See [EngineComputeBundle.failed].
  static bool get failed => _shared.failed;

  /// See [EngineComputeBundle.pendingLoad].
  static Future<void>? get pendingLoad => _shared.pendingLoad;

  /// See [EngineComputeBundle.whenLoaded].
  static Future<void> whenLoaded() => _shared.whenLoaded();

  /// Forgets the libraries and any failure, so a test can drive the load from
  /// a known state.
  @visibleForTesting
  static void debugReset() {
    _shared._reset();
    virtualGeometry._reset();
  }
}

/// A bundle of compute shaders, loaded on first request.
final class EngineComputeBundle {
  EngineComputeBundle._(this._id);

  final String _id;

  gpu.ShaderLibrary? _library;
  Future<void>? _loading;
  bool _failed = false;

  /// The library once it has loaded, starting the load on the first call.
  /// Null on a device without compute, while loading, and after a failure,
  /// which is reported once. A caller falls back to its non-compute path
  /// whenever this is null.
  gpu.ShaderLibrary? request() {
    if (_failed || !gpu.supportsCompute) return null;
    final library = _library;
    if (library != null) return library;
    _loading ??= _load().then<void>(
      (loaded) {
        _library = loaded;
        _failed = loaded == null;
      },
      onError: (Object error, StackTrace stack) {
        _failed = true;
        reportEngineError(
          error,
          stack,
          context:
              'while loading the compute shaders. Features that use them fall '
              'back to their non-compute paths',
        );
      },
    );
    return null;
  }

  /// Whether the load failed, which leaves the features that use it
  /// unavailable for the rest of the run.
  bool get failed => _failed;

  /// The load in flight, or null once it has landed or failed or before it
  /// starts.
  Future<void>? get pendingLoad =>
      _library == null && !_failed ? _loading : null;

  /// Waits for the load [request] starts. Completes at once on a device
  /// without compute.
  Future<void> whenLoaded() async {
    // WebGPU knows whether it runs compute only once its device is up.
    await gpu.initializeGpuBackend();
    request();
    await _loading;
  }

  Future<gpu.ShaderLibrary?> _load() async {
    final key = (await loadGeneratedAssetIndex()).resolveFirstKey(
      GeneratedAssetFamily.shaderBundle,
      _id,
      package: engineAssetPackage,
    );
    if (key == null) {
      throw StateError(
        'The engine $_id shader bundle is missing. flutter_scene\'s build '
        'hook compiles it with the base bundle, so rebuild the app.',
      );
    }
    final library = await gpu.loadShaderLibraryAsync(key);
    if (library == null) {
      throw StateError(
        'Could not load the engine compute shaders from "$key". They are '
        'compiled for the engine that built the app, so rebuild after '
        'changing Flutter versions.',
      );
    }
    markEngineShaderLibrary(library);
    return library;
  }

  void _reset() {
    _library = null;
    _loading = null;
    _failed = false;
  }
}
