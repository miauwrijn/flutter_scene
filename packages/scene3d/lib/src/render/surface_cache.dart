import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/global_illumination.dart';
import 'package:scene3d/src/material/environment.dart';
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/engine_compute_shaders.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/gi_scene.dart';
import 'package:scene3d/src/render/gi_scene_compute.dart';
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/scene_pass.dart'
    show kSceneColorBlackboardKey;
import 'package:scene3d/src/render/surface_cache_binding.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/surface_cache_settings.dart';
import 'package:vector_math/vector_math.dart';

/// Repeats per kernel, by entry name, so a benchmark can derive the GPU cost of
/// a kernel from the difference in completion time.
@visibleForTesting
Map<String, int> debugSurfaceCacheRepeats = {};

/// Called with the wall time from each cache submission to its completion.
@visibleForTesting
void Function(Duration elapsed)? debugOnSurfaceCacheCompleted;

// These mirror surface_cache.glsl.
const int _patchMoves = 256;
const int _maxPatchRays = 64;
const int _ringHeaderBytes = 40;
const int _ringBytes = 36;
const int _geometryBytes = 32;
const int _lightBytes = 48;
const int _estimateBytes = 80;
const int _rayBytes = 32;
const int _directions = 16;
const int _screenPixelBytes = 32;
const int _cacheInfoFloats = 48;

// Frames a patch lives without a request.
const int _patchLifetime = 240;

// Rays traced from each point and spot light per frame, and their total.
const int _raysPerLight = 128;
const int _maxLightRays = 1024;

// Weight of a change in direction (in radians) against one in position (in
// meters) when measuring how much a light changed. Indoors, a sun that turns a
// few degrees lights another wall.
const double _turnWeight = 8.0;

// Rays the buffers have room for from the start. They grow with a larger budget,
// which drops all patches.
const int _minRayCapacity = 1 << 17;

// How many bounces from the camera may allocate patches.
const int _bounceRanks = 2;

// Frame numbers are stored in floats. They start past the "seen recently"
// windows of the kernels, so a patch that was never seen does not count as
// seen.
const int _firstFrame = 256;
const int _lastFrame = 1 << 23;

final class _Kernel {
  _Kernel(gpu.ShaderLibrary library, this.name)
    : shader = computeShaderEntry(library, name) {
    pipeline = gpu.createComputePipeline(shader);
  }

  final String name;
  final gpu.Shader shader;
  late final gpu.GpuComputePipeline pipeline;
}

final class _Kernels {
  _Kernels(gpu.ShaderLibrary library)
    : evict = _Kernel(library, 'SurfaceCacheEvict'),
      begin = _Kernel(library, 'SurfaceCacheBegin'),
      defrag = _Kernel(library, 'SurfaceCacheDefrag'),
      allocate = _Kernel(library, 'SurfaceCacheAllocate'),
      lights = _Kernel(library, 'SurfaceCacheLights'),
      select = _Kernel(library, 'SurfaceCacheSelect'),
      trace = _Kernel(library, 'SurfaceCacheTrace'),
      traceCube = _Kernel(library, 'SurfaceCacheTraceCube'),
      estimate = _Kernel(library, 'SurfaceCacheEstimate'),
      filter = _Kernel(library, 'SurfaceCacheFilter'),
      lookup = _Kernel(library, 'SurfaceCacheLookup'),
      denoise = _Kernel(library, 'SurfaceCacheDenoise'),
      resolve = _Kernel(library, 'SurfaceCacheResolve'),
      debugFragment = computeShaderEntry(library, 'SurfaceCacheDebugFragment');

  final _Kernel evict;
  final _Kernel begin;
  final _Kernel defrag;
  final _Kernel allocate;
  final _Kernel lights;
  final _Kernel select;
  final _Kernel trace;
  final _Kernel traceCube;
  final _Kernel estimate;
  final _Kernel filter;
  final _Kernel lookup;
  final _Kernel denoise;
  final _Kernel resolve;
  final gpu.Shader debugFragment;
}

/// The fraction of the scene's light that changed between two frames, from 0 to
/// 1.
///
/// Each source has a row: its strength, then values that describe its position
/// and direction, compared by distance. Sources are weighted by strength, so a
/// flickering torch in a sunlit hall hardly counts.
@visibleForTesting
double surfaceCacheLightChange(
  List<List<double>> before,
  List<List<double>> now,
) {
  if (before.length != now.length) return 1.0;
  var changed = 0.0;
  var total = 0.0;
  for (var i = 0; i < now.length; i++) {
    final strength = math.max(before[i][0].abs(), now[i][0].abs());
    if (strength == 0.0) continue;
    var moved = 0.0;
    for (var k = 1; k < now[i].length; k++) {
      final step = now[i][k] - before[i][k];
      moved += step * step;
    }
    final faded = (now[i][0] - before[i][0]).abs();
    changed += math.min(strength, faded + strength * math.sqrt(moved));
    total += strength;
  }
  return total == 0.0 ? 0.0 : changed / total;
}

double _luminance(double r, double g, double b) =>
    0.2126 * r + 0.7152 * g + 0.0722 * b;

/// The part of the surface cache that all views share, prepared once per frame:
/// the shaders and the traced scene.
class SurfaceCacheScene {
  _Kernels? _kernels;
  GiSceneCompute? _compute;
  bool _failed = false;

  final GiScene _scene = GiScene();
  GiSceneFrame? _frame;
  int _preparedFrame = -1;
  bool _encoded = false;
  bool _started = false;
  final ComputeUploadRing _recordsRing = ComputeUploadRing();
  gpu.BufferView? _records;
  List<Float32List> _uploaded = const [];
  int _uploads = 0;
  int _lightCount = 0;
  int _directionalCount = 0;

  Float32List _lights = Float32List(0);

  // The lights of the last frame, and the fraction that changed since.
  EnvironmentMap? _environment;
  List<List<double>> _sources = const [];
  double _lightChange = 0.0;

  /// Whether the kernels are ready. The first call starts loading them.
  bool get isAvailable {
    if (_failed) return false;
    if (_kernels != null) return true;
    final library = EngineComputeShaders.request();
    if (library == null) return false;
    try {
      _compute = GiSceneCompute(library);
      _kernels = _Kernels(library);
      return true;
    } catch (error, stack) {
      _fail(error, stack, 'while preparing the surface cache shaders');
      return false;
    }
  }

  /// Whether the cache failed on this device. The scene then uses the
  /// irradiance field.
  bool get failed => _failed;

  /// Simulates a failure at run time.
  @visibleForTesting
  void debugFail() => _failed = true;

  void _fail(Object error, StackTrace stack, String context) {
    _failed = true;
    reportEngineError(
      error,
      stack,
      context: '$context. The scene falls back to the irradiance field',
    );
  }

  /// Gathers the scene for [frame], once for all views. Returns false while the
  /// first meshes are still being built, since rays would hit nothing.
  bool prepare({
    required int frame,
    required RenderScene renderScene,
    required GlobalIlluminationSettings settings,
    required EnvironmentMap environment,
    required Matrix3 environmentTransform,
    required double environmentIntensity,
  }) {
    if (_preparedFrame != frame) {
      _preparedFrame = frame;
      _encoded = false;
      _frame = _scene.prepare(
        renderScene,
        emissiveBoost: settings.emissiveGiBoost,
        store: settings.tracedMeshStore,
      );
      final (lights, lightCount) = GiScene.packLights(renderScene);
      _lightCount = lightCount;
      // Directional lights come first and have type 0.
      _directionalCount = 0;
      while (_directionalCount < lightCount &&
          lights[_directionalCount * kGiLightStride + 3] < 0.5) {
        _directionalCount++;
      }
      _lights = lights;
      final sun = renderScene.primaryDirectionalLight;
      final sources = <List<double>>[
        [environmentIntensity, ...environmentTransform.storage],
        if (sun != null)
          [
            sun.light.intensity *
                _luminance(
                  sun.light.color.x,
                  sun.light.color.y,
                  sun.light.color.z,
                ),
            for (final axis in sun.worldDirection.normalized().storage)
              axis * _turnWeight,
          ],
        // Position, then color times intensity, then direction.
        for (var i = 0; i < lightCount; i++)
          [
            _luminance(
              lights[i * kGiLightStride + 4],
              lights[i * kGiLightStride + 5],
              lights[i * kGiLightStride + 6],
            ),
            for (final k in const [0, 1, 2]) lights[i * kGiLightStride + k],
            for (final k in const [8, 9, 10])
              lights[i * kGiLightStride + k] * _turnWeight,
          ],
      ];
      // Changes to materials and geometry are left out. They are local, and the
      // affected patches detect them on their own.
      _lightChange = identical(environment, _environment)
          ? surfaceCacheLightChange(_sources, sources)
          : 1.0;
      _environment = environment;
      _sources = sources;
    }
    return _started = _started || !_scene.isBuilding;
  }

  // Uploads the frame's records and brings the skinned meshes and the
  // material atlas up to date, once for all views.
  void _encode(int frame, gpu.GpuComputePass pass, TransientWriter transients) {
    if (_encoded) return;
    _encoded = true;
    final scene = _frame!;
    final parts = [
      scene.tlasNodes,
      scene.instances,
      scene.materials,
      _lights,
      scene.emissive,
    ];
    if (_records == null || !_isUploaded(parts)) {
      // Counts uploads and not frames, since a frame in flight may still read
      // what an earlier one uploaded.
      _records = _recordsRing.uploadAll(_uploads++, parts);
      _uploaded = parts;
    }
    _compute!.encodeSkinned(pass, _scene, scene.skinned, transients);
  }

  // Whether the records on the GPU are these. The nodes and the instances come
  // first, and a scene that stands still hands out the same lists, which are
  // too long to compare.
  bool _isUploaded(List<Float32List> parts) {
    if (_uploaded.length != parts.length) return false;
    for (var i = 0; i < parts.length; i++) {
      if (i < 2
          ? !identical(parts[i], _uploaded[i])
          : !listEquals(parts[i], _uploaded[i])) {
        return false;
      }
    }
    return true;
  }

  int get _instanceRow => _frame!.tlasNodes.length ~/ 4;
  int get _materialRow => _instanceRow + _frame!.instances.length ~/ 4;
  int get _lightRow => _materialRow + _frame!.materials.length ~/ 4;
  int get _emissiveRow => _lightRow + _lights.length ~/ 4;

  // Rays traced out of the point and spot lights this frame.
  int get _lightRays => math.min(
    (_lightCount - _directionalCount) * _raysPerLight,
    _maxLightRays,
  );
}

/// The surface cache of one view: its patches and its reduced screen.
class SurfaceCacheState {
  int _maxPatches = 0;
  int _virtualPatches = 0;
  int _rayBudget = 0;
  int _rayCapacity = 0;
  int _width = 0;
  int _height = 0;
  List<Object> _gridKey = const [];
  bool _forget = true;
  int _frame = _firstFrame;

  // Frames since the patches were updated.
  int _sinceUpdate = 0;

  /// Starts a frame, and returns whether it updates the patches. [now] does not
  /// wait for [SurfaceCacheSettings.updateInterval].
  bool _beginFrame(int interval, {required bool now}) {
    if (++_sinceUpdate < interval && !now && !_forget) return false;
    _sinceUpdate = 0;
    // Patches count their age in updates.
    if (++_frame >= _lastFrame) {
      _frame = _firstFrame;
      invalidate();
    }
    return true;
  }

  final Map<String, gpu.BufferView> _buffers = {};
  final List<gpu.BufferView> _screens = [];
  gpu.BufferView? _texels;
  gpu.Texture? _texture;

  /// Whether the cache holds GPU memory.
  bool get isAllocated => _texture != null;

  /// Drops all patches, so the cache starts empty.
  void invalidate() => _forget = true;

  /// Drops the cache's GPU memory.
  void dispose() {
    _maxPatches = 0;
    _virtualPatches = 0;
    _rayBudget = 0;
    _rayCapacity = 0;
    _width = 0;
    _height = 0;
    _gridKey = const [];
    _buffers.clear();
    _screens.clear();
    _texels = null;
    _texture = null;
    invalidate();
  }

  /// Sizes the cache for this frame and returns what the lit draws bind.
  SurfaceCacheBinding update(
    GlobalIlluminationSettings settings,
    Size2D pixelSize,
  ) {
    final cache = settings.surfaceCache;
    gpu.BufferView private(int bytes) => wholeBuffer(
      gpu.gpuContext.createDeviceBuffer(gpu.StorageMode.devicePrivate, bytes),
    );
    gpu.BufferView zeroed(int bytes) =>
        wholeBuffer(gpu.gpuContext.createDeviceBufferWithCopy(ByteData(bytes)));

    // Virtual patches index the grid, so a new grid invalidates all of them.
    final gridKey = <Object>[cache.size, cache.resolution, cache.cascadeCount];
    final virtualPatches =
        cache.resolution *
        cache.resolution *
        cache.resolution *
        cache.cascadeCount *
        _directions;
    _rayBudget = cache.maxRaysPerFrame;
    if (_maxPatches != cache.maxPatches ||
        _rayBudget > _rayCapacity ||
        !listEquals(gridKey, _gridKey)) {
      _gridKey = gridKey;
      invalidate();
      _rayCapacity = math.max(
        _rayBudget,
        math.max(_rayCapacity, _minRayCapacity),
      );
      _maxPatches = cache.maxPatches;
      _virtualPatches = virtualPatches;
      _buffers['PatchLookup'] = zeroed(_virtualPatches * 4);
      _buffers['PatchRing'] = zeroed(
        _ringHeaderBytes + _maxPatches * _ringBytes + _rayCapacity * 4,
      );
      _buffers['PatchGeometry'] = private(_maxPatches * _geometryBytes);
      _buffers['PatchLight'] = private(_maxPatches * _lightBytes);
      _buffers['PatchEstimates'] = private(
        _maxPatches * _estimateBytes +
            (_maxLightRays + _rayCapacity) * _rayBytes,
      );
    }
    // These views show individual patches, which need full resolution.
    final scale = cache.debugView.index >= SurfaceCacheDebugView.patches.index
        ? 1.0
        : cache.resolutionScale;
    final (width, height) = surfaceCacheResolution(pixelSize, scale);
    if (_width != width || _height != height) {
      _width = width;
      _height = height;
      _screens
        ..clear()
        ..add(private(width * height * _screenPixelBytes))
        ..add(private(width * height * _screenPixelBytes));
      _texels = private(width * 2 * _textureHeight * 8);
      _texture = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        width * 2,
        _textureHeight,
        format: gpu.PixelFormat.r16g16b16a16Float,
        enableShaderReadUsage: true,
      );
    }
    return SurfaceCacheBinding(
      texture: _texture!,
      width: width,
      height: height,
      intensity: settings.intensity,
    );
  }

  int get _textureHeight => 2 + 2 * _height;
}

final gpu.SamplerOptions _nearestClamp = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.nearest,
  magFilter: gpu.MinMagFilter.nearest,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);

/// Updates the surface cache of one view: evicts stale patches, allocates new
/// ones, traces and filters their light, and reads the result for the screen.
class SurfaceCachePass extends RenderGraphPass {
  SurfaceCachePass({
    required this.scene,
    required this.state,
    required this.settings,
    required this.renderScene,
    required this.projection,
    required this.cameraPosition,
    required this.cameraRight,
    required this.cameraUp,
    required this.cameraForward,
    required this.environment,
    required this.environmentTransform,
    required this.environmentIntensity,
  });

  final SurfaceCacheScene scene;
  final SurfaceCacheState state;
  final GlobalIlluminationSettings settings;
  final RenderScene renderScene;
  final ProjectionParams projection;
  final Vector3 cameraPosition;
  final Vector3 cameraRight;
  final Vector3 cameraUp;
  final Vector3 cameraForward;
  final EnvironmentMap environment;
  final Matrix3 environmentTransform;
  final double environmentIntensity;

  @override
  String get name => 'SurfaceCachePass';

  @override
  void execute(RenderGraphContext context) {
    final kernels = scene._kernels;
    if (kernels == null || scene._failed || !state.isAllocated) return;
    try {
      _encode(context, kernels);
    } catch (error, stack) {
      scene._fail(error, stack, 'while updating the surface cache');
    }
  }

  void _encode(RenderGraphContext context, _Kernels kernels) {
    final depth = context.blackboard.require<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    final transients = context.transientsBuffer;
    final cache = settings.surfaceCache;
    final updates = state._beginFrame(
      cache.updateInterval,
      now: scene._lightChange > 0,
    );
    final cacheInfo = transients.emplace(
      ByteData.sublistView(_packCacheInfo(depth)),
    );
    if (!scene._encoded) {
      scene._compute!.renderMaterialAtlas(
        scene._scene.atlas,
        scene._preparedFrame,
      );
    }

    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final pass = gpu.createComputePass(commandBuffer);
    scene._encode(scene._preparedFrame, pass, transients);

    // Kernels reuse binding numbers for different resources, so all bindings
    // are cleared in between.
    void run(
      _Kernel kernel,
      int invocations,
      List<String> buffers, {
      Map<String, gpu.BufferView> extraBuffers = const {},
      Map<String, gpu.BufferView> uniforms = const {},
      Map<String, (gpu.Texture, gpu.SamplerOptions)> textures = const {},
    }) {
      final shader = kernel.shader;
      pass
        ..clearBindings()
        ..bindPipeline(kernel.pipeline);
      for (final name in buffers) {
        pass.bindStorageBuffer(
          gpu.getStorageBufferSlot(shader, name),
          state._buffers[name]!,
        );
      }
      extraBuffers.forEach(
        (name, view) => pass.bindStorageBuffer(
          gpu.getStorageBufferSlot(shader, name),
          view,
        ),
      );
      pass.bindUniform(shader.cachedUniformSlot('CacheInfo'), cacheInfo);
      uniforms.forEach(
        (name, view) => pass.bindUniform(shader.cachedUniformSlot(name), view),
      );
      textures.forEach(
        (name, binding) => pass.bindTexture(
          shader.cachedUniformSlot(name),
          binding.$1,
          sampler: binding.$2,
        ),
      );
      final repeats = debugSurfaceCacheRepeats[kernel.name] ?? 1;
      for (var i = 0; i < repeats; i++) {
        pass.dispatch(computeGroups(invocations));
      }
    }

    final patches = state._maxPatches;
    final pixels = state._width * state._height;
    final prepass = {'linear_depth': (depth, _nearestClamp)};
    final coefficients = (environment.diffuseShTexture, _nearestClamp);

    if (updates) {
      run(kernels.evict, patches, const ['PatchLookup', 'PatchRing']);
      run(kernels.begin, 1, const ['PatchRing']);
      run(kernels.defrag, _patchMoves, const [
        'PatchLookup',
        'PatchRing',
        'PatchGeometry',
        'PatchLight',
        'PatchEstimates',
      ]);
      run(
        kernels.allocate,
        ((depth.width + 3) ~/ 4) * ((depth.height + 3) ~/ 4),
        const ['PatchLookup', 'PatchRing', 'PatchGeometry'],
        textures: prepass,
      );

      final atlas =
          scene._scene.atlas.texture ?? Material.getWhitePlaceholderTexture();
      final sceneBuffers = {
        'BlasNodes': wholeBuffer(scene._scene.blasNodes),
        'BlasTriangles': wholeBuffer(scene._scene.blasTriangles),
        'SceneRecords': scene._records!,
      };
      final sceneInfo = transients.emplace(
        ByteData.sublistView(_packSceneInfo(atlas)),
      );
      if (scene._lightRays > 0) {
        run(
          kernels.lights,
          scene._lightRays,
          const ['PatchEstimates'],
          extraBuffers: sceneBuffers,
          uniforms: {'TraceSceneInfo': sceneInfo},
          textures: {'material_atlas': (atlas, giLinearClampSampler)},
        );
      }
      run(
        kernels.select,
        patches,
        const ['PatchLookup', 'PatchRing', 'PatchGeometry'],
        extraBuffers: sceneBuffers,
        uniforms: {
          'TraceSceneInfo': sceneInfo,
          'SelectInfo': transients.emplace(
            ByteData.sublistView(
              Float32List(4)
                ..[0] = scene._lightRays > 0 ? 1.0 : 0.0
                ..[1] = scene._frame!.emissiveTriangles > 0 ? 1.0 : 0.0,
            ),
          ),
        },
      );
      final cube = environment.usesCubeRadianceLayout;
      run(
        cube ? kernels.traceCube : kernels.trace,
        state._rayBudget,
        const [
          'PatchLookup',
          'PatchRing',
          'PatchGeometry',
          'PatchLight',
          'PatchEstimates',
        ],
        extraBuffers: sceneBuffers,
        uniforms: {
          'TraceSceneInfo': sceneInfo,
          if (!cube)
            'RadianceLayoutInfo': transients.emplace(
              ByteData.sublistView(
                Float32List(4)
                  ..[0] = environment.usesMipRadianceLayout ? 1.0 : 0.0,
              ),
            ),
        },
        textures: {
          'prefiltered_radiance': (
            environment.prefilteredRadiance,
            giRadianceSampler(cube: cube),
          ),
          'material_atlas': (atlas, giLinearClampSampler),
          'diffuse_coefficients': coefficients,
        },
      );
      run(kernels.estimate, patches, const [
        'PatchLookup',
        'PatchRing',
        'PatchGeometry',
        'PatchLight',
        'PatchEstimates',
      ]);
      run(kernels.filter, patches, const [
        'PatchLookup',
        'PatchRing',
        'PatchGeometry',
        'PatchLight',
        'PatchEstimates',
      ]);
    }

    var screen = 0;
    run(
      kernels.lookup,
      pixels,
      const ['PatchLookup', 'PatchRing', 'PatchGeometry', 'PatchLight'],
      extraBuffers: {'ScreenOutput': state._screens[0]},
      textures: prepass,
    );
    for (var i = 0; i < cache.denoisePassCount; i++) {
      run(
        kernels.denoise,
        pixels,
        const [],
        extraBuffers: {
          'ScreenInput': state._screens[screen],
          'ScreenOutput': state._screens[1 - screen],
        },
        uniforms: {
          'DenoiseInfo': transients.emplace(
            ByteData.sublistView(Float32List(4)..[0] = (1 << i).toDouble()),
          ),
        },
      );
      screen = 1 - screen;
    }
    run(
      kernels.resolve,
      math.max(pixels, 2 * 9),
      const ['PatchLookup', 'PatchRing', 'PatchGeometry', 'PatchEstimates'],
      extraBuffers: {
        'ScreenInput': state._screens[screen],
        'ScreenTexels': state._texels!,
      },
      textures: {...prepass, 'diffuse_coefficients': coefficients},
    );
    pass.end();
    commandBuffer.copyBufferToTexture(
      state._texels!,
      gpu.TextureRegion(state._texture!),
    );
    final onCompleted = debugOnSurfaceCacheCompleted;
    final watch = onCompleted == null ? null : (Stopwatch()..start());
    rendererSubmissions.submit(
      commandBuffer,
      onCompleted: watch == null ? null : () => onCompleted!(watch.elapsed),
    );
  }

  // The rays a patch still counts after [change] of the light changed. Over n
  // rays the lag error grows with change * n and the noise falls with 1 /
  // sqrt(n), which balance at n ~ change^(-2/3).
  static double _keptRays(double change) =>
      change < 1e-4 ? 0.0 : 128.0 * math.pow(change, -2.0 / 3.0);

  // CacheInfo in surface_cache.glsl.
  Float32List _packCacheInfo(gpu.Texture depth) {
    final cache = settings.surfaceCache;
    final focus = cache.focus ?? cameraPosition;
    final forget = state._forget;
    state._forget = false;
    // More smoothing averages more rays, 256 to 4096.
    final settledRays = 256.0 * math.pow(16.0, cache.temporalSmoothing);
    return Float32List(_cacheInfoFloats)
      ..[0] = cache.size / cache.resolution
      ..[1] = cache.resolution.toDouble()
      ..[2] = cache.cascadeCount.toDouble()
      ..[3] = state._maxPatches.toDouble()
      ..[4] = focus.x
      ..[5] = focus.y
      ..[6] = focus.z
      ..[7] = state._frame.toDouble()
      ..[8] = cache.raysPerPatch.toDouble()
      ..[9] = math
          .min(
            cache.warmUpRayMultiplier,
            math.max(1, _maxPatchRays ~/ cache.raysPerPatch),
          )
          .toDouble()
      ..[10] = cache.multiBounce && cache.bouncePatchAllocation
          ? _bounceRanks.toDouble()
          : 0.0
      ..[11] = cache.multiBounce ? 1.0 : 0.0
      ..[12] = cache.temporalSmoothing
      ..[13] = cache.spatialSampleCount.toDouble()
      ..[14] = cache.spatialRadius
      ..[15] = cache.temporalPostFiltering ? 1.0 : 0.0
      ..[16] = forget ? -1.0 : _patchLifetime.toDouble()
      ..[17] = _keptRays(scene._lightChange)
      ..[18] = settledRays
      ..[19] = settings.fireflyClamp
      ..[20] = state._width.toDouble()
      ..[21] = state._height.toDouble()
      ..[22] = cache.lookupSampleCount.toDouble()
      ..[23] = state._rayBudget.toDouble()
      ..[24] = depth.width.toDouble()
      ..[25] = depth.height.toDouble()
      ..[26] = projection.far
      ..[28] = cameraRight.x
      ..[29] = cameraRight.y
      ..[30] = cameraRight.z
      ..[31] = projection.scaleX
      ..[32] = cameraUp.x
      ..[33] = cameraUp.y
      ..[34] = cameraUp.z
      ..[35] = projection.scaleY
      ..[36] = cameraForward.x
      ..[37] = cameraForward.y
      ..[38] = cameraForward.z
      ..[39] = cache.debugView.index.toDouble()
      ..[40] = cameraPosition.x
      ..[41] = cameraPosition.y
      ..[42] = cameraPosition.z
      ..[43] = cache.maxRaySteps.toDouble()
      ..[44] = projection.offsetX
      ..[45] = projection.offsetY
      ..[46] = projection.orthographic ? 1.0 : 0.0;
  }

  // TraceSceneInfo in surface_cache_scene.glsl.
  Float32List _packSceneInfo(gpu.Texture atlas) {
    final frame = scene._frame!;
    final info = Float32List(44)
      ..setAll(
        0,
        (Matrix4.identity()..setRotation(environmentTransform)).storage,
      )
      ..[16] = scene._instanceRow.toDouble()
      ..[17] = scene._materialRow.toDouble()
      ..[18] = scene._lightRow.toDouble()
      ..[19] = frame.tlasNodeCount.toDouble()
      ..[20] = frame.boundedCount.toDouble()
      ..[21] = frame.instanceCount.toDouble()
      ..[22] = scene._lightCount.toDouble()
      ..[23] = environmentIntensity
      ..[32] = 1.0 / atlas.width
      ..[33] = 1.0 / atlas.height
      ..[34] = GiMaterialAtlas.tileEdge.toDouble()
      ..[35] = kGiSkyRoughness
      ..[36] = scene._emissiveRow.toDouble()
      ..[37] = (frame.emissive.length ~/ 4).toDouble()
      ..[38] = frame.emissiveTriangles.toDouble()
      ..[40] = scene._lightRays.toDouble()
      ..[41] = scene._directionalCount.toDouble();
    final sun = renderScene.primaryDirectionalLight;
    if (sun != null) {
      final towardSun = -sun.worldDirection.normalized();
      final light = sun.light;
      info
        ..[24] = towardSun.x
        ..[25] = towardSun.y
        ..[26] = towardSun.z
        ..[27] = 1.0
        ..[28] = light.color.x * light.intensity
        ..[29] = light.color.y * light.intensity
        ..[30] = light.color.z * light.intensity;
    }
    return info;
  }
}

final gpu.DeviceBuffer _fullscreenBuffer = gpu.gpuContext
    .createDeviceBufferWithCopy(
      ByteData.sublistView(
        Float32List.fromList(<double>[
          -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
          -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
        ]),
      ),
    );

/// Draws a [SurfaceCacheDebugView] over the scene color.
class SurfaceCacheDebugPass extends RenderGraphPass {
  SurfaceCacheDebugPass({required this.scene, required this.binding});

  final SurfaceCacheScene scene;
  final SurfaceCacheBinding binding;

  @override
  String get name => 'SurfaceCacheDebugPass';

  @override
  void execute(RenderGraphContext context) {
    final fragment = scene._kernels?.debugFragment;
    if (fragment == null) return;
    final color = context.blackboard.require<gpu.Texture>(
      kSceneColorBlackboardKey,
    );
    final commandBuffer = context.beginCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(gpu.ColorAttachment(texture: color)),
    );
    pass
      ..setColorBlendEnable(false)
      ..setCullMode(gpu.CullMode.none)
      ..setPrimitiveType(gpu.PrimitiveType.triangle)
      ..bindPipeline(
        resolvePipeline(baseShaderLibrary['FullscreenVertex']!, fragment),
      );
    bindVertexBufferCompat(
      pass,
      gpu.BufferView(_fullscreenBuffer, offsetInBytes: 0, lengthInBytes: 48),
      6,
    );
    pass.bindTexture(
      fragment.cachedUniformSlot('surface_cache'),
      binding.texture,
      sampler: _nearestClamp,
    );
    drawCompat(pass, 6);
    context.finishCommandBuffer(commandBuffer);
  }
}
