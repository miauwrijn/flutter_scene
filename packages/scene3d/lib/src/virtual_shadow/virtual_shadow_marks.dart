import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/geometry/vertex_layout.dart';
import 'package:scene3d/src/render/engine_compute_shaders.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/virtual_shadow/virtual_shadow_casters.dart'
    show VirtualShadowWindows;
import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';

/// Whether pages may be marked by a compute shader. Off reports them from a
/// fragment shader, a few at a time.
@visibleForTesting
bool virtualShadowComputeEnabled = true;

const int _bitsPerLevel =
    kVirtualShadowPagesPerSide * kVirtualShadowPagesPerSide;

int _bitsPerMap(int map) {
  final (width, height) = VirtualShadowLocalMap.tableSize(map);
  return width * height;
}

final int _bitsPerLocalMap = _bitsPerMap(1);
final int _bitsPerSmallMap = _bitsPerMap(kVirtualShadowFirstSmallMap);

/// The words of a buffer of page marks, a bit for every page of the primary
/// clipmap's [levels], then of [localMaps] page table blocks and [smallMaps]
/// small ones, and then of [sunMaps] more clipmaps.
///
/// A multiple of the words that [VirtualShadowMarker.copyToTexture] copies at
/// once.
int virtualShadowMarkWords(
  int levels,
  int localMaps,
  int smallMaps, [
  int sunMaps = 0,
]) {
  final words =
      ((1 + sunMaps) * levels * _bitsPerLevel +
          localMaps * _bitsPerLocalMap +
          smallMaps * _bitsPerSmallMap) ~/
      32;
  const step = VirtualShadowMarker._wordsPerInstance;
  return (words + step - 1) ~/ step * step;
}

/// Reads the marks in [bytes] into [cache], for the windows the shader saw and
/// as many [localMaps] and [smallMaps] as [virtualShadowMarkWords] was given.
void readVirtualShadowMarks(
  Uint8List bytes,
  VirtualShadowPageCache cache,
  VirtualShadowWindows windowOrigin,
  int localMaps,
  int smallMaps,
) {
  const side = kVirtualShadowPagesPerSide;
  final levels = cache.clipmap.levelCount;
  final sunBits = levels * _bitsPerLevel;
  final firstSmall = sunBits + localMaps * _bitsPerLocalMap;
  final firstSun = firstSmall + smallMaps * _bitsPerSmallMap;
  final words = ByteData.sublistView(bytes);
  for (var i = 0; i < bytes.length; i++) {
    // Nearly every word is empty.
    while (i % 4 == 0 && i + 4 <= bytes.length && words.getUint32(i) == 0) {
      i += 4;
    }
    if (i >= bytes.length) break;
    var byte = bytes[i];
    for (var bit = i * 8; byte != 0; bit++, byte >>= 1) {
      if (byte & 1 == 0) continue;
      if (bit < sunBits || bit >= firstSun) {
        final isPrimary = bit < sunBits;
        final sunBit = isPrimary ? bit : bit - firstSun;
        final map = isPrimary
            ? kVirtualShadowClipmapIndex
            : kVirtualShadowFirstSunMap + sunBit ~/ sunBits;
        final level = sunBit % sunBits ~/ _bitsPerLevel;
        final place = sunBit % _bitsPerLevel;
        final window = windowOrigin(map, level);
        if (window == null) continue;
        final (firstX, firstY) = window;
        cache.request(
          VirtualShadowPage(
            level,
            firstX + (place % side - firstX) % side,
            firstY + (place ~/ side - firstY) % side,
            map: map,
          ),
        );
        continue;
      }
      final isSmall = bit >= firstSmall;
      final bits = isSmall ? _bitsPerSmallMap : _bitsPerLocalMap;
      final index = bit - (isSmall ? firstSmall : sunBits);
      final map = (isSmall ? kVirtualShadowFirstSmallMap : 1) + index ~/ bits;
      final place = index % bits;
      final (width, height) = VirtualShadowLocalMap.tableSize(map);
      final x = place % width;
      final y = place ~/ width;
      // The finest level fills the block's left square, and the others stack
      // beside it, each half as high.
      final level =
          VirtualShadowLocalMap.firstLevelOf(map) +
          (x < height ? 0 : height.bitLength - (height - y - 1).bitLength);
      final (levelX, levelY) = VirtualShadowLocalMap.tableOffset(map, level);
      cache.request(VirtualShadowPage(level, x - levelX, y - levelY, map: map));
    }
  }
}

/// Marks the pages a view needs with a compute shader.
///
/// Needs compute, and is ready once the engine's compute shaders load.
class VirtualShadowMarker {
  VirtualShadowMarker._(this._library)
    : _mark = _library['VirtualShadowMark']!,
      _clear = _library['VirtualShadowClear']!;

  static VirtualShadowMarker? _instance;
  static bool _failed = false;

  /// The marker, or null where the pages have to be reported some other way.
  static VirtualShadowMarker? get ready {
    if (!virtualShadowComputeEnabled || _failed) return null;
    final instance = _instance;
    if (instance != null) return instance;
    final library = EngineComputeShaders.request();
    if (library == null) return null;
    try {
      return _instance = VirtualShadowMarker._(library);
    } catch (error, stack) {
      fail(error, stack);
      return null;
    }
  }

  /// Gives up on compute for the rest of the run.
  static void fail(Object error, StackTrace stack) {
    _failed = true;
    reportEngineError(
      error,
      stack,
      context:
          'while marking virtual shadow pages in a compute pass. A fragment '
          'shader finds them instead',
    );
  }

  final gpu.ShaderLibrary _library;
  final gpu.Shader _mark;
  final gpu.Shader _clear;

  late final gpu.GpuComputePipeline _markPipeline = gpu.createComputePipeline(
    _mark,
  );
  late final gpu.GpuComputePipeline _clearPipeline = gpu.createComputePipeline(
    _clear,
  );
  late final gpu.GpuStorageBufferSlot _markBuffer = gpu.getStorageBufferSlot(
    _mark,
    'PageMarks',
  );
  late final gpu.GpuStorageBufferSlot _clearBuffer = gpu.getStorageBufferSlot(
    _clear,
    'PageMarks',
  );

  static final gpu.SamplerOptions _nearestClamp = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  /// Marks the pages that the view in [info] needs in [marks], [words] long,
  /// from [blocksX] by [blocksY] samples of [linearDepth] and of
  /// [translucentDepth].
  void mark(
    gpu.CommandBuffer commandBuffer,
    RenderGraphContext context, {
    required gpu.DeviceBuffer marks,
    required int words,
    required gpu.Texture linearDepth,
    required gpu.Texture translucentDepth,
    required gpu.Texture localLights,
    required Float32List info,
    required int blocksX,
    required int blocksY,
  }) {
    final view = gpu.BufferView(
      marks,
      offsetInBytes: 0,
      lengthInBytes: words * 4,
    );
    gpu.createComputePass(commandBuffer)
      ..bindPipeline(_clearPipeline)
      ..bindStorageBuffer(_clearBuffer, view)
      ..bindUniform(
        _clear.cachedUniformSlot('VirtualShadowClearInfo'),
        context.transientsBuffer.emplace(
          ByteData.sublistView(Uint32List(4)..[0] = words),
        ),
      )
      ..dispatch((words / 64).ceil())
      ..bindPipeline(_markPipeline)
      ..bindStorageBuffer(_markBuffer, view)
      ..bindUniform(
        _mark.cachedUniformSlot('VirtualShadowRequestInfo'),
        context.transientsBuffer.emplace(ByteData.sublistView(info)),
      )
      ..bindTexture(
        _mark.cachedUniformSlot('linear_depth'),
        linearDepth,
        sampler: _nearestClamp,
      )
      ..bindTexture(
        _mark.cachedUniformSlot('translucent_depth'),
        translucentDepth,
        sampler: _nearestClamp,
      )
      ..bindTexture(
        _mark.cachedUniformSlot('local_lights'),
        localLights,
        sampler: _nearestClamp,
      )
      ..dispatch((blocksX / 8).ceil(), (blocksY / 8).ceil())
      ..end();
  }

  /// The words along a row of the texture [copyToTexture] fills.
  static const int textureWidth = 256;

  static int textureHeight(int words) => (words / textureWidth).ceil();

  static const int _wordsPerInstance = 32;

  static const List<String> _groups = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];

  static final VertexLayoutDescriptor _layout = VertexLayoutDescriptor(
    buffers: [
      const VertexBufferDescriptor(
        strideInBytes: 8,
        attributes: [
          VertexAttributeDescriptor(
            name: 'corner',
            format: gpu.VertexFormat.float32x2,
          ),
        ],
      ),
      const VertexBufferDescriptor(
        strideInBytes: 16,
        stepMode: gpu.VertexStepMode.instance,
        attributes: [
          VertexAttributeDescriptor(
            name: 'i_place',
            format: gpu.VertexFormat.float32x4,
          ),
        ],
      ),
      VertexBufferDescriptor(
        strideInBytes: _wordsPerInstance * 4,
        stepMode: gpu.VertexStepMode.instance,
        attributes: [
          for (var i = 0; i < _groups.length; i++)
            VertexAttributeDescriptor(
              name: 'i_words_${_groups[i]}',
              format: gpu.VertexFormat.uint32x4,
              offsetInBytes: i * 16,
            ),
        ],
      ),
    ],
  );

  static final gpu.DeviceBuffer _quad = gpu.gpuContext
      .createDeviceBufferWithCopy(
        ByteData.sublistView(
          Float32List.fromList(<double>[
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, //
            0.0, 1.0, 1.0, 0.0, 1.0, 1.0, //
          ]),
        ),
      );

  gpu.DeviceBuffer? _places;
  int _placesHeight = 0;

  gpu.DeviceBuffer _placesFor(int height) {
    final places = _places;
    if (places != null && _placesHeight == height) return places;
    const across = textureWidth ~/ _wordsPerInstance;
    final floats = Float32List(across * height * 4);
    for (var i = 0; i < across * height; i++) {
      floats
        ..[i * 4] = -1.0 + 2.0 * (i % across) / across
        ..[i * 4 + 1] = 1.0 - 2.0 * (i ~/ across + 1) / height
        ..[i * 4 + 2] = 2.0 / across
        ..[i * 4 + 3] = 2.0 / height;
    }
    _placesHeight = height;
    return _places = gpu.gpuContext.createDeviceBufferWithCopy(
      ByteData.sublistView(floats),
    );
  }

  /// Copies [words] words of [marks] into [target], a word's bytes to a texel.
  // TODO(flutter-gpu-buffer-readback): read the buffer itself once every
  // backend can.
  void copyToTexture(
    gpu.CommandBuffer commandBuffer,
    gpu.DeviceBuffer marks,
    int words,
    gpu.Texture target,
  ) {
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(texture: target, clearValue: Vector4.zero()),
      ),
    );
    pass
      ..bindPipeline(
        resolvePipeline(
          _library['VirtualShadowMarksVertex']!,
          _library['VirtualShadowMarksFragment']!,
          vertexLayout: _layout,
        ),
      )
      ..setColorBlendEnable(false)
      ..setCullMode(gpu.CullMode.none)
      ..setPrimitiveType(gpu.PrimitiveType.triangle);
    bindVertexBufferCompat(
      pass,
      gpu.BufferView(_quad, offsetInBytes: 0, lengthInBytes: 48),
      6,
    );
    final instances = words ~/ _wordsPerInstance;
    final places = _placesFor(target.height);
    pass
      ..bindVertexBuffer(
        gpu.BufferView(
          places,
          offsetInBytes: 0,
          lengthInBytes: places.sizeInBytes,
        ),
        slot: 1,
      )
      ..bindVertexBuffer(
        gpu.BufferView(
          marks,
          offsetInBytes: 0,
          lengthInBytes: instances * _wordsPerInstance * 4,
        ),
        slot: 2,
      );
    drawCompat(pass, 6, instanceCount: math.max(instances, 1));
  }
}
