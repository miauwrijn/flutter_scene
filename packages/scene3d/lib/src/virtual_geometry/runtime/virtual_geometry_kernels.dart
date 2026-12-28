import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/storage_buffer.dart';

import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/uniform_slots.dart';

/// How often a kernel runs in place of once, by its name, to find what it costs
/// from the difference. `RasterDepth` and `RasterIds` end in their round or mode,
/// and `SurfaceCopy` is the copies to textures. A kernel that adds to a list
/// draws a wrong picture then.
@visibleForTesting
Map<String, int> debugVirtualGeometryRepeats = {};

/// The compute shaders of virtual geometry, and the buffers they share.
class VirtualGeometryKernels {
  VirtualGeometryKernels(this._library);

  /// The workgroup size every kernel declares.
  static const int groupSize = 64;

  final gpu.ShaderLibrary _library;
  final Map<String, _Kernel> _kernels = {};
  final Map<String, StorageBuffer> _buffers = {};

  _Kernel _kernel(String name) => _kernels[name] ??= _Kernel(
    _library['VirtualGeometry$name'] ??
        (throw StateError('No compute shader VirtualGeometry$name')),
  );

  /// The device-private buffer called [name], made again when it is shorter
  /// than [bytes]. Its contents are lost then.
  StorageBuffer buffer(String name, int bytes) {
    final current = _buffers[name];
    if (current != null && current.byteLength >= bytes) return current;
    current?.dispose();
    return _buffers[name] = StorageBuffer.allocate(
      byteLength: bytes,
      elementStride: 16,
      hostVisible: false,
    );
  }

  void dispose() {
    for (final buffer in _buffers.values) {
      buffer.dispose();
    }
    _buffers.clear();
  }
}

class _Kernel {
  _Kernel(this.shader) : pipeline = gpu.createComputePipeline(shader);

  final gpu.Shader shader;
  final gpu.GpuComputePipeline pipeline;
  final Map<String, gpu.GpuStorageBufferSlot> _slots = {};

  gpu.GpuStorageBufferSlot slot(String name) =>
      _slots[name] ??= gpu.getStorageBufferSlot(shader, name);
}

/// One compute pass of [VirtualGeometryKernels].
class VirtualGeometryPass {
  VirtualGeometryPass(
    this._kernels,
    gpu.CommandBuffer commandBuffer,
    this._transients,
  ) : _pass = gpu.createComputePass(commandBuffer);

  final VirtualGeometryKernels _kernels;
  final TransientWriter _transients;
  final gpu.GpuComputePass _pass;

  /// Runs [kernel] over [workgroups], with every buffer, block and texture it
  /// declares.
  void dispatch(
    String kernel,
    int workgroups, {
    int workgroupsY = 1,
    Map<String, StorageBuffer> buffers = const {},
    Map<String, TypedData> uniforms = const {},
    Map<String, gpu.Texture> textures = const {},
    String? label,
  }) {
    final k = _kernels._kernel(kernel);
    _pass
      ..clearBindings()
      ..bindPipeline(k.pipeline);
    buffers.forEach(
      (name, buffer) =>
          _pass.bindStorageBuffer(k.slot(name), buffer.asBufferView()),
    );
    uniforms.forEach(
      (name, data) => _pass.bindUniform(
        k.shader.cachedUniformSlot(name),
        _transients.emplace(ByteData.sublistView(data)),
      ),
    );
    textures.forEach(
      (name, texture) => _pass.bindTexture(
        k.shader.cachedUniformSlot(name),
        texture,
        sampler: _nearest,
      ),
    );
    final repeats = debugVirtualGeometryRepeats[label ?? kernel] ?? 1;
    for (var i = 0; i < repeats; i++) {
      _pass.dispatch(workgroups, workgroupsY);
    }
  }

  /// Copies [count] words of [from], from word [first] on, to word [at] of [to].
  void copy(
    StorageBuffer from,
    StorageBuffer to, {
    required int first,
    required int at,
    required int count,
  }) => dispatchItems(
    'Copy',
    count,
    buffers: {'Source': from, 'Target': to},
    uniforms: {
      'GeometryCopy': Uint32List.fromList([first, at, count, 0]),
    },
  );

  /// Fills [count] words of [buffer] from [first] on, or all that follow.
  void fill(StorageBuffer buffer, {int value = 0, int first = 0, int? count}) {
    final words = count ?? buffer.byteLength ~/ 4 - first;
    dispatchItems(
      'Fill',
      words,
      buffers: {'Target': buffer},
      uniforms: {
        'GeometryFill': Uint32List.fromList([first, words, value, 0]),
      },
    );
  }

  /// Runs [kernel] with a lane for each of [items], in rows of 65535
  /// workgroups, the most a device has to take.
  void dispatchItems(
    String kernel,
    int items, {
    required Map<String, StorageBuffer> buffers,
    required Map<String, TypedData> uniforms,
  }) {
    if (items <= 0) return;
    final groups =
        (items + VirtualGeometryKernels.groupSize - 1) ~/
        VirtualGeometryKernels.groupSize;
    dispatch(
      kernel,
      math.min(groups, 65535),
      workgroupsY: (groups + 65534) ~/ 65535,
      buffers: buffers,
      uniforms: uniforms,
    );
  }

  void end() => _pass.end();

  static final gpu.SamplerOptions _nearest = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );
}
