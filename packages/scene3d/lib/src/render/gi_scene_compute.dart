import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/gi_scene.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:vector_math/vector_math.dart';

/// The roughness band a miss reads the sky at. A ray stands for about a 64th
/// of the sphere, so a blurred band keeps the sky from aliasing.
const double kGiSkyRoughness = 0.35;

const int _workgroupSize = 64;

// Each frame rewrites its uploads, so one set per frame in flight.
const int _ringSize = 3;

/// The workgroups that cover [invocations] of a kernel 64 wide.
int computeGroups(int invocations) =>
    math.max(1, (invocations + _workgroupSize - 1) ~/ _workgroupSize);

/// The entry called [name] of a compute bundle.
gpu.Shader computeShaderEntry(gpu.ShaderLibrary library, String name) =>
    library[name] ??
    (throw StateError('The compute bundle has no $name entry.'));

/// A view of all of [buffer].
gpu.BufferView wholeBuffer(gpu.DeviceBuffer buffer) =>
    gpu.BufferView(buffer, offsetInBytes: 0, lengthInBytes: buffer.sizeInBytes);

/// A host-visible upload per frame in flight, grown as needed.
final class ComputeUploadRing {
  final List<gpu.DeviceBuffer?> _buffers = List.filled(_ringSize, null);

  gpu.BufferView upload(int frame, TypedData data) => uploadAll(frame, [data]);

  /// Uploads [parts] one after another.
  gpu.BufferView uploadAll(int frame, List<TypedData> parts) {
    final length = parts.fold(0, (sum, part) => sum + part.lengthInBytes);
    final slot = frame % _ringSize;
    var buffer = _buffers[slot];
    if (buffer == null || buffer.sizeInBytes < length) {
      buffer = _buffers[slot] = gpu.gpuContext.createDeviceBuffer(
        gpu.StorageMode.hostVisible,
        math.max(256, length * 2),
      );
    }
    debugCountTraffic('upload traced light', length);
    var at = 0;
    for (final part in parts) {
      buffer.overwrite(
        ByteData.sublistView(part),
        destinationOffsetInBytes: at,
      );
      at += part.lengthInBytes;
    }
    return gpu.BufferView(buffer, offsetInBytes: 0, lengthInBytes: length);
  }
}

/// Filters a texture clamped at its edges.
final gpu.SamplerOptions giLinearClampSampler = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.linear,
  magFilter: gpu.MinMagFilter.linear,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);
final gpu.SamplerOptions _mipLinearClamp = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.linear,
  magFilter: gpu.MinMagFilter.linear,
  mipFilter: gpu.MipFilter.linear,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);
final gpu.SamplerOptions _equirect = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.linear,
  magFilter: gpu.MinMagFilter.linear,
  mipFilter: gpu.MipFilter.linear,
  widthAddressMode: gpu.SamplerAddressMode.repeat,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);

/// Filters prefiltered radiance in the layout [cube] names.
gpu.SamplerOptions giRadianceSampler({required bool cube}) =>
    cube ? _mipLinearClamp : _equirect;

final gpu.SamplerOptions _materialSource = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.linear,
  magFilter: gpu.MinMagFilter.linear,
  mipFilter: gpu.MipFilter.linear,
  widthAddressMode: gpu.SamplerAddressMode.repeat,
  heightAddressMode: gpu.SamplerAddressMode.repeat,
);

final gpu.DeviceBuffer _fullscreenBuffer = gpu.gpuContext
    .createDeviceBufferWithCopy(
      ByteData.sublistView(
        Float32List.fromList(<double>[
          -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
          -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
        ]),
      ),
    );

/// Keeps a [GiScene]'s GPU side current for the kernels that trace it: the
/// skinned meshes' bottom levels and the material atlas.
class GiSceneCompute {
  GiSceneCompute(gpu.ShaderLibrary library)
    : _skinTriangles = computeShaderEntry(library, 'GiSkinTriangles'),
      _refit = computeShaderEntry(library, 'GiRefit'),
      _materialTile = computeShaderEntry(library, 'GiMaterialTileFragment') {
    _skinTrianglesPipeline = gpu.createComputePipeline(_skinTriangles);
    _refitPipeline = gpu.createComputePipeline(_refit);
  }

  final gpu.Shader _skinTriangles;
  final gpu.Shader _refit;
  final gpu.Shader _materialTile;
  late final gpu.GpuComputePipeline _skinTrianglesPipeline;
  late final gpu.GpuComputePipeline _refitPipeline;
  final ComputeUploadRing _tileInfo = ComputeUploadRing();

  /// Rebuilds the triangles of each of [skinned] from this frame's skinned
  /// vertices, then refits its tree a level at a time, deepest first.
  void encodeSkinned(
    gpu.GpuComputePass pass,
    GiScene scene,
    List<(gpu.BufferView, GiSkinnedRegion)> skinned,
    TransientWriter transients,
  ) {
    if (skinned.isEmpty) return;
    final nodes = wholeBuffer(scene.blasNodes);
    final triangles = wholeBuffer(scene.blasTriangles);
    // TODO(gi-trace-dynamic): batch every skinned mesh's level into one
    // dispatch instead of one per mesh per level.
    for (final (vertices, region) in skinned) {
      final skin = _skinTriangles;
      pass
        ..clearBindings()
        ..bindPipeline(_skinTrianglesPipeline)
        ..bindStorageBuffer(
          gpu.getStorageBufferSlot(skin, 'Vertices'),
          vertices,
        )
        ..bindStorageBuffer(
          gpu.getStorageBufferSlot(skin, 'Corners'),
          wholeBuffer(scene.corners),
        )
        ..bindStorageBuffer(
          gpu.getStorageBufferSlot(skin, 'Triangles'),
          triangles,
        )
        ..bindUniform(
          skin.cachedUniformSlot('SkinTriangleInfo'),
          transients.emplace(
            ByteData.sublistView(
              Float32List.fromList([
                region.triangleBase.toDouble(),
                region.triangleCount.toDouble(),
                region.cornerBase.toDouble(),
                0,
              ]),
            ),
          ),
        )
        ..dispatch(computeGroups(region.triangleCount));
      final refit = _refit;
      pass
        ..clearBindings()
        ..bindPipeline(_refitPipeline)
        ..bindStorageBuffer(gpu.getStorageBufferSlot(refit, 'Nodes'), nodes)
        ..bindStorageBuffer(
          gpu.getStorageBufferSlot(refit, 'Triangles'),
          triangles,
        )
        ..bindStorageBuffer(
          gpu.getStorageBufferSlot(refit, 'Order'),
          wholeBuffer(scene.refitOrder),
        );
      final starts = region.levelStarts;
      for (var level = 0; level + 1 < starts.length; level++) {
        final count = starts[level + 1] - starts[level];
        if (count == 0) continue;
        pass
          ..bindUniform(
            refit.cachedUniformSlot('RefitInfo'),
            transients.emplace(
              ByteData.sublistView(
                Float32List.fromList([
                  region.nodeBase.toDouble(),
                  region.triangleBase.toDouble(),
                  (region.orderBase + starts[level]).toDouble(),
                  count.toDouble(),
                ]),
              ),
            ),
          )
          ..dispatch(computeGroups(count));
      }
    }
  }

  // The mip level of [source] whose texels best match a tile's.
  static double _tileLevel(gpu.Texture? source, int edge) => source == null
      ? 0.0
      : math.max(
          0.0,
          math.log(math.max(source.width, source.height) / edge) / math.ln2,
        );

  /// Renders the material [atlas] when the set of textures changed.
  void renderMaterialAtlas(GiMaterialAtlas atlas, int frame) {
    final changed = atlas.takeChanged();
    if (changed == null) return;
    if (changed.isEmpty) {
      atlas.texture = null;
      return;
    }
    final height = atlas.heightFor(changed.length);
    var target = atlas.texture;
    if (target == null || target.height != height) {
      target = atlas.texture = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        atlas.width,
        height,
        format: gpu.PixelFormat.r16g16b16a16Float,
        enableRenderTargetUsage: true,
        enableShaderReadUsage: true,
      );
    }
    final commandBuffer = gpu.gpuContext.createCommandBuffer();
    final renderPass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(
          texture: target,
          loadAction: gpu.LoadAction.clear,
          clearValue: Vector4(1, 1, 1, 1),
        ),
      ),
    );
    renderPass
      ..setColorBlendEnable(false)
      ..setCullMode(gpu.CullMode.none)
      ..setPrimitiveType(gpu.PrimitiveType.triangle);
    final vertex = baseShaderLibrary['FullscreenVertex']!;
    final view = gpu.BufferView(
      _fullscreenBuffer,
      offsetInBytes: 0,
      lengthInBytes: 6 * 2 * 4,
    );
    const edge = GiMaterialAtlas.tileEdge;
    // One uniform block per tile, uploaded together.
    final tileInfo = Float32List(changed.length * 64);
    for (var i = 0; i < changed.length; i++) {
      final (:color, :metalness, :metallicFactor) = changed[i];
      tileInfo
        ..[i * 64] = ((i % GiMaterialAtlas.tilesPerRow) * edge).toDouble()
        ..[i * 64 + 1] = ((i ~/ GiMaterialAtlas.tilesPerRow) * edge).toDouble()
        ..[i * 64 + 2] = edge.toDouble()
        ..[i * 64 + 3] = _tileLevel(color, edge)
        ..[i * 64 + 4] = metallicFactor
        ..[i * 64 + 5] = _tileLevel(metalness, edge);
    }
    final infoView = _tileInfo.upload(frame, tileInfo);
    for (var i = 0; i < changed.length; i++) {
      renderPass
        ..clearBindings()
        ..bindPipeline(resolvePipeline(vertex, _materialTile));
      bindVertexBufferCompat(renderPass, view, 6);
      renderPass
        ..bindTexture(
          _materialTile.cachedUniformSlot('source'),
          changed[i].color ?? Material.getWhitePlaceholderTexture(),
          sampler: _materialSource,
        )
        ..bindTexture(
          _materialTile.cachedUniformSlot('metalness'),
          changed[i].metalness ?? Material.getWhitePlaceholderTexture(),
          sampler: _materialSource,
        )
        ..bindUniform(
          _materialTile.cachedUniformSlot('TileInfo'),
          gpu.BufferView(
            infoView.buffer,
            offsetInBytes: i * 256,
            lengthInBytes: 32,
          ),
        );
      drawCompat(renderPass, 6);
    }
    rendererSubmissions.submit(commandBuffer);
  }
}
