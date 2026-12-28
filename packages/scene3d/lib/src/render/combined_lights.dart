import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;

import 'package:scene3d/src/light.dart';
import 'package:scene3d/src/material/engine_lighting.dart';
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';

/// Sums the point and spot lights of [lighting] at every other pixel of
/// [linearDepth], a depth prepass with normals, and returns the texture that
/// `combined_light.glsl` describes. Null when they cannot be summed: there are
/// none, the view has no froxels, or an area light is among them.
gpu.Texture? encodeCombinedLights(
  RenderGraphContext context,
  Lighting lighting,
  gpu.Texture linearDepth,
) {
  if (lighting.punctualParamsCount == 0 ||
      lighting.froxels == null ||
      lighting.rectAreaLightCount > 0) {
    return null;
  }
  final output = context.texturePool.acquire(
    TransientTextureDescriptor.color(
      width: (linearDepth.width + 1) ~/ 2,
      height: (linearDepth.height + 1) ~/ 2,
      format: gpu.PixelFormat.r32g32b32a32Float,
      debugName: 'combined_lights',
    ),
  );
  EngineLightingUniforms.packInto(_info, lighting, lighting.environmentMap);
  final commandBuffer = context.beginCommandBuffer();
  final pass = commandBuffer.createRenderPass(
    gpu.RenderTarget.singleColor(gpu.ColorAttachment(texture: output)),
  );
  pass.bindPipeline(resolvePipeline(_vertexShader, _fragmentShader));
  pass.setColorBlendEnable(false);
  pass.setCullMode(gpu.CullMode.none);
  pass.setPrimitiveType(gpu.PrimitiveType.triangle);
  bindVertexBufferCompat(
    pass,
    gpu.BufferView(_quad, offsetInBytes: 0, lengthInBytes: 48),
    6,
  );
  pass.bindUniform(
    _fragmentShader.cachedUniformSlot('FragInfo'),
    context.transientsBuffer.emplace(ByteData.sublistView(_info)),
  );
  for (final (name, texture) in [
    ('linear_depth', linearDepth),
    ('shadow_map', Material.whitePlaceholder(lighting.shadowMap)),
    (
      'punctual_lights',
      Material.whitePlaceholder(lighting.punctualParamsTexture),
    ),
    (
      'punctual_index',
      Material.whitePlaceholder(lighting.punctualIndexTexture),
    ),
  ]) {
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot(name),
      texture,
      sampler: _nearestClamp,
    );
  }
  drawCompat(pass, 6);
  context.finishCommandBuffer(commandBuffer);
  return output;
}

final Float32List _info = Float32List(
  EngineLightingUniforms.fragInfoFloatCount,
);
final gpu.Shader _vertexShader = baseShaderLibrary['FullscreenVertex']!;
final gpu.Shader _fragmentShader = baseShaderLibrary['CombinedLightsFragment']!;
final gpu.SamplerOptions _nearestClamp = gpu.SamplerOptions(
  minFilter: gpu.MinMagFilter.nearest,
  magFilter: gpu.MinMagFilter.nearest,
  widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
  heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
);
final gpu.DeviceBuffer _quad = gpu.gpuContext.createDeviceBufferWithCopy(
  ByteData.sublistView(
    Float32List.fromList(<double>[
      -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
      -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
    ]),
  ),
);
