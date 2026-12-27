import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/render/depth_prepass.dart'
    show kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/render/velocity_pass.dart'
    show kVelocityBlackboardKey;
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_gpu.dart';

/// Adds the motion of virtual geometry to the frame's velocity, for the
/// temporal passes that follow.
class VirtualGeometryMotionPass extends RenderGraphPass {
  VirtualGeometryMotionPass(this._library, this._from);

  final gpu.ShaderLibrary _library;
  final VirtualGeometryGpu _from;

  static final gpu.Shader _vertexShader =
      baseShaderLibrary['FullscreenVertex']!;
  static final gpu.SamplerOptions _nearest = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  @override
  String get name => 'VirtualGeometryMotionPass';

  @override
  void execute(RenderGraphContext context) {
    final motion = _from.motion;
    final depth = context.blackboard.get<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    if (motion == null || depth == null) return;
    final below = context.blackboard.get<gpu.Texture>(kVelocityBlackboardKey);
    // A new texture, since the one below may be tied to a depth attachment.
    final output = context.texturePool.acquire(
      TransientTextureDescriptor(
        width: motion.width,
        height: motion.height,
        format: gpu.PixelFormat.r16g16b16a16Float,
        debugName: 'virtual_geometry_velocity',
        attachmentKey: 'no_depth',
      ),
    );
    final shader = _library['VirtualGeometryMotionFragment']!;
    final commandBuffer = context.beginCommandBuffer();
    final pass = commandBuffer.createRenderPass(
      gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(texture: output, clearValue: Vector4.zero()),
      ),
    );
    pass
      ..bindPipeline(resolvePipeline(_vertexShader, shader))
      ..setColorBlendEnable(false)
      ..setCullMode(gpu.CullMode.none)
      ..setPrimitiveType(gpu.PrimitiveType.triangle);
    bindVertexBufferCompat(
      pass,
      context.transientsBuffer.emplace(
        ByteData.sublistView(
          Float32List.fromList([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
        ),
      ),
      6,
    );
    pass.bindUniform(
      shader.cachedUniformSlot('GeometryMotionInfo'),
      context.transientsBuffer.emplace(
        ByteData.sublistView(
          Float32List.fromList([below == null ? 0 : 1, 0, 0, 0]),
        ),
      ),
    );
    for (final (name, texture) in [
      ('geometry_motion', motion),
      ('motion_below', below ?? motion),
      ('linear_depth', depth),
    ]) {
      pass.bindTexture(
        shader.cachedUniformSlot(name),
        texture,
        sampler: _nearest,
      );
    }
    drawCompat(pass, 6);
    context.finishCommandBuffer(commandBuffer);
    context.blackboard.set(kVelocityBlackboardKey, output);
  }
}
