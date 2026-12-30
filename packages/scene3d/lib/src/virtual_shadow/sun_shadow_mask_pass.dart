import 'dart:typed_data';

import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/light.dart';
import 'package:scene3d/src/material/material.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/shadow_pass.dart'
    show kShadowMapBlackboardKey;
import 'package:scene3d/src/render/ssao_pass.dart'
    show kSsaoTextureBlackboardKey;
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_debug_pass.dart'
    show virtualShadowViewToWorld;
import 'package:scene3d/src/virtual_shadow/virtual_shadow_frame.dart';

/// Looks the sun's shadow up once per screen pixel, on the surfaces of the
/// depth prepass, and writes it into the occlusion texture for the opaque
/// materials to read.
///
/// The published texture has the size of the view. Red is the ambient
/// occlusion, green the sun's visibility (with the contact shadow in it), and
/// blue and alpha are laid out as the occlusion pass wrote them. Needs the
/// prepass at the view's size, with normals.
class SunShadowMaskPass extends RenderGraphPass {
  SunShadowMaskPass({
    required this.light,
    required this.lightDirection,
    required this.frame,
    required this.camera,
    required this.projection,
    required this.dimensions,
    required this.shadowEnd,
    required this.jitterNdc,
    required this.hasOcclusion,
    required this.hasBentNormals,
    required this.hasContactShadows,
  });

  final DirectionalLight light;
  final Vector3 lightDirection;
  final VirtualShadowFrame frame;
  final Camera camera;
  final ProjectionParams projection;
  final Size2D dimensions;

  /// The view depth where the shadows end, or 0 for never.
  final double shadowEnd;

  /// How far the prepass was moved for temporal anti-aliasing, in normalized
  /// device coordinates. Far away, a part of a pixel is more than the bias.
  final Vector2 jitterNdc;

  /// What the occlusion pass left on the blackboard.
  final bool hasOcclusion;
  final bool hasBentNormals;
  final bool hasContactShadows;

  static final gpu.Shader _vertexShader =
      baseShaderLibrary['FullscreenVertex']!;
  static final gpu.Shader _fragmentShader =
      baseShaderLibrary['SunShadowMaskFragment']!;

  static final gpu.DeviceBuffer _quad = gpu.gpuContext
      .createDeviceBufferWithCopy(
        ByteData.sublistView(
          Float32List.fromList(<double>[
            -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
            -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
          ]),
        ),
      );

  static final gpu.SamplerOptions _nearestClamp = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );
  static final gpu.SamplerOptions _linearClamp = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.linear,
    magFilter: gpu.MinMagFilter.linear,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  @override
  String get name => 'SunShadowMaskPass';

  @override
  void execute(RenderGraphContext context) {
    final depth = context.blackboard.require<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    final shadowMap = context.blackboard.require<gpu.Texture>(
      kShadowMapBlackboardKey,
    );
    final occlusion = context.blackboard.get<gpu.Texture>(
      kSsaoTextureBlackboardKey,
    );
    final output = context.texturePool.acquireScoped(
      TransientTextureDescriptor.color(
        width: dimensions.width.toInt(),
        height: dimensions.height.toInt(),
        format: gpu.PixelFormat.r8g8b8a8UNormInt,
        debugName: 'sun_shadow_mask',
      ),
    );
    final direction = lightDirection.normalized();
    final info = Float32List(104);
    frame.pack(info, 0);
    info
      ..[64] = direction.x
      ..[65] = direction.y
      ..[66] = direction.z
      ..[67] = light.effectiveShadowFilter.index.toDouble()
      ..[71] = light.angularRadius
      ..setAll(72, virtualShadowViewToWorld(camera).storage)
      ..[88] = projection.scaleX
      ..[89] = projection.scaleY
      ..[90] = !hasOcclusion || occlusion == null
          ? 0.0
          : hasBentNormals
          ? 2.0
          : 1.0
      ..[91] = hasContactShadows ? 1.0 : 0.0
      ..[92] = projection.offsetX + jitterNdc.x
      ..[93] = projection.offsetY + jitterNdc.y
      ..[94] = projection.orthographic ? 1.0 : 0.0
      ..[95] = projection.far * 0.999
      ..[96] = shadowEnd
      ..[97] = light.shadowFadeRange
      ..[98] = light.shadowStrength.clamp(0.0, 1.0)
      ..[100] = light.shadowDepthBias
      ..[101] = light.shadowNormalBias
      ..[102] = light.shadowSoftness;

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
      _fragmentShader.cachedUniformSlot('SunShadowMaskInfo'),
      context.transientsBuffer.emplace(ByteData.sublistView(info)),
    );
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot('linear_depth'),
      depth,
      sampler: _nearestClamp,
    );
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot('shadow_map'),
      shadowMap,
      sampler: _nearestClamp,
    );
    pass.bindTexture(
      _fragmentShader.cachedUniformSlot('ao_texture'),
      Material.whitePlaceholder(occlusion),
      sampler: _linearClamp,
    );
    drawCompat(pass, 6);
    context.finishCommandBuffer(commandBuffer);
    if (occlusion != null) context.texturePool.releaseScoped(occlusion);
    context.blackboard.set(kSsaoTextureBlackboardKey, output);
  }
}
