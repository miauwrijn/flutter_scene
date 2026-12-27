import 'dart:typed_data';

import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/components/directional_light_component.dart';
import 'package:scene3d/src/light.dart';
import 'package:scene3d/src/render/depth_prepass.dart'
    show kLinearDepthBlackboardKey;
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/resolve_pass.dart'
    show kDisplayColorBlackboardKey;
import 'package:scene3d/src/render/shadow_pass.dart'
    show kShadowMapBlackboardKey;
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_frame.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_lights.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_map.dart';

/// Turns view space (right, up, forward) into world space for [camera].
Matrix4 virtualShadowViewToWorld(Camera camera) {
  final forward = camera.forward.normalized();
  final right = forward.cross(camera.up)..normalize();
  final up = right.cross(forward)..normalize();
  final position = camera.position;
  return Matrix4(
    right.x,
    right.y,
    right.z,
    0.0, //
    up.x,
    up.y,
    up.z,
    0.0, //
    forward.x,
    forward.y,
    forward.z,
    0.0, //
    position.x,
    position.y,
    position.z,
    1.0,
  );
}

/// Draws a [VirtualShadowDebugView] over the finished picture.
class VirtualShadowDebugPass extends RenderGraphPass {
  VirtualShadowDebugPass({
    required this.settings,
    required this.light,
    required this.lightDirection,
    required this.frame,
    required this.camera,
    required this.projection,
    required this.pixelSize,
    required this.localLights,
    required this.uploadPageStates,
    required this.output,
  });

  final VirtualShadowMap settings;
  final DirectionalLight light;
  final Vector3 lightDirection;
  final VirtualShadowFrame frame;
  final Camera camera;
  final ProjectionParams projection;
  final Size2D pixelSize;

  final VirtualShadowLocalLights localLights;

  /// Uploads the page states, a texel per pool slot.
  final gpu.Texture Function() uploadPageStates;

  final gpu.Texture output;

  static final gpu.Shader _vertexShader =
      baseShaderLibrary['FullscreenVertex']!;
  static final gpu.Shader _fragmentShader =
      baseShaderLibrary['VirtualShadowDebugFragment']!;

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

  @override
  String get name => 'VirtualShadowDebug';

  @override
  void execute(RenderGraphContext context) {
    final color = context.blackboard.require<gpu.Texture>(
      kDisplayColorBlackboardKey,
    );
    final depth = context.blackboard.require<gpu.Texture>(
      kLinearDepthBlackboardKey,
    );
    final shadowMap = context.blackboard.require<gpu.Texture>(
      kShadowMapBlackboardKey,
    );
    final pageStates = uploadPageStates();
    final direction = lightDirection.normalized();
    final info = Float32List(220);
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
      ..[90] = settings.debugSplit ?? 0.0
      ..[91] = settings.debugView.index.toDouble()
      ..[92] = projection.offsetX
      ..[93] = projection.offsetY
      ..[94] = projection.orthographic ? 1.0 : 0.0
      ..[95] = projection.far * 0.999
      ..[96] = 1.0 / pageStates.width
      ..[97] = 1.0 / pageStates.height
      ..[99] = pixelSize.width / pixelSize.height
      ..[100] = light.shadowDepthBias
      ..[101] = light.shadowNormalBias
      ..[102] = light.shadowSoftness;
    final local = settings.debugLight;
    if (local != null && local is! DirectionalLightComponent) {
      info[103] = 1.0;
      localLights.packDebug(local, info, 104);
    }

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
      _fragmentShader.cachedUniformSlot('VirtualShadowDebugInfo'),
      context.transientsBuffer.emplace(ByteData.sublistView(info)),
    );
    for (final (name, texture) in [
      ('scene_color', color),
      ('linear_depth', depth),
      ('shadow_map', shadowMap),
      ('page_states', pageStates),
    ]) {
      pass.bindTexture(
        _fragmentShader.cachedUniformSlot(name),
        texture,
        sampler: _nearestClamp,
      );
    }
    drawCompat(pass, 6);
    context.finishCommandBuffer(commandBuffer);
    context.blackboard.set(kDisplayColorBlackboardKey, output);
  }
}
