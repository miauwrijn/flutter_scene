import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/gpu.dart' as gpu;

import 'package:scene3d/src/geometry/vertex_layout.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/render_pass_compat.dart';
import 'package:scene3d/src/render/uniform_slots.dart';
import 'package:scene3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene3d/src/shaders.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// Copies pages of shadow depth from a texture over what their slots hold,
/// where they are nearer to the light.
abstract final class VirtualShadowPageCopy {
  static final gpu.Shader _vertexShader =
      baseShaderLibrary['VirtualShadowGroupVertex']!;
  static final gpu.Shader _fragmentShader =
      baseShaderLibrary['ShadowCopyFragment']!;
  static const VertexLayoutDescriptor _layout = VertexLayoutDescriptor(
    buffers: [
      VertexBufferDescriptor(
        strideInBytes: 16,
        attributes: [
          VertexAttributeDescriptor(
            name: 'position',
            format: gpu.VertexFormat.float32x2,
          ),
          VertexAttributeDescriptor(
            name: 'source',
            format: gpu.VertexFormat.float32x2,
            offsetInBytes: 8,
          ),
        ],
      ),
    ],
  );

  /// Copies [pages], each from its corner in [source] to its slot in the
  /// target of [pass], in one draw.
  static void encode(
    gpu.RenderPass pass,
    gpu.Texture source,
    Iterable<(gpu.Viewport slot, (int, int) corner)> pages,
  ) {
    const page = kVirtualShadowPageTexels;
    var width = 0, height = 0;
    for (final (slot, _) in pages) {
      width = math.max(width, slot.x + page);
      height = math.max(height, slot.y + page);
    }
    if (width == 0) return;
    final corners = <double>[];
    for (final (slot, (sourceX, sourceY)) in pages) {
      for (final (x, y) in const [
        (0, 0),
        (1, 0),
        (0, 1),
        (0, 1),
        (1, 0),
        (1, 1),
      ]) {
        corners
          ..add(2.0 * (slot.x + x * page) / width - 1.0)
          ..add(1.0 - 2.0 * (slot.y + y * page) / height)
          ..add((sourceX + x * page) / source.width)
          ..add((sourceY + y * page) / source.height);
      }
    }
    final vertices = Float32List.fromList(corners);
    pass
      ..setViewport(gpu.Viewport(width: width, height: height))
      ..clearBindings()
      ..bindPipeline(
        resolvePipeline(_vertexShader, _fragmentShader, vertexLayout: _layout),
      )
      ..setColorBlendEnable(false)
      ..setCullMode(gpu.CullMode.none)
      ..setPrimitiveType(gpu.PrimitiveType.triangle)
      ..setDepthWriteEnable(true)
      ..setDepthCompareOperation(gpu.CompareFunction.lessEqual)
      ..bindVertexBuffer(instanceTransients.emplaceTyped(vertices))
      ..bindTexture(
        _fragmentShader.cachedUniformSlot('source_texture'),
        source,
      );
    drawCompat(pass, vertices.length ~/ 4);
  }
}
