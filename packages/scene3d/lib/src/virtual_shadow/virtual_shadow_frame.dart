import 'dart:typed_data';

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';

/// What the shaders need to look up a virtual shadow map this frame.
class VirtualShadowFrame {
  /// Creates the record. See virtual_shadow.glsl for the vectors.
  VirtualShadowFrame({
    required this.worldToLight,
    required this.grid,
    required this.atlas,
    required this.pixel,
    required this.eye,
    required this.hasDirectional,
    this.suns = const {},
    this.sunTableRow = 0,
    this.faintestLight = 0.0,
    Vector3? eyePosition,
  }) : eyePosition = eyePosition ?? Vector3.zero();

  /// World space to light space.
  final Matrix4 worldToLight;

  /// Levels, level 0's page size, pages per pool row, the table's first row.
  final Vector4 grid;

  /// One atlas texel in UV in xy, 1 / depth range in z, and the rays per pixel
  /// in w.
  final Vector4 atlas;

  /// A pixel's width as x + y * view depth, and in z the least width that
  /// matters under the filter. In w the distance `Scene.depthOfField` focuses
  /// on.
  final Vector4 pixel;

  /// The eye in light space in xy, the samples per ray in z, and in w how fast
  /// the blur of `Scene.depthOfField` grows with the distance from its focus.
  final Vector4 eye;

  /// Whether the primary directional light is in the map.
  final bool hasDirectional;

  /// The clipmaps of the other directional lights, by their index.
  final Map<int, VirtualShadowClipmap> suns;

  /// The first atlas row of the page tables of [suns].
  final int sunTableRow;

  /// `VirtualShadowMap.faintestLight`.
  final double faintestLight;

  /// The eye in the world.
  final Vector3 eyePosition;

  /// Writes the 32 floats that take the place of the first two cascade
  /// matrices, from [offset].
  void pack(Float32List out, int offset) {
    out.setRange(offset, offset + 16, worldToLight.storage);
    out.setRange(offset + 16, offset + 20, grid.storage);
    out.setRange(offset + 20, offset + 24, atlas.storage);
    out.setRange(offset + 24, offset + 28, pixel.storage);
    out.setRange(offset + 28, offset + 32, eye.storage);
  }

  /// Writes the 32 floats after those of [pack], for the last two matrices.
  void packSuns(Float32List out, int offset) {
    if (suns.isEmpty) return;
    suns.forEach((index, clipmap) {
      final place = index - kVirtualShadowFirstSunMap;
      final toLight = clipmap.worldToLight.storage;
      for (var column = 0; column < 4; column++) {
        out[offset + place * 8 + column] = toLight[column * 4];
        out[offset + place * 8 + 4 + column] = toLight[column * 4 + 1];
      }
      out[offset + 24 + place] = toLight[14];
    });
    out[offset + 27] = sunTableRow.toDouble();
    out[offset + 28] = eyePosition.x;
    out[offset + 29] = eyePosition.y;
    out[offset + 30] = eyePosition.z;
  }

  /// The record as if the light with clipmap [index] were the primary one.
  VirtualShadowFrame withPrimary(int index) {
    final clipmap = suns[index]!;
    return VirtualShadowFrame(
      hasDirectional: true,
      worldToLight: clipmap.worldToLight,
      grid: grid.clone()
        ..w =
            (sunTableRow +
                    (index - kVirtualShadowFirstSunMap) *
                        kVirtualShadowPagesPerSide)
                .toDouble(),
      atlas: atlas,
      pixel: pixel.clone()..z = 0.0,
      eye: eye.clone()
        ..x = clipmap.eyeX
        ..y = clipmap.eyeY,
    );
  }
}
