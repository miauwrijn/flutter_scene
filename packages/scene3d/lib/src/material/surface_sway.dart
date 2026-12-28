import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/material/fmat_material.dart';
import 'package:scene3d/src/material/physical_material_variant.dart';

/// Which way is up in the world a [SurfaceSway] blows through.
/// {@category Materials}
enum SurfaceSwayUpAxis { y, z }

/// Moves the surface of a `PhysicallyBasedMaterial` as wind does.
///
/// A point sways more the higher it is above the origin of its node, or of its
/// instance. Gusts travel over the ground along [direction], so neighbors move
/// one after the other. The scene's ticks drive it.
///
/// ```dart
/// leaves.sway = SurfaceSway(strength: 0.3, height: 6.0);
/// ```
///
/// Set [meshUp] for a mesh that is slanted to follow the ground, such as a patch
/// of grass on a slope, so that its foot stays where it is.
/// {@category Materials}
class SurfaceSway {
  SurfaceSway({
    double strength = 0.2,
    double startHeight = 0.0,
    double height = 1.0,
    Vector2? direction,
    double speed = 1.5,
    double gustLength = 12.0,
    double turbulence = 0.35,
    this.upAxis = SurfaceSwayUpAxis.y,
    Vector3? meshUp,
  }) : direction = direction ?? Vector2(1.0, 0.0) {
    this.strength = strength;
    this.startHeight = startHeight;
    this.height = height;
    this.speed = speed;
    this.gustLength = gustLength;
    this.turbulence = turbulence;
    this.meshUp = meshUp;
  }

  /// The farthest a point moves, in world units. Bounds grow by it, so more of
  /// the scene is drawn as it gets larger.
  double get strength => _strength;
  double _strength = 0.0;
  set strength(double value) {
    if (!(value >= 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'strength', 'must not be negative');
    }
    _strength = value;
  }

  /// How far above the origin the surface starts to move, in world units.
  double get startHeight => _startHeight;
  double _startHeight = 0.0;
  set startHeight(double value) {
    if (!value.isFinite) {
      throw ArgumentError.value(value, 'startHeight', 'must be finite');
    }
    _startHeight = value;
  }

  /// How far above [startHeight] the surface moves by the full [strength], in
  /// world units.
  double get height => _height;
  double _height = 1.0;
  set height(double value) => _height = _positive(value, 'height');

  /// Where the wind blows to over the ground, along x and z, or along x and y
  /// when [upAxis] is [SurfaceSwayUpAxis.z]. Its length does not matter, and
  /// nothing moves when it is zero.
  Vector2 direction;

  /// Which way is up in the world. The wind blows across it.
  SurfaceSwayUpAxis upAxis;

  /// The direction in the mesh that points up, or null to measure heights along
  /// the world's up.
  ///
  /// Heights are then measured from the ground plane of the mesh, which the
  /// transform of its node or instance may slant. Skinned meshes take it as a
  /// direction in the world.
  Vector3? get meshUp => _meshUp?.clone();
  Vector3? _meshUp;
  set meshUp(Vector3? value) {
    if (value != null && !(value.length2 > 0.0 && value.length2.isFinite)) {
      throw ArgumentError.value(value, 'meshUp', 'must be a direction');
    }
    _meshUp = value?.normalized();
  }

  /// How often a gust passes, in radians a second.
  double get speed => _speed;
  double _speed = 0.0;
  set speed(double value) {
    if (!value.isFinite) {
      throw ArgumentError.value(value, 'speed', 'must be finite');
    }
    _speed = value;
  }

  /// The distance between two gusts, in world units.
  double get gustLength => _gustLength;
  double _gustLength = 1.0;
  set gustLength(double value) => _gustLength = _positive(value, 'gustLength');

  /// How much of a faster, uneven movement is mixed in, from 0.
  double get turbulence => _turbulence;
  double _turbulence = 0.0;
  set turbulence(double value) {
    if (!(value >= 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'turbulence', 'must not be negative');
    }
    _turbulence = value;
  }

  static double _positive(double value, String name) {
    if (!(value > 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, name, 'must be positive');
    }
    return value;
  }

  /// The farthest a point moves with these settings.
  @internal
  double get reach => direction.length2 > 0.0 ? strength : 0.0;

  /// Writes the shape, the wind and the up direction that `surface_sway.glsl` reads.
  @internal
  void pack(Float32List out, int at) {
    final length = direction.length;
    out
      ..[at] = reach
      ..[at + 1] = startHeight
      ..[at + 2] = height
      ..[at + 3] = turbulence
      ..[at + 4] = length > 0.0 ? direction.x / length : 0.0
      ..[at + 5] = length > 0.0 ? direction.y / length : 0.0
      ..[at + 6] = speed
      ..[at + 7] = 2.0 * math.pi / gustLength
      ..[at + 8] = _meshUp?.x ?? 0.0
      ..[at + 9] = _meshUp?.y ?? 0.0
      ..[at + 10] = _meshUp?.z ?? 0.0
      ..[at + 11] = upAxis == SurfaceSwayUpAxis.z ? 1.0 : 0.0;
  }

  /// The floats [pack] writes.
  @internal
  static const int packedFloats = 12;

  /// The seconds the scene being drawn has ticked for.
  @internal
  static double sceneSeconds = 0.0;

  /// [sceneSeconds] when the scene was last drawn.
  @internal
  static double previousSceneSeconds = 0.0;

  /// Whether this moved a surface since the scene was last drawn.
  @internal
  bool get isMoving =>
      reach > 0.0 && speed != 0.0 && sceneSeconds != previousSceneSeconds;
}

/// The vertex stage that sways the meshes of a material.
@internal
class SurfaceSwayStage extends FmatMaterial {
  SurfaceSwayStage._({
    required super.fragmentShader,
    required super.metadata,
    required super.vertexShaders,
  }) : super.loaded();

  /// Creates the stage from the physical bundle, which has to be loaded.
  factory SurfaceSwayStage() {
    const entry = 'SurfaceSway';
    final assets = requirePhysicalBundleAssets();
    final metadata = (assets.metadata[entry] as Map).cast<String, Object?>();
    final vertex = (metadata['vertex'] as Map).cast<String, Object?>();
    return SurfaceSwayStage._(
      fragmentShader: assets.library[entry]!,
      metadata: metadata,
      vertexShaders: {
        for (final MapEntry(:key, :value) in vertex.entries)
          key: assets.library[value as String]!,
      },
    );
  }

  final Float32List _packed = Float32List(SurfaceSway.packedFloats);

  /// Takes over [sway] for the draws that follow.
  void update(SurfaceSway sway) {
    sway.pack(_packed, 0);
    parameters
      ..setVec4('sway_shape', Vector4.fromFloat32List(_packed))
      ..setVec4(
        'sway_wind',
        Vector4.fromFloat32List(Float32List.sublistView(_packed, 4)),
      )
      ..setVec4(
        'sway_up',
        Vector4.fromFloat32List(Float32List.sublistView(_packed, 8)),
      )
      ..setFloat('sway_time', SurfaceSway.sceneSeconds);
  }
}
