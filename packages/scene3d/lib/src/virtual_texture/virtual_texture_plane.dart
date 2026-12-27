import 'package:vector_math/vector_math.dart';

/// A plane to lay a runtime virtual texture out on, for a surface looked up by
/// world position. Places meshes and decals in the texture.
///
/// Has to match what the material looks up. For [VirtualTexturePlane.xz] that
/// is `GetWorldPosition().xz`. A surface looked up by its texture coordinates
/// needs no plane.
/// {@category Rendering}
class VirtualTexturePlane {
  /// [uAxis], [vAxis], and [normal] are unit world directions at right angles.
  /// The surface is seen from the side [normal] points to.
  VirtualTexturePlane({
    required Vector3 uAxis,
    required Vector3 vAxis,
    required Vector3 normal,
  }) : _uAxis = uAxis.clone(),
       _vAxis = vAxis.clone(),
       _normal = normal.clone();

  /// The ground of a Y-up world: `(x, z)`.
  VirtualTexturePlane.xz()
    : this(
        uAxis: Vector3(1, 0, 0),
        vAxis: Vector3(0, 0, 1),
        normal: Vector3(0, 1, 0),
      );

  /// The ground of a Z-up world: `(x, y)`.
  VirtualTexturePlane.xy()
    : this(
        uAxis: Vector3(1, 0, 0),
        vAxis: Vector3(0, 1, 0),
        normal: Vector3(0, 0, 1),
      );

  final Vector3 _uAxis;
  final Vector3 _vAxis;
  final Vector3 _normal;

  Vector3 get normal => _normal.clone();

  /// Takes world space to `(u, v, height)`, for `VirtualTextureDraw`.
  Matrix4 get transform => Matrix4.identity()
    ..setRow(0, Vector4(_uAxis.x, _uAxis.y, _uAxis.z, 0))
    ..setRow(1, Vector4(_vAxis.x, _vAxis.y, _vAxis.z, 0))
    ..setRow(2, Vector4(_normal.x, _normal.y, _normal.z, 0));

  /// [world] as `(u, v, height)`.
  Vector3 project(Vector3 world) =>
      Vector3(world.dot(_uAxis), world.dot(_vAxis), world.dot(_normal));

  /// The world point at `(u, v, height)`.
  Vector3 unproject(double u, double v, double height) =>
      _uAxis * u + _vAxis * v + _normal * height;
}
