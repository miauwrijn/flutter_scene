import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart' as vm;

void main() {
  test('refuses settings that would break the bounds or the shader', () {
    expect(() => SurfaceSway(strength: -1), throwsArgumentError);
    expect(() => SurfaceSway(strength: double.nan), throwsArgumentError);
    expect(() => SurfaceSway(height: 0), throwsArgumentError);
    expect(() => SurfaceSway(gustLength: 0), throwsArgumentError);
    expect(() => SurfaceSway(speed: double.infinity), throwsArgumentError);
    expect(() => SurfaceSway().turbulence = -0.1, throwsArgumentError);
  });

  test('packs a unit direction', () {
    final out = Float32List(SurfaceSway.packedFloats);
    SurfaceSway(direction: vm.Vector2(3, 4)).pack(out, 0);
    expect(out[4], closeTo(0.6, 1e-6));
    expect(out[5], closeTo(0.8, 1e-6));
  });

  test('packs which way is up', () {
    final out = Float32List(SurfaceSway.packedFloats);
    SurfaceSway().pack(out, 0);
    expect(out.sublist(8), [0, 0, 0, 0]);
    SurfaceSway(
      upAxis: SurfaceSwayUpAxis.z,
      meshUp: vm.Vector3(0, 0, 3),
    ).pack(out, 0);
    expect(out.sublist(8), [0, 0, 1, 1]);
    expect(() => SurfaceSway(meshUp: vm.Vector3.zero()), throwsArgumentError);
  });

  test('an instance keeps its draw distance', () {
    final mesh = InstancedMesh(
      geometry: CuboidGeometry(vm.Vector3.all(1)),
      material: PhysicallyBasedMaterial(),
    );
    final identity = vm.Matrix4.identity();
    mesh
      ..addInstance(identity)
      ..addInstance(identity, drawDistance: 5)
      ..setInstanceDrawDistance(0, 9)
      ..removeInstanceAt(0);
    expect(mesh.instanceDrawDistanceAt(0), 5);
    expect(() => mesh.setInstanceDrawDistance(0, -1), throwsArgumentError);
    expect(
      () => mesh.addInstance(identity, drawDistance: double.nan),
      throwsArgumentError,
    );
    expect(mesh.instanceCount, 1);
  });

  test('a material reaches as far as its sway', () {
    final material = PhysicallyBasedMaterial();
    expect(material.surfaceReach, 0);
    material.sway = SurfaceSway(strength: 0.3);
    expect(material.surfaceReach, 0.3);
    material.sway!.direction = vm.Vector2.zero();
    expect(material.surfaceReach, 0);
  });
}
