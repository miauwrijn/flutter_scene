import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

void main() {
  InstancedMesh mesh() => InstancedMesh(
    geometry: CuboidGeometry(Vector3.all(1)),
    material: UnlitMaterial(),
  );

  test('many at once are the same as one by one', () {
    final random = math.Random(5);
    final one = mesh(), many = mesh();
    for (var round = 0; round < 3; round++) {
      final count = 1 + random.nextInt(40);
      final transforms = Float32List(count * 16);
      final colors = Float32List(count * 4);
      final distances = Float32List(count);
      for (var i = 0; i < count; i++) {
        final transform = Matrix4.translationValues(i * 1.0, round * 2.0, 0)
          ..rotateY(random.nextDouble())
          ..scaleByDouble(random.nextBool() ? -1 : 1, 1, 2, 1);
        final color = Vector4(random.nextDouble(), 0.5, 0.25, 1);
        transforms.setAll(i * 16, transform.storage);
        colors.setAll(i * 4, color.storage);
        distances[i] = i * 0.5;
        one.addInstance(transform, color: color, drawDistance: i * 0.5);
      }
      many.addInstances(transforms, colors: colors, drawDistances: distances);
    }
    for (final index in [0, 2, many.instanceCount - 3]) {
      one.removeInstanceAt(index);
      many.removeInstanceAt(index);
    }
    expect(many.instances, one.instances);
    expect(many.colors, one.colors);
    expect(many.drawDistances, one.drawDistances);
    expect(many.windingFlipped, one.windingFlipped);
    expect(many.windingFlipped, contains(true));
    expect(many.windingFlipped, contains(false));
    expect(many.aggregateBounds!.max, one.aggregateBounds!.max);
  });

  test('the winding follows a transform with perspective', () {
    final transform = Matrix4.identity()..setEntry(3, 2, 2);
    transform.setEntry(2, 3, 1);
    final copies = mesh()..addInstance(transform);
    expect(copies.windingFlipped.single, transform.determinant() < 0);
  });

  test('the lists stay the same objects', () {
    final copies = mesh();
    final list = copies.instances;
    for (var i = 0; i < 20; i++) {
      copies.addInstance(Matrix4.translationValues(i * 1.0, 0, 0));
    }
    expect(copies.instances, same(list));
    expect(list, hasLength(20));
    expect(() => list[20], throwsRangeError);
    copies.clearInstances();
    expect(list, isEmpty);
  });

  test('checks what it is given', () {
    final copies = mesh();
    expect(() => copies.addInstances(Float32List(15)), throwsArgumentError);
    expect(
      () => copies.addInstances(Float32List(16), colors: Float32List(3)),
      throwsArgumentError,
    );
    expect(
      () => copies.addInstances(Float32List(16), drawDistances: [-1]),
      throwsArgumentError,
    );
    expect(copies.instanceCount, 0);
  });
}
