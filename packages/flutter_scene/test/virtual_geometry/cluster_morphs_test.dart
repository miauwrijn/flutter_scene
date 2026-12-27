import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart' show MorphTargetData;
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';

void main() {
  const vertices = 300, targets = 20;
  final random = math.Random(4);
  // Each target moves some of the vertices, by an amount of its own.
  Float32List deltas(double size) => Float32List.fromList([
    for (var t = 0; t < targets; t++)
      for (var v = 0; v < vertices; v++)
        for (var k = 0; k < 3; k++)
          v % targets == t || v % 7 == 0 && t < 3
              ? (random.nextDouble() * 2 - 1) * size * (t + 1)
              : 0.0,
  ]);
  final data = MorphTargetData(
    vertexCount: vertices,
    targetCount: targets,
    positionDeltas: deltas(0.1),
    normalDeltas: deltas(0.02),
    targetNames: [for (var t = 0; t < targets; t++) 'målet $t'],
    defaultWeights: Float32List(targets)..[2] = 0.5,
  );
  final morphs = ClusterMorphs.pack(data);

  void expectSame(MorphTargetData got) {
    for (var t = 0; t < targets; t++) {
      for (var i = t * vertices * 3; i < (t + 1) * vertices * 3; i++) {
        expect(
          got.positionDeltas[i],
          closeTo(data.positionDeltas[i], 0.1 * (t + 1) / 1000),
        );
        expect(
          got.normalDeltas![i],
          closeTo(data.normalDeltas![i], 0.02 * (t + 1) / 250),
        );
      }
    }
    expect(got.targetNames, data.targetNames);
    expect(got.defaultWeights, data.defaultWeights);
  }

  test('keeps every target of a vertex', () {
    expectSame(morphs.toTargets());
    // Far less than an entry for each vertex and target.
    expect(
      morphs.entries.length,
      lessThan(vertices * targets * ClusterMorphs.entryWords ~/ 5),
    );
  });

  test('survives a file', () {
    final bytes = BytesBuilder();
    for (final part in morphs.toParts()) {
      bytes.add(Uint8List.sublistView(part));
    }
    final words = Uint32List.sublistView(bytes.toBytes());
    var at = 0;
    final again = ClusterMorphs.read(
      (count) => Uint32List.sublistView(words, at, at += count),
    );
    expect(at, words.length);
    expectSame(again.toTargets());
  });

  test('takes the vertices asked for, with only their entries', () {
    final picked = Int32List.fromList([5, 5, 0, 17]);
    final few = morphs.gather(picked).compacted();
    final all = morphs.toTargets(), some = few.toTargets();
    for (var t = 0; t < targets; t++) {
      for (final (i, v) in picked.indexed) {
        for (var k = 0; k < 3; k++) {
          expect(
            some.positionDeltas[(t * picked.length + i) * 3 + k],
            all.positionDeltas[(t * vertices + v) * 3 + k],
          );
        }
      }
    }
    expect(few.entries.length, lessThan(morphs.entries.length ~/ 10));
  });

  test('moves no vertex further than its reach', () {
    final weights = Float32List.fromList([
      for (var t = 0; t < targets; t++) random.nextDouble() * 3 - 1.5,
    ]);
    final reach = morphs.reachOf(weights);
    final moved = Float64List(vertices * 3);
    for (var v = 0; v < vertices; v++) {
      morphs.addOffset(morphs.entries, morphs.runs[v], weights, moved, v * 3);
      final far = math.sqrt(
        moved[v * 3] * moved[v * 3] +
            moved[v * 3 + 1] * moved[v * 3 + 1] +
            moved[v * 3 + 2] * moved[v * 3 + 2],
      );
      expect(far, lessThanOrEqualTo(reach));
    }
  });

  test('refuses more targets than an entry can name', () {
    expect(
      () => ClusterMorphs.pack(
        MorphTargetData(
          vertexCount: 1,
          targetCount: ClusterMorphs.maxTargets + 1,
          positionDeltas: Float32List((ClusterMorphs.maxTargets + 1) * 3),
        ),
      ),
      throwsArgumentError,
    );
  });
}
