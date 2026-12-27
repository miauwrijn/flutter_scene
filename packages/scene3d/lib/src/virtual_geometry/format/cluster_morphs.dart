import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/geometry/morph_targets.dart';

/// How morph targets move the vertices of a mesh.
///
/// Each vertex has a run with an entry for every target that moves it. Vertices
/// that move alike share one, so a target costs nothing where it does nothing.
class ClusterMorphs {
  ClusterMorphs({
    required this.targetNames,
    required this.defaultWeights,
    required this.scales,
    required this.runs,
    required this.entries,
  });

  /// The words of an entry: the position delta, 10 bits an axis with the top
  /// bit set in the last entry of a run, and then the normal delta, 8 bits an
  /// axis with the target above them.
  static const int entryWords = 2;

  /// The run of a vertex that no target moves.
  static const int noRun = 0x80000000;

  /// The most targets an entry can name.
  static const int maxTargets = 256;

  static const int _positionSteps = 511, _normalSteps = 127;

  final List<String> targetNames;
  final Float32List defaultWeights;

  /// For each target the length of a step of its position deltas and of its
  /// normal deltas.
  final Float32List scales;

  /// For each vertex the first entry of its run, or [noRun].
  final Uint32List runs;
  final Uint32List entries;

  int get targetCount => defaultWeights.length;

  factory ClusterMorphs.pack(MorphTargetData data) {
    final count = data.vertexCount, targets = data.targetCount;
    if (targets > maxTargets) {
      throw ArgumentError('at most $maxTargets morph targets, not $targets');
    }
    final positions = data.positionDeltas, normals = data.normalDeltas;
    double largest(Float32List? of, int target) {
      var most = 0.0;
      if (of == null) return most;
      final first = target * count * 3;
      for (var i = first; i < first + count * 3; i++) {
        most = math.max(most, of[i].abs());
      }
      return most;
    }

    final scales = Float32List(targets * 2);
    for (var t = 0; t < targets; t++) {
      scales
        ..[t * 2] = largest(positions, t) / _positionSteps
        ..[t * 2 + 1] = largest(normals, t) / _normalSteps;
    }
    int packed(Float32List? from, int at, double scale, int steps, int bits) {
      if (from == null || scale <= 0.0) return 0;
      var word = 0;
      for (var k = 0; k < 3; k++) {
        final step = (from[at + k] / scale).round().clamp(-steps, steps);
        word |= (step & ((1 << bits) - 1)) << (bits * k);
      }
      return word;
    }

    final runs = Uint32List(count);
    final entries = <int>[];
    for (var v = 0; v < count; v++) {
      final first = entries.length;
      for (var t = 0; t < targets; t++) {
        final at = (t * count + v) * 3;
        final position = packed(
          positions,
          at,
          scales[t * 2],
          _positionSteps,
          10,
        );
        final normal = packed(normals, at, scales[t * 2 + 1], _normalSteps, 8);
        if (position == 0 && normal == 0) continue;
        entries
          ..add(position)
          ..add(normal | t << 24);
      }
      if (entries.length == first) {
        runs[v] = noRun;
      } else {
        runs[v] = first ~/ entryWords;
        entries[entries.length - entryWords] |= 0x80000000;
      }
    }
    return ClusterMorphs(
      targetNames: data.targetNames,
      defaultWeights: data.defaultWeights,
      scales: scales,
      runs: runs,
      entries: Uint32List.fromList(entries),
    );
  }

  /// The morphs of another mesh, whose vertices move like those that [vertices]
  /// names here.
  ClusterMorphs gather(Int32List vertices) => withRuns(
    Uint32List.fromList([for (final vertex in vertices) runs[vertex]]),
  );

  ClusterMorphs withRuns(Uint32List runs) => ClusterMorphs(
    targetNames: targetNames,
    defaultWeights: defaultWeights,
    scales: scales,
    runs: runs,
    entries: entries,
  );

  /// These with only the entries that a run uses.
  ClusterMorphs compacted() {
    final moved = <int, int>{};
    final kept = <int>[];
    return ClusterMorphs(
      targetNames: targetNames,
      defaultWeights: defaultWeights,
      scales: scales,
      runs: Uint32List.fromList([
        for (final run in runs)
          run == noRun
              ? noRun
              : moved[run] ??= () {
                  final first = kept.length ~/ entryWords;
                  visitRun(entries, run, (_, position, normal) {
                    kept
                      ..add(position)
                      ..add(normal);
                  });
                  return first;
                }(),
      ]),
      entries: Uint32List.fromList(kept),
    );
  }

  /// The morph targets of a geometry with these vertices.
  MorphTargetData toTargets() {
    final count = runs.length;
    final positions = Float32List(targetCount * count * 3);
    final normals = Float32List(targetCount * count * 3);
    for (var v = 0; v < count; v++) {
      visitRun(entries, runs[v], (target, position, normal) {
        for (var k = 0; k < 3; k++) {
          final to = (target * count + v) * 3 + k;
          positions[to] = _step(position, k, 10) * scales[target * 2];
          normals[to] = _step(normal, k, 8) * scales[target * 2 + 1];
        }
      });
    }
    return MorphTargetData(
      vertexCount: count,
      targetCount: targetCount,
      positionDeltas: positions,
      normalDeltas: normals,
      targetNames: targetNames,
      defaultWeights: defaultWeights,
    );
  }

  /// Adds to [out], from [at] on, how far [weights] move a vertex with [run].
  void addOffset(
    Uint32List entries,
    int run,
    Float32List weights,
    Float64List out,
    int at,
  ) => visitRun(entries, run, (target, position, _) {
    if (target >= weights.length) return;
    final scale = weights[target] * scales[target * 2];
    for (var k = 0; k < 3; k++) {
      out[at + k] += _step(position, k, 10) * scale;
    }
  });

  /// The furthest that [weights] can move any vertex.
  double reachOf(Float32List weights) {
    var reach = 0.0;
    for (var t = 0; t < math.min(weights.length, targetCount); t++) {
      reach += weights[t].abs() * scales[t * 2];
    }
    return reach * _positionSteps * math.sqrt(3);
  }

  static void visitRun(
    Uint32List entries,
    int run,
    void Function(int target, int position, int normal) visit,
  ) {
    if (run == noRun) return;
    for (var at = run * entryWords; ; at += entryWords) {
      final position = entries[at], normal = entries[at + 1];
      visit(normal >> 24, position, normal);
      if (position >> 31 != 0) return;
    }
  }

  // Signed component [k] of [bits] bits.
  static int _step(int word, int k, int bits) {
    final value = (word >> (bits * k)) & ((1 << bits) - 1);
    return value >= 1 << (bits - 1) ? value - (1 << bits) : value;
  }

  /// What a file holds, for [ClusterMorphs.read].
  List<TypedData> toParts() {
    final names = utf8.encode(jsonEncode(targetNames));
    final padded = Uint8List((names.length + 3) & ~3)..setAll(0, names);
    return [
      Uint32List.fromList([
        targetCount,
        runs.length,
        entries.length,
        names.length,
      ]),
      padded,
      defaultWeights,
      scales,
      runs,
      entries,
    ];
  }

  /// Reads [toParts] with [words], which returns the next words of a file.
  factory ClusterMorphs.read(Uint32List Function(int count) words) {
    final header = words(4);
    final names = Uint8List.sublistView(words((header[3] + 3) ~/ 4));
    return ClusterMorphs(
      targetNames: [
        ...jsonDecode(utf8.decode(names.sublist(0, header[3]))) as List,
      ],
      defaultWeights: Float32List.sublistView(words(header[0])),
      scales: Float32List.sublistView(words(header[0] * 2)),
      runs: words(header[1]),
      entries: words(header[2]),
    );
  }
}
