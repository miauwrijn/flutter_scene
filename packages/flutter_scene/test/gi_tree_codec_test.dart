import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/scene.dart' show TracedMeshStore;
import 'package:scene3d/src/render/gi_bvh.dart';
import 'package:scene3d/src/render/gi_tree_codec.dart';

class _MemoryStore implements TracedMeshStore {
  final Map<String, Uint8List> entries = {};
  int hits = 0;

  @override
  Future<Uint8List?> read(String key) async {
    final found = entries[key];
    if (found != null) hits++;
    return found;
  }

  @override
  Future<void> write(String key, Uint8List bytes) async => entries[key] = bytes;
}

class _FailingStore implements TracedMeshStore {
  @override
  Future<Uint8List?> read(String key) => throw StateError('no disk');

  @override
  Future<void> write(String key, Uint8List bytes) => throw StateError('full');
}

GiBlasInput _mesh(int triangles, {int seed = 1}) {
  final random = math.Random(seed);
  final positions = Float32List(triangles * 9);
  for (var t = 0; t < triangles; t++) {
    final x = random.nextDouble() * 50, y = random.nextDouble() * 50;
    for (var v = 0; v < 3; v++) {
      positions
        ..[t * 9 + v * 3] = x + random.nextDouble()
        ..[t * 9 + v * 3 + 1] = y + random.nextDouble()
        ..[t * 9 + v * 3 + 2] = random.nextDouble();
    }
  }
  return GiBlasInput(positions: positions);
}

void _expectSame(GiBlas a, GiBlas b) {
  expect(a.nodes, b.nodes);
  expect(a.triangles, b.triangles);
  expect(a.corners, b.corners);
  expect(a.refitOrder, b.refitOrder);
  expect(a.levelStarts, b.levelStarts);
}

void main() {
  test('a kept tree builds the same bottom level', () async {
    final store = _MemoryStore();
    final mesh = _mesh(kGiStoredTriangles);
    final fresh = buildGiBlas(mesh);
    _expectSame(await buildStoredGiBlas((mesh, store)), fresh);
    expect(store.entries, hasLength(1));
    expect(store.hits, 0);
    _expectSame(await buildStoredGiBlas((mesh, store)), fresh);
    expect(store.hits, 1);
  });

  test('another mesh has another key', () {
    final mesh = _mesh(100);
    final moved = GiBlasInput(
      positions: Float32List.fromList(mesh.positions)..[4] += 0.01,
    );
    expect(giTreeKey(moved), isNot(giTreeKey(mesh)));
    expect(giTreeKey(_mesh(100)), giTreeKey(mesh));
  });

  test('a small mesh is not kept', () async {
    final store = _MemoryStore();
    await buildStoredGiBlas((_mesh(kGiStoredTriangles - 1), store));
    expect(store.entries, isEmpty);
  });

  test('a damaged entry is built again and replaced', () async {
    final store = _MemoryStore();
    final mesh = _mesh(kGiStoredTriangles);
    store.entries[giTreeKey(mesh)] = Uint8List(12);
    _expectSame(await buildStoredGiBlas((mesh, store)), buildGiBlas(mesh));
    expect(store.entries[giTreeKey(mesh)]!.length, greaterThan(12));
  });

  test('a store that fails is done without', () async {
    final mesh = _mesh(kGiStoredTriangles);
    _expectSame(
      await buildStoredGiBlas((mesh, _FailingStore())),
      buildGiBlas(mesh),
    );
  });
}
