import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

Map<String, Uint8List> _bake(int side) {
  final positions = Float32List((side + 1) * (side + 1) * 3);
  final indices = <int>[];
  var o = 0;
  for (var y = 0; y <= side; y++) {
    for (var x = 0; x <= side; x++) {
      positions[o++] = x.toDouble();
      positions[o++] = y.toDouble();
      positions[o++] = math.sin(x * 0.7) * math.cos(y * 0.5);
    }
  }
  for (var y = 0; y < side; y++) {
    for (var x = 0; x < side; x++) {
      final i = y * (side + 1) + x;
      indices.addAll([i, i + 1, i + side + 1]);
      indices.addAll([i + 1, i + side + 2, i + side + 1]);
    }
  }
  final mesh = bakeClusterMesh(positions, Uint32List.fromList(indices)).mesh;
  return encodeClusterPagesJob(
    ClusterPagesRequest(mesh, pageBytes: 32 << 10, fallbackError: 0.5),
  );
}

void main() {
  final files = _bake(256);
  final errors = <Object>[];
  late VirtualGeometryTables tables;
  late VirtualGeometryStreaming streaming;
  late List<String> loaded;
  Object? failure;
  var news = 0;

  VirtualGeometryStream open([Map<String, Uint8List>? from]) {
    final source = from ?? files;
    return VirtualGeometryStream(
      VirtualGeometryIndex.decode(source['index']!),
      (name) async {
        loaded.add(name);
        if (failure case final error?) throw error;
        return source[name]!;
      },
    );
  }

  setUp(() {
    errors.clear();
    loaded = [];
    failure = null;
    news = 0;
    tables = VirtualGeometryTables();
    streaming = VirtualGeometryStreaming(
      tables,
      onLoadError: (error, _) => errors.add(error),
      onNews: () => news++,
    )..retryDelay = Duration.zero;
  });

  // Frames in which the GPU misses [pages], and draws those in memory.
  Future<void> run(
    int frames,
    Iterable<int> pages, {
    bool isForShadows = false,
  }) async {
    for (var i = 0; i < frames; i++) {
      final requests = Uint32List(streaming.pageLimit);
      for (final page in pages) {
        requests[page] = 100;
      }
      streaming
        ..takeRequests(requests, isForShadows: isForShadows)
        ..update();
      await Future<void>.delayed(Duration.zero);
    }
  }

  test('files read back as what was written', () {
    final index = VirtualGeometryIndex.decode(files['index']!);
    expect(index.encode(), files['index']);
    expect(files, hasLength(index.mesh.pages.length));
    for (var p = 1; p < index.mesh.pages.length; p++) {
      final page = VirtualGeometryIndex.decodePage(index.mesh, p, files['$p']!);
      expect(VirtualGeometryIndex.encodePage(page), files['$p']);
    }
    expect(index.fallback.indices, isNotEmpty);
    expect(index.fallbackError, 0.5);
  });

  test('a wrong file says what is wrong with it', () {
    final index = files['index']!;
    Matcher says(String words) => throwsA(
      isA<VirtualGeometryFormatException>().having(
        (e) => e.message,
        'message',
        contains(words),
      ),
    );
    expect(() => VirtualGeometryIndex.decode(files['1']!), says('is not a'));
    expect(
      () => VirtualGeometryIndex.decode(index.sublist(0, index.length ~/ 2)),
      says('cut short'),
    );
    expect(
      () => VirtualGeometryIndex.decode(Uint8List.fromList(index)..[4] = 9),
      says('format 9'),
    );
    final mesh = VirtualGeometryIndex.decode(index).mesh;
    expect(
      () => VirtualGeometryIndex.decodePage(
        mesh,
        1,
        Uint8List.fromList([...files['1']!, 0, 0, 0, 0]),
      ),
      says('does not hold'),
    );
  });

  test(
    'pages load with those they refine first, until all are there',
    () async {
      final stream = open();
      final count = stream.mesh.pages.length;
      expect(count, greaterThan(20));
      final first = streaming.add(stream);
      tables.addStreamedMesh(stream.mesh, firstPage: first);
      final last = first + count - 1;
      await run(1, const []);
      expect(streaming.residentPages, 1);
      expect(loaded, isEmpty);
      await run(12, [last]);
      // Only the page and the ones it needs.
      final needed = <int>{};
      void need(int page) {
        if (page == 0 || !needed.add(page)) return;
        stream.mesh.pages[page].parents.forEach(need);
      }

      need(count - 1);
      expect(loaded.map(int.parse).toSet(), needed);
      expect(streaming.residentPages, needed.length + 1);
      await run(30, [for (var p = 1; p < count; p++) first + p]);
      expect(streaming.residentPages, count);
      expect(streaming.pendingPages, 0);
      expect(news, greaterThan(count - 1));
      news = 0;
      await run(3, [last]);
      expect(news, 0);
      expect(loaded.toSet(), hasLength(count - 1));
      expect(loaded, hasLength(count - 1));
    },
  );

  test('a finished load makes room for the next within a frame', () async {
    final stream = open();
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    streaming.maxConcurrentLoads = 2;
    streaming
      ..takeRequests(
        Uint32List(streaming.pageLimit)
          ..fillRange(first + 1, first + stream.mesh.pages.length, 100),
      )
      ..update();
    expect(loaded, hasLength(2));
    for (var i = 0; i < 20; i++) {
      await Future<void>.delayed(Duration.zero);
    }
    expect(loaded.length, greaterThan(8));
  });

  test('memory stays within the budget, and pages in use stay', () async {
    streaming.memoryBytes = 2 << 20;
    final stream = open();
    final count = stream.mesh.pages.length;
    final total = files.values.fold(0, (sum, file) => sum + file.length);
    expect(total, greaterThan(4 << 20));
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    await run(40, [for (var p = 1; p < count; p++) first + p]);
    expect(streaming.residentPages, greaterThan(10));
    expect(streaming.residentBytes, lessThanOrEqualTo(2 << 20));
    // A view of another part gets its pages once the others are unused.
    await run(40, const []);
    await run(20, [first + count - 1]);
    loaded.clear();
    await run(5, [first + count - 1]);
    expect(loaded, isEmpty);
    expect(streaming.residentBytes, lessThanOrEqualTo(2 << 20));
  });

  test('pages in memory never overlap', () async {
    streaming.memoryBytes = 2 << 20;
    final stream = open();
    final count = stream.mesh.pages.length;
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    final random = math.Random(4);
    for (var round = 0; round < 30; round++) {
      await run(8, [
        for (var i = 0; i < 6; i++) first + 1 + random.nextInt(count - 1),
      ]);
      await run(35, const []);
      // Every triangle of a cluster drawn names vertices of its own page.
      final rows = tables.clusters;
      final runs = <(int, int)>[];
      for (var c = 0; c < stream.mesh.packed.clusterCount; c++) {
        const stride = VirtualGeometryTables.clusterTexels * 4;
        if (rows[c * stride + 13] == 0) continue;
        final from = VirtualGeometryTables.unpackIndex(rows[c * stride + 14]);
        runs.add((from, from + rows[c * stride + 15].round()));
      }
      runs.sort((a, b) => a.$1.compareTo(b.$1));
      for (var i = 1; i < runs.length; i++) {
        expect(runs[i].$1, greaterThanOrEqualTo(runs[i - 1].$2));
      }
      expect(runs.last.$2, lessThanOrEqualTo(tables.reservedTriangles));
    }
  });

  test('a page that fails is reported and loaded again', () async {
    final stream = open();
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    failure = StateError('offline');
    await run(4, [first + 1]);
    expect(errors, isNotEmpty);
    expect(streaming.residentPages, 1);
    failure = null;
    await run(4, [first + 1]);
    expect(streaming.residentPages, 2);
  });

  test('what shadows ask for once is kept until it is there', () async {
    final stream = open();
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    streaming.maxConcurrentLoads = 1;
    await run(1, [for (var p = 1; p < 9; p++) first + p], isForShadows: true);
    await run(120, const []);
    expect(streaming.residentPages, greaterThanOrEqualTo(9));
    expect(streaming.takeRefined(), {stream});
    expect(streaming.takeRefined(), isEmpty);
  });

  test('a shadow drawn before a view loaded the detail gets it', () async {
    final stream = open();
    final first = streaming.add(stream);
    tables.addStreamedMesh(stream.mesh, firstPage: first);
    final pages = [for (var p = 1; p < 9; p++) first + p];
    await run(20, pages);
    expect(streaming.residentPages, greaterThanOrEqualTo(9));
    expect(streaming.takeRefined(), isEmpty);
    // Read back late: by now all of them are there.
    await run(1, pages, isForShadows: true);
    expect(streaming.takeRefined(), {stream});
    await run(5, const []);
    expect(streaming.takeRefined(), isEmpty);
  });

  test('clusters keep their pages whatever was uploaded before them', () {
    final streams = [for (var i = 0; i < 4; i++) open(_bake(40 + i * 17))];
    var odd = 0;
    final meshes = <(VirtualGeometryStream, int, int)>[];
    for (final stream in streams) {
      if (stream.mesh.packed.clusterCount.isOdd) odd++;
      final first = streaming.add(stream);
      meshes.add((
        stream,
        first,
        tables.addStreamedMesh(stream.mesh, firstPage: first),
      ));
      // As an upload reads it, in whole texels.
      expect(tables.clusterPages.length % 4, 0);
    }
    expect(odd, greaterThan(0));
    for (final (stream, first, id) in meshes) {
      final at = tables.meshes[id * VirtualGeometryTables.meshTexels * 4]
          .round();
      final mesh = stream.mesh;
      for (var c = 0; c < mesh.packed.clusterCount; c++) {
        final own = mesh.pageOf[c], finer = mesh.finerPageOf[c];
        expect(tables.clusterPages.sublist((at + c) * 2, (at + c) * 2 + 2), [
          own == 0 ? 0 : first + own,
          finer == 0 ? 0 : first + finer,
        ]);
      }
    }
  });

  test('a removed mesh gives its memory and its numbers back', () async {
    final one = open(), two = open();
    final first = streaming.add(one);
    final id = tables.addStreamedMesh(one.mesh, firstPage: first);
    expect(streaming.add(one), first);
    await run(10, [first + 1, first + 2]);
    streaming.remove(one);
    expect(streaming.residentPages, greaterThan(1));
    tables.removeMesh(id);
    streaming.remove(one);
    expect(streaming.residentPages, 0);
    expect(streaming.residentBytes, 0);
    expect(streaming.isEmpty, isTrue);
    final limit = streaming.pageLimit;
    expect(streaming.add(two), first);
    expect(streaming.pageLimit, limit);
  });
}
