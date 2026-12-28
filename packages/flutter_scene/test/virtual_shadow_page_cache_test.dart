import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart'
    show
        Camera,
        OrthographicCamera,
        OrthographicProjection,
        OrthographicSize,
        PerspectiveCamera,
        ShadowCasterFaces,
        Size2D;
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_map.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_marks.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_groups.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_prediction.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

void main() {
  final down = Vector3(0.3, -1.0, 0.2);

  VirtualShadowClipmap clipmapAt(Vector3 eye) =>
      VirtualShadowClipmap(texelSize: 0.01, maxDistance: 100)..place(eye, down);

  int entryAt(
    VirtualShadowPageCache cache,
    List<double> table,
    VirtualShadowPage page,
  ) {
    const side = kVirtualShadowPagesPerSide;
    final width = side * cache.clipmap.levelCount;
    return table[(page.y % side) * width + page.level * side + page.x % side]
        .toInt();
  }

  test('a page matrix maps its corners to the clip square', () {
    final clipmap = clipmapAt(Vector3(5, 2, -3));
    clipmap.place(Vector3(20, 4, 9), down);
    const page = VirtualShadowPage(2, -3, 7);
    final size = clipmap.pageSize(2);
    final corner =
        clipmap.origin +
        clipmap.right * (page.x * size) +
        clipmap.up * (page.y * size);
    final low = clipmap.pageMatrix(page).transformed3(corner);
    expect(low.x, closeTo(-1, 1e-3));
    expect(low.y, closeTo(-1, 1e-3));
    final high = clipmap
        .pageMatrix(page)
        .transformed3(corner + (clipmap.right + clipmap.up) * size);
    expect(high.x, closeTo(1, 1e-3));
    expect(high.y, closeTo(1, 1e-3));
    // Farther along the light is deeper, in the same range for every level.
    final further = clipmap.pageMatrix(page).transformed3(corner + down);
    expect(further.z, greaterThan(low.z));
    expect(
      clipmap.pageMatrix(page.parent).transformed3(corner).z,
      closeTo(low.z, 1e-6),
    );
  });

  test('moving keeps the pages, turning the light lays them out again', () {
    final clipmap = clipmapAt(Vector3.zero());
    expect(clipmap.place(Vector3(10, 0, 4), down), isNull);
    final point = Vector3(12, 0, 5);
    VirtualShadowPage pageOf(Vector3 p) {
      final light = clipmap.worldToLight.transformed3(p);
      return clipmap.pageAt(4, light.x, light.y);
    }

    final before = pageOf(point);
    final moved = clipmap.place(Vector3(10, 0, 4), down + Vector3(0.01, 0, 0));
    expect(moved, isNotNull);
    final after = pageOf(point);
    expect((moved!(before).x - after.x).abs(), lessThanOrEqualTo(1));
    expect((moved(before).y - after.y).abs(), lessThanOrEqualTo(1));
  });

  test('a missing page reads the finest drawn page over it', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 256,
    );
    const page = VirtualShadowPage(0, 3, -5);
    cache.request(page);
    final first = cache.update(budget: 40, lifetime: 12);
    expect(first.first.page.level, cache.clipmap.levelCount - 1);
    var table = cache.takeTable()!;
    expect(cache.slots[page]!.isDrawn, isTrue);
    expect(entryAt(cache, table, page), 1 + cache.slots[page]!.index);

    // A neighbor nobody asked for falls back to their shared parent.
    const neighbor = VirtualShadowPage(0, 2, -5);
    expect(neighbor.parent, page.parent);
    expect(
      entryAt(cache, table, neighbor),
      1 +
          cache.slots[page.parent]!.index +
          VirtualShadowPageCache.entryLevelScale,
    );

    cache.update(budget: 40, lifetime: 12);
    expect(cache.takeTable(), isNull);
    // Past the window's edge the entries wrap, and none may be left behind.
    final far = cache.clipmap.pageSize(0) * kVirtualShadowPagesPerSide;
    cache.clipmap.place(cache.clipmap.right * far, down);
    cache.update(budget: 40, lifetime: 12);
    table = cache.takeTable()!;
    expect(cache.slots.containsKey(page), isFalse);
    const wrapped = VirtualShadowPage(0, 3 + kVirtualShadowPagesPerSide, -5);
    expect(cache.clipmap.contains(wrapped), isTrue);
    expect(
      entryAt(cache, table, wrapped),
      greaterThan(VirtualShadowPageCache.entryLevelScale),
    );
  });

  test('every table entry names the finest drawn page over it', () {
    final clipmap = clipmapAt(Vector3.zero());
    final cache = VirtualShadowPageCache(clipmap, capacity: 400);
    final random = math.Random(7);
    for (var frame = 0; frame < 6; frame++) {
      // Far enough for windows on both sides of zero.
      clipmap.place(
        Vector3(random.nextDouble() * 90 - 45, 0, random.nextDouble() * 90),
        down,
      );
      for (var i = 0; i < 40; i++) {
        final level = random.nextInt(clipmap.levelCount);
        final (x, y) = clipmap.windowOrigin(level);
        cache.request(
          VirtualShadowPage(
            level,
            x + random.nextInt(kVirtualShadowPagesPerSide),
            y + random.nextInt(kVirtualShadowPagesPerSide),
          ),
        );
      }
      cache.update(budget: 60, lifetime: 3);
      final table = cache.takeTable()!;
      for (var level = 0; level < clipmap.levelCount; level++) {
        final (firstX, firstY) = clipmap.windowOrigin(level);
        for (var i = 0; i < kVirtualShadowPagesPerSide; i++) {
          for (var j = 0; j < kVirtualShadowPagesPerSide; j++) {
            final page = VirtualShadowPage(level, firstX + i, firstY + j);
            var over = page;
            while (clipmap.contains(over) &&
                !(cache.slots[over]?.isDrawn ?? false)) {
              over = over.parent;
            }
            final slot = clipmap.contains(over) ? cache.slots[over] : null;
            final entry = slot == null
                ? 0
                : 1 +
                      slot.index +
                      over.level * VirtualShadowPageCache.entryLevelScale;
            if (entryAt(cache, table, page) != entry) {
              fail('$page reads ${entryAt(cache, table, page)}, not $entry');
            }
          }
        }
      }
    }
  });

  test('draws at most the budget, and never a page twice', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    cache.requestAround(1, 0, 0, cache.clipmap.pageSize(1) * 4);
    final seen = <VirtualShadowPage>{};
    for (var i = 0; i < 40; i++) {
      final drawn = cache.update(budget: 8, lifetime: 60);
      expect(drawn.length, lessThanOrEqualTo(8));
      for (final slot in drawn) {
        expect(seen.add(slot.page), isTrue);
      }
    }
    expect(seen.length, cache.slots.length);
    expect(cache.update(budget: 8, lifetime: 60), isEmpty);
  });

  test('draws only the pages under a changed caster again', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    cache.requestAround(0, 0, 0, cache.clipmap.pageSize(0) * 3);
    cache.update(budget: 512, lifetime: 60);
    cache.invalidate(
      Aabb3.centerAndHalfExtents(Vector3.zero(), Vector3.all(0.01)),
    );
    final again = cache.update(budget: 512, lifetime: 60);
    expect(again, isNotEmpty);
    expect(again.length, lessThan(cache.slots.length ~/ 2));
    for (final slot in again) {
      expect(slot.page.x, inInclusiveRange(-1, 0));
      expect(slot.page.y, inInclusiveRange(-1, 0));
    }
  });

  test('pages that only get more detail wait for the others', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    cache.requestAround(0, 0, 0, cache.clipmap.pageSize(0) * 3);
    cache.update(budget: 512, lifetime: 60);
    final all = cache.slots.length;
    cache.invalidate(null, isRefinement: true);
    final seen = <VirtualShadowPage>{};
    for (var i = 0; i < 3; i++) {
      final drawn = cache.update(budget: 512, lifetime: 60, refinements: 4);
      expect(drawn, hasLength(4));
      expect(drawn.every((slot) => seen.add(slot.page)), isTrue);
      expect(cache.hasCoarsePages, isTrue);
      expect(cache.slots.values.every((slot) => slot.isDrawn), isTrue);
    }
    // What changed goes first, and takes the refinement along.
    cache.invalidate(null);
    expect(cache.update(budget: 512, lifetime: 60, refinements: 4).length, all);
    expect(cache.hasCoarsePages, isFalse);
    expect(cache.update(budget: 512, lifetime: 60), isEmpty);
  });

  test('detail for still casters outlasts a moving one', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    const page = VirtualShadowPage(0, 0, 0);
    cache.request(page);
    cache.update(budget: 512, lifetime: 60);
    final slot = cache.slots[page]!..hasStatic = true;
    cache
      ..invalidate(null, isRefinement: true)
      ..invalidate(null, keepStatic: true);
    // The moving caster is drawn over the coarse still ones.
    expect(cache.update(budget: 512, lifetime: 60), contains(slot));
    expect(slot.hasStatic, isTrue);
    expect(cache.update(budget: 512, lifetime: 60), contains(slot));
    expect(slot.hasStatic, isFalse);
    expect(cache.update(budget: 512, lifetime: 60), isEmpty);
  });

  test('pages that keep changing leave room for new ones', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    cache.requestAround(0, 0, 0, cache.clipmap.pageSize(0) * 3);
    cache.update(budget: 512, lifetime: 60);
    const page = VirtualShadowPage(0, 20, 20);
    cache.request(page);
    for (var i = 0; i < 6; i++) {
      cache.invalidate(null);
      cache.update(budget: 4, lifetime: 60);
    }
    expect(cache.slots[page]?.isDrawn, isTrue);
  });

  test('pages that change every frame all get their turn', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    cache.requestAround(0, 0, 0, cache.clipmap.pageSize(0) * 3);
    cache.update(budget: 512, lifetime: 60);
    final pages = cache.slots.length;
    final turns = <VirtualShadowPage, int>{};
    for (var i = 0; i < 3 * (pages / 8).ceil(); i++) {
      cache.invalidate(null);
      for (final slot in cache.update(budget: 8, lifetime: 60)) {
        turns.update(slot.page, (n) => n + 1, ifAbsent: () => 1);
      }
    }
    expect(turns, hasLength(pages));
    expect(turns.values, everyElement(greaterThanOrEqualTo(2)));
  });

  test('a changed page that nothing wants is not read', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 512,
    );
    const page = VirtualShadowPage(0, 1, 1);
    cache.request(page);
    cache.update(budget: 512, lifetime: 1);
    expect(entryAt(cache, cache.takeTable()!, page) ~/ 65536, 0);
    // Unwanted pages are kept while they are good.
    for (var i = 0; i < 4; i++) {
      cache.update(budget: 512, lifetime: 1);
    }
    expect(cache.slots[page]!.isDrawn, isTrue);
    cache.invalidate(null);
    cache.update(budget: 512, lifetime: 1);
    expect(entryAt(cache, cache.takeTable()!, page) ~/ 65536, greaterThan(0));
    cache.request(page);
    cache.update(budget: 512, lifetime: 1);
    expect(entryAt(cache, cache.takeTable()!, page) ~/ 65536, 0);
  });

  test('a pool too small leaves out the finest levels', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 48,
    );
    cache.requestAround(0, 0, 0, cache.clipmap.pageSize(0) * 5);
    cache.update(budget: 512, lifetime: 60);
    expect(cache.finestLevel, greaterThan(0));
    expect(cache.slots.length, lessThanOrEqualTo(48));
    final indices = {for (final slot in cache.slots.values) slot.index};
    expect(indices.length, cache.slots.length);
    for (final page in cache.clipmap.fallbackPages) {
      expect(cache.slots[page]?.isDrawn, isTrue);
    }
  });

  group('a local map', () {
    final spot =
        makePerspectiveMatrix(1.2, 1, 0.1, 50) *
                makeViewMatrix(
                  Vector3(0, 5, 0),
                  Vector3.zero(),
                  Vector3(0, 0, 1),
                )
            as Matrix4;

    int localEntry(Float32List table, VirtualShadowPage page) {
      final (x, y) = VirtualShadowLocalMap.tableOffset(page.map, page.level);
      final (width, _) = VirtualShadowLocalMap.tableSize(page.map);
      return table[(y + page.y) * width + x + page.x].toInt();
    }

    test('splits the light\'s clip square into pages', () {
      final map = VirtualShadowLocalMap(1, spot);
      final point = Vector3(0.7, 0, -0.4);
      final whole = spot.perspectiveTransform(point.clone());
      for (var level = 0; level < kVirtualShadowLocalLevels; level++) {
        final side = VirtualShadowLocalMap.pagesPerSide(level);
        final page = VirtualShadowPage(
          level,
          ((whole.x * 0.5 + 0.5) * side).floor(),
          ((whole.y * 0.5 + 0.5) * side).floor(),
          map: 1,
        );
        expect(map.contains(page), isTrue);
        final inPage = map.pageMatrix(page).perspectiveTransform(point.clone());
        expect(inPage.x, inInclusiveRange(-1, 1));
        expect(inPage.y, inInclusiveRange(-1, 1));
        expect(inPage.z, closeTo(whole.z, 1e-4));
        final test = map.overlapTest(
          Aabb3.centerAndHalfExtents(point, Vector3.all(0.01)),
        );
        expect(test(page), isTrue);
        expect(test(VirtualShadowPage(0, 0, 0, map: 1)), isFalse);
      }
    });

    test('shares the pool and keeps a table of its own', () {
      final cache = VirtualShadowPageCache(
        clipmapAt(Vector3.zero()),
        capacity: 256,
      )..setLocalMap(VirtualShadowLocalMap(3, spot));
      cache.requestLocal(3, 0, 0.503, 0.503, 0.001);
      cache.update(budget: 256, lifetime: 12);
      final table = cache.takeLocalTables()[3]!;
      const page = VirtualShadowPage(0, 64, 64, map: 3);
      expect(localEntry(table, page), 1 + cache.slots[page]!.index);
      // Nobody asked for the corner, so it reads the page that covers it all.
      const last = VirtualShadowPage(
        kVirtualShadowLocalLevels - 1,
        0,
        0,
        map: 3,
      );
      expect(
        localEntry(table, const VirtualShadowPage(0, 0, 0, map: 3)),
        1 +
            cache.slots[last]!.index +
            last.level * VirtualShadowPageCache.entryLevelScale,
      );
      expect(cache.takeLocalTables(), isEmpty);
      final indices = {for (final slot in cache.slots.values) slot.index};
      expect(indices.length, cache.slots.length);

      // The same light again changes nothing, a moved one draws anew.
      cache.setLocalMap(VirtualShadowLocalMap(3, spot.clone()));
      expect(cache.update(budget: 256, lifetime: 12), isEmpty);
      cache.setLocalMap(
        VirtualShadowLocalMap(3, spot * Matrix4.translationValues(1, 0, 0)),
      );
      final drawn = cache.update(budget: 256, lifetime: 12);
      expect(drawn, isNotEmpty);
      expect(drawn.every((slot) => slot.page.map == 3), isTrue);

      cache.removeLocalMap(3);
      cache.update(budget: 256, lifetime: 12);
      expect(cache.slots.keys.any((page) => page.map == 3), isFalse);
    });

    test('a small map starts at a coarser level', () {
      const index = kVirtualShadowFirstSmallMap + 5;
      final cache = VirtualShadowPageCache(
        clipmapAt(Vector3.zero()),
        capacity: 256,
      )..setLocalMap(VirtualShadowLocalMap(index, spot));
      const coarsest = VirtualShadowPage(7, 0, 0, map: index);
      cache.update(budget: 256, lifetime: 1);
      expect(cache.slots.keys, contains(coarsest));
      const page = VirtualShadowPage(4, 5, 2, map: index);
      cache
        ..request(const VirtualShadowPage(3, 5, 2, map: index))
        ..request(page);
      cache.update(budget: 256, lifetime: 12);
      expect(cache.slots.keys.any((page) => page.level == 3), isFalse);
      final table = cache.takeLocalTables()[index]!;
      expect(table.length, 12 * 8);
      expect(
        localEntry(table, page),
        1 +
            cache.slots[page]!.index +
            4 * VirtualShadowPageCache.entryLevelScale,
      );
      expect(
        localEntry(table, const VirtualShadowPage(4, 0, 7, map: index)),
        1 +
            cache.slots[coarsest]!.index +
            7 * VirtualShadowPageCache.entryLevelScale,
      );
    });

    test('no two maps share a table entry', () {
      final taken = <(int, int)>{};
      const spots = kVirtualShadowMaxSpots - kVirtualShadowMaxDetailedSpots;
      const points = kVirtualShadowMaxPoints - kVirtualShadowMaxDetailedPoints;
      for (final map in [
        for (var i = 0; i < 30; i++) 1 + i,
        for (var i = 0; i < spots + points * 6; i++)
          kVirtualShadowFirstSmallMap + i,
      ]) {
        final (x, y) = VirtualShadowLocalMap.tableCorner(map, 32);
        final (width, height) = VirtualShadowLocalMap.tableSize(map);
        expect(x + width, lessThanOrEqualTo(4096));
        for (var dy = 0; dy < height; dy += 4) {
          for (var dx = 0; dx < width; dx += 4) {
            expect(taken.add((x + dx, y + dy)), isTrue);
          }
        }
        if (VirtualShadowLocalMap.isSmall(map)) {
          expect(x, greaterThanOrEqualTo(kVirtualShadowMaxLevels * 128));
          expect(y + height, lessThanOrEqualTo(kVirtualShadowPagesPerSide));
        }
      }
    });

    test('needs no directional light', () {
      final cache =
          VirtualShadowPageCache(
              VirtualShadowClipmap(texelSize: 0.01, maxDistance: 100),
              capacity: 256,
            )
            ..usesClipmap = false
            ..setLocalMap(VirtualShadowLocalMap(1, spot));
      cache.update(budget: 8, lifetime: 12);
      expect(cache.slots.keys.single.map, 1);
    });
  });

  test('each clipmap has pages and a table of its own', () {
    const index = kVirtualShadowFirstSunMap;
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 256,
    );
    final other = cache.sunMaps[index] = VirtualShadowClipmap(
      texelSize: 0.01,
      maxDistance: 100,
      index: index,
    )..place(Vector3.zero(), Vector3(1, -1, 0));
    const page = VirtualShadowPage(0, 3, -5, map: index);
    cache.request(page);
    cache.update(budget: 256, lifetime: 12);
    expect(cache.slots.keys, contains(page));
    expect(
      cache.slots.keys,
      isNot(contains(const VirtualShadowPage(0, 3, -5))),
    );
    final table = cache.takeTable(index)!;
    expect(
      table[(-5 % kVirtualShadowPagesPerSide) *
              kVirtualShadowPagesPerSide *
              other.levelCount +
          3],
      1.0 + cache.slots[page]!.index,
    );
    expect(cache.takeTable(index), isNull);
    expect(cache.takeTable(), isNotNull);

    // Only the light that turned loses its pages.
    cache.relocate(other.place(Vector3.zero(), Vector3(0, -1, 1))!, map: index);
    expect(cache.slots.keys.map((page) => page.map).toSet(), {0});
    cache.sunMaps.remove(index);
    cache.update(budget: 256, lifetime: 12);
    expect(cache.slots.keys.map((page) => page.map).toSet(), {0});
  });

  test('page marks lead back to their pages', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3(37, 0, -12)),
      capacity: 64,
    );
    const sun = kVirtualShadowFirstSunMap + 1;
    final clipmap = cache.sunMaps[sun] = VirtualShadowClipmap(
      texelSize: 0.01,
      maxDistance: 100,
      index: sun,
    )..place(Vector3(37, 0, -12), Vector3(1, -1, 0));
    const small = kVirtualShadowFirstSmallMap + 7;
    for (final map in [2, small]) {
      cache.setLocalMap(
        VirtualShadowLocalMap(
          map,
          makePerspectiveMatrix(1, 1, 0.1, 10) *
                  makeViewMatrix(
                    Vector3.zero(),
                    Vector3(0, 0, -1),
                    Vector3(0, 1, 0),
                  )
              as Matrix4,
        ),
      );
    }
    final levels = cache.clipmap.levelCount;
    final bytes = Uint8List(virtualShadowMarkWords(levels, 3, 9, 2) * 4);
    void mark(int bit) => bytes[bit ~/ 8] |= 1 << (bit % 8);
    const side = kVirtualShadowPagesPerSide;
    final (x0, y0) = cache.clipmap.windowOrigin(1);
    final wanted = {
      VirtualShadowPage(1, x0, y0 + 5),
      VirtualShadowPage(1, x0 + side - 1, y0 + side - 1),
      VirtualShadowPage(0, 127, 3, map: 2),
      VirtualShadowPage(1, 63, 63, map: 2),
      VirtualShadowPage(4, 7, 0, map: 2),
      VirtualShadowPage(7, 0, 0, map: 2),
      clipmap.pageAt(3, clipmap.eyeX, clipmap.eyeY),
      const VirtualShadowPage(4, 7, 6, map: small),
      const VirtualShadowPage(6, 1, 0, map: small),
    };
    for (final page in wanted) {
      if (page.map == sun) {
        final first = levels * side * side + 3 * 192 * side + 9 * 12 * 8;
        mark(
          first +
              (levels + page.level) * side * side +
              page.y % side * side +
              page.x % side,
        );
      } else if (page.map == 0) {
        mark(side * side + page.y % side * side + page.x % side);
      } else {
        final (x, y) = VirtualShadowLocalMap.tableOffset(page.map, page.level);
        final (width, _) = VirtualShadowLocalMap.tableSize(page.map);
        final first = page.map == small
            ? 3 * 192 * side + 7 * 12 * 8
            : (page.map - 1) * 192 * side;
        mark(levels * side * side + first + (y + page.y) * width + x + page.x);
      }
    }
    readVirtualShadowMarks(
      bytes,
      cache,
      (map, level) => cache.clipmapOf(map)?.windowOrigin(level),
      3,
      9,
    );
    for (var i = 0; i < 3; i++) {
      cache.update(budget: 64, lifetime: 10);
    }
    expect(cache.slots.keys, containsAll(wanted));
  });

  for (final camera in <Camera>[
    PerspectiveCamera(position: Vector3(3, 6, -9), target: Vector3(1, 0, 4)),
    OrthographicCamera(
      position: Vector3(3, 6, -9),
      target: Vector3(1, 0, 4),
      projection: OrthographicProjection(
        size: const OrthographicSize.height(12),
      ),
    ),
  ]) {
    test('a prediction covers what a ${camera.runtimeType} sees', () {
      const size = Size2D(1600, 900);
      final spot = VirtualShadowLocalMap(
        1,
        makePerspectiveMatrix(1.2, 1, 0.1, 60) *
            makeViewMatrix(
              Vector3(8, 9, 2),
              Vector3(0, 0, 4),
              Vector3(0, 1, 0),
            ),
      );
      final cache = VirtualShadowPageCache(
        clipmapAt(camera.position),
        capacity: 1024,
      )..setLocalMap(spot);
      final projection = ProjectionParams.of(camera.projection, size);
      List<VirtualShadowPage> predict(int limit) => predictVirtualShadowPages(
        cache: cache,
        camera: camera,
        projection: projection,
        pixelWidth: 2 * projection.scaleY / size.height,
        maxPages: limit,
      );
      final many = predict(600);
      expect(many.length, inInclusiveRange(20, 600));
      expect(many.toSet().length, many.length);
      expect(predict(40).length, lessThanOrEqualTo(40));
      final toClip = camera.getViewTransform(size);
      var seen = 0;
      for (var x = -20.0; x <= 20; x += 1.7) {
        for (var z = -20.0; z <= 60; z += 1.7) {
          final point = Vector3(x, 0, z);
          final clip = toClip.transform(Vector4(x, 0, z, 1));
          if (clip.w <= 0.2 ||
              clip.x.abs() > clip.w ||
              clip.y.abs() > clip.w ||
              clip.z > clip.w) {
            continue;
          }
          seen++;
          final light = cache.clipmap.worldToLight.transformed3(point);
          final spotClip = spot.worldToClip.transform(Vector4(x, 0, z, 1));
          for (final pages in [many, predict(40)]) {
            expect(
              pages.any(
                (page) =>
                    page.map == 0 &&
                    cache.clipmap.pageAt(page.level, light.x, light.y) == page,
              ),
              isTrue,
              reason: 'the sun at $point',
            );
            if (spotClip.w > 0.2 &&
                spotClip.x.abs() < spotClip.w &&
                spotClip.y.abs() < spotClip.w) {
              expect(
                pages.any((page) {
                  if (page.map != 1) return false;
                  final side = VirtualShadowLocalMap.pagesPerSide(page.level);
                  int at(double v) =>
                      ((v / spotClip.w * 0.5 + 0.5) * side).floor();
                  return at(spotClip.x) == page.x && at(spotClip.y) == page.y;
                }),
                isTrue,
                reason: 'the spot at $point',
              );
            }
          }
        }
      }
      expect(seen, greaterThan(20));
    });
  }

  test('neighboring pages share a square', () {
    final clipmap = clipmapAt(Vector3.zero());
    VirtualShadowPageDraw drawOf(
      int x,
      int y, [
      VirtualShadowCasterSet casters = VirtualShadowCasterSet.all,
    ]) {
      final page = VirtualShadowPage(1, x, y);
      return VirtualShadowPageDraw(
        page: page,
        matrix: clipmap.pageMatrix(page),
        viewport: gpu.Viewport(width: 128, height: 128),
        casterFaces: ShadowCasterFaces.front,
        casterChannelMask: 0xFF,
        casters: casters,
      );
    }

    expect(VirtualShadowPageGroup.of([drawOf(0, 0), drawOf(1, 0)]), isEmpty);
    final draws = [
      for (var y = -4; y < -1; y++)
        for (var x = 4; x < 7; x++) drawOf(x, y),
      drawOf(20, 20),
      drawOf(5, -1, VirtualShadowCasterSet.moving),
    ];
    final group = VirtualShadowPageGroup.of(draws).single;
    expect(group.pages, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    // A point lands on the same texel both ways.
    final point =
        clipmap.origin +
        clipmap.right * (5.3 * clipmap.pageSize(1)) +
        clipmap.up * (-2.4 * clipmap.pageSize(1));
    (double, double) texelOf(Matrix4 matrix, int size) {
      final clip = matrix.transformed3(point);
      return ((clip.x + 1) / 2 * size, (1 - clip.y) / 2 * size);
    }

    final index = draws.indexWhere(
      (draw) => draw.page == const VirtualShadowPage(1, 5, -3),
    );
    final (alone, aloneDown) = texelOf(draws[index].matrix, 128);
    final (shared, sharedDown) = texelOf(group.draw.matrix, 512);
    final (cornerX, cornerY) = group.sources[group.pages.indexOf(index)];
    expect(shared, closeTo(cornerX + alone, 1e-2));
    expect(sharedDown, closeTo(cornerY + aloneDown, 1e-2));
  });

  test('a frozen map keeps its pages when casters change', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 64,
    );
    cache.update(budget: 64, lifetime: 4);
    cache.frozenMaps.add(kVirtualShadowClipmapIndex);
    cache.invalidate(null);
    expect(cache.slots.values.any((slot) => slot.isStale), isFalse);
    cache.invalidate(null, map: kVirtualShadowClipmapIndex);
    expect(cache.slots.values.every((slot) => slot.isStale), isTrue);
  });

  test('settings out of range are refused', () {
    expect(() => VirtualShadowMap(texelSize: 0), throwsArgumentError);
    expect(() => VirtualShadowMap(maxPages: 8), throwsArgumentError);
    expect(() => VirtualShadowMap(pageBudget: 0), throwsArgumentError);
    expect(() => VirtualShadowMap(pixelSpacing: 0), throwsArgumentError);
    expect(() => VirtualShadowMap(requestLifetime: 0), throwsArgumentError);
    expect(() => VirtualShadowMap(rayCount: 33), throwsArgumentError);
    expect(() => VirtualShadowMap(samplesPerRay: 0), throwsArgumentError);
  });

  test('a moving caster leaves the static pages alone', () {
    final cache = VirtualShadowPageCache(
      clipmapAt(Vector3.zero()),
      capacity: 256,
    )..request(const VirtualShadowPage(0, 0, 0));
    cache.update(budget: 256, lifetime: 12);
    final slots = cache.slots.values.toList();
    for (final slot in slots) {
      slot.hasStatic = true;
    }
    final bounds = Aabb3.minMax(Vector3.all(-0.1), Vector3.all(0.1));
    cache.invalidate(bounds, keepStatic: true);
    final stale = slots.where((slot) => slot.isStale).toList();
    expect(stale, isNotEmpty);
    expect(stale.every((slot) => slot.hasStatic), isTrue);
    // A still one changing drops them too, stale already or not.
    cache.invalidate(bounds);
    expect(stale.any((slot) => slot.hasStatic), isFalse);
    expect(cache.invalidatedCount, stale.length);
  });
}
