import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/fmat/fmat.dart';
import 'package:scene3d/src/fmat/fmat_emitter.dart';

/// [page] and every page over it.
Set<VirtualTexturePage> _chain(
  VirtualTextureLayout layout,
  VirtualTexturePage page,
) => {
  for (
    VirtualTexturePage? at = page;
    at != null;
    at = at.level == layout.levelCount - 1 ? null : at.parent
  )
    at,
};

String _material({
  String include = 'virtual_texture.glsl',
  String extra = '',
}) =>
    '''
material {
  name: "Ground",
  shading_model: lit,
  $extra
  parameters: [
    { type: sampler2d, name: ground_pages },
    { type: vec4, name: ground_area },
  ],
}
fragment {
  #include <$include>
  void Surface(inout MaterialInputs material) {
    PrepareMaterial(material);
  }
}
''';

void main() {
  group('VirtualTextureLayout', () {
    test('halves the pages a side up to one over everything', () {
      final layout = VirtualTextureLayout(extent: 64, finestTexelSize: 0.125);
      expect(layout.levelCount, 3);
      expect([for (var i = 0; i < 3; i++) layout.pagesPerSide(i)], [4, 2, 1]);
      expect(layout.texelSize(0), 0.125);
      expect(layout.pageExtent(2), 64);
      expect(layout.paddedPageSize, 136);
    });

    test('refuses what it cannot address', () {
      expect(
        () => VirtualTextureLayout(extent: 1e6, finestTexelSize: 0.001),
        throwsArgumentError,
      );
      expect(
        () => VirtualTextureLayout(extent: 10, poolColumns: 257),
        throwsRangeError,
      );
      expect(() => VirtualTextureLayout(extent: 0), throwsArgumentError);
    });
  });

  group('VirtualTexturePagePool', () {
    VirtualTexturePagePool pool({int columns = 4, int rows = 2}) =>
        VirtualTexturePagePool(
          VirtualTextureLayout(
            extent: 64,
            finestTexelSize: 0.0625,
            poolColumns: columns,
            poolRows: rows,
          ),
        );

    test('bakes coarse pages first and stays within the budget', () {
      final p = pool();
      final wanted = _chain(p.layout, const VirtualTexturePage(0, 5, 2));
      expect(wanted, hasLength(4));
      final first = p.update(wanted, budget: 3);
      expect([for (final e in first.bakes) e.page.level], [3, 2, 1]);
      expect(p.isReady, isTrue);
      expect(p.pendingCount, 1);
      final second = p.update(wanted, budget: 3);
      expect(second.bakes.single.page, const VirtualTexturePage(0, 5, 2));
      expect(p.update(wanted, budget: 3).bakes, isEmpty);
      expect(p.update(wanted, budget: 3).mappingChanged, isFalse);
    });

    test('bakes the coarsest page even without a budget', () {
      final p = pool();
      p.update(_chain(p.layout, const VirtualTexturePage(0, 0, 0)), budget: 0);
      expect(p.isReady, isTrue);
      expect(p.residentCount, 1);
    });

    test('drops the least recently used and never one in use', () {
      final p = pool();
      final a = _chain(p.layout, const VirtualTexturePage(0, 0, 0));
      final b = _chain(p.layout, const VirtualTexturePage(0, 7, 7));
      p
        ..update(a, budget: 99)
        ..update(b, budget: 99);
      expect(p.residentCount, 7);
      final c = _chain(p.layout, const VirtualTexturePage(0, 0, 7));
      p.update(c, budget: 99);
      expect(p.residentCount, 8);
      expect(c.every(p.isResident), isTrue);
      final slots = {for (final e in p.entries) (e.column, e.row)};
      expect(slots, hasLength(8));

      final everything = {...a, ...b, ...c};
      p.update(everything, budget: 99);
      expect(p.pendingCount, everything.length - 8);
    });

    test('fades pages in from their parents, one level at a time', () {
      final p = pool();
      final wanted = _chain(p.layout, const VirtualTexturePage(0, 5, 2));
      // The coarsest page has nothing to fade from.
      p.update({const VirtualTexturePage(3, 0, 0)}, budget: 9, fadeStep: 0.1);
      expect(p.fadingCount, 0);

      Map<int, double> fades() => {
        for (final e in p.entries) e.page.level: e.fade,
      };
      final first = p.update(wanted, budget: 9, fadeStep: 0.1);
      // Two pages wait for the first, so it goes three times as fast.
      expect(first.faded.single.page.level, 2);
      expect(first.faded.single.fade, closeTo(0.3, 1e-9));
      expect(fades(), {3: 1, 2: closeTo(0.3, 1e-9), 1: 0, 0: 0});
      expect(p.fadingCount, 3);

      var before = fades();
      for (var i = 0; p.fadingCount > 0; i++) {
        expect(i, lessThan(30));
        final update = p.update(wanted, budget: 9, fadeStep: 0.1);
        expect(update.mappingChanged, isFalse);
        final now = fades();
        for (var level = 0; level < 3; level++) {
          expect(now[level]! - before[level]!, inInclusiveRange(0, 0.31));
          if (now[level]! > 0) expect(now[level + 1], 1);
        }
        before = now;
      }
      expect(before.values.toSet(), {1});
      expect(p.update(wanted, budget: 9, fadeStep: 0.1).faded, isEmpty);
    });

    test('a page that comes back under a finer one shows at once', () {
      final p = pool();
      const parent = VirtualTexturePage(1, 2, 1);
      final wanted = _chain(p.layout, const VirtualTexturePage(0, 5, 2));
      p
        ..update(wanted, budget: 99)
        ..invalidate((page) => page == parent)
        ..update({const VirtualTexturePage(3, 0, 0)}, budget: 99);
      expect(p.isResident(parent), isFalse);
      final update = p.update(wanted, budget: 99, fadeStep: 0.1);
      expect(update.bakes.single.page, parent);
      expect(update.mappingChanged, isTrue);
      expect(p.fadingCount, 0);
    });

    test('drops finer pages before the ones they fade in from', () {
      final p = pool();
      // The parents are asked for first here.
      final a = _chain(p.layout, const VirtualTexturePage(0, 0, 0));
      p
        ..update(a.toList().reversed.toSet(), budget: 99)
        ..update(a.toList().reversed.toSet(), budget: 99);
      // Five more for the four slots left.
      p.update({
        ..._chain(p.layout, const VirtualTexturePage(0, 7, 7)),
        const VirtualTexturePage(0, 6, 6),
        const VirtualTexturePage(0, 7, 6),
      }, budget: 99);
      expect(p.residentCount, 8);
      expect(p.isResident(const VirtualTexturePage(0, 0, 0)), isFalse);
      expect(p.isResident(const VirtualTexturePage(1, 0, 0)), isTrue);
    });

    test('bakes changed pages again in place', () {
      final p = pool();
      final wanted = _chain(p.layout, const VirtualTexturePage(0, 0, 0));
      p
        ..update(wanted, budget: 99)
        ..invalidate((page) => page.level < 2);
      final update = p.update(wanted, budget: 1);
      expect(update.bakes.single.page.level, 0);
      expect(update.mappingChanged, isFalse);
      expect(p.pendingCount, 1);
      // Changed and no longer wanted, so gone.
      p
        ..invalidate((page) => page.level == 0)
        ..update({const VirtualTexturePage(3, 0, 0)}, budget: 99);
      expect(p.isResident(const VirtualTexturePage(0, 0, 0)), isFalse);
      expect(p.isResident(const VirtualTexturePage(2, 0, 0)), isTrue);
    });
  });

  group('the feedback fragment', () {
    test('comes with including virtual_texture.glsl', () {
      final material = parseFmat(_material());
      expect(materialDepthSurfaceKinds(material), [
        DepthSurfaceKind.virtualTexture,
      ]);
      final glsl = emitFragmentGlsl(
        material,
        depthSurface: DepthSurfaceKind.virtualTexture,
      );
      expect(glsl, contains('#define FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK'));
      expect(glsl, contains('frag_color = virtual_texture_request;'));
      expect(
        emitFragmentGlsl(material),
        isNot(contains('FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK')),
      );
      expect(buildSidecar(material)['depth_surface'], {
        'virtual_texture': 'GroundVirtualTextureFeedback',
      });
    });

    test('is left out otherwise, and joins a cutout\'s depth passes', () {
      expect(
        materialDepthSurfaceKinds(parseFmat(_material(include: 'noise.glsl'))),
        isEmpty,
      );
      expect(
        materialDepthSurfaceKinds(
          parseFmat(_material(extra: 'alpha_hash: true,')),
        ),
        DepthSurfaceKind.values,
      );
    });
  });

  test('a plane carries world space onto the surface and back', () {
    final plane = VirtualTexturePlane.xz();
    final world = plane.unproject(3, 4, 5);
    expect(plane.project(world).storage, [3, 4, 5]);
    expect(plane.transform.transformed3(world).storage, [3, 4, 5]);
  });
}
