import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_caster.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// Neighboring pages of one level, drawn together into a square of their own
/// and copied to their slots from there. A caster across several of them is
/// drawn once then, instead of once for each.
class VirtualShadowPageGroup {
  VirtualShadowPageGroup._(this.pages, this.draw, this.sources);

  /// The pages' places in the list they came from.
  final List<int> pages;

  /// The whole square.
  final VirtualShadowPageDraw draw;

  /// The corner of each page in the group's target, in texels.
  final List<(int, int)> sources;

  /// The pages along the square's side.
  static const int side = 4;

  /// The squares along the side of the target they share.
  static const int groupsPerSide = 4;

  /// The side of the target, in texels.
  static const int targetSize = groupsPerSide * side * kVirtualShadowPageTexels;

  /// The draws a frame has to save for the extra pass to be worth it.
  static const int leastSaved = 4;

  /// Groups the pages of [draws], those that save the most draws first.
  ///
  /// Leaves out pages without a neighbor and any the target has no room for,
  /// which are then drawn on their own.
  static List<VirtualShadowPageGroup> of(List<VirtualShadowPageDraw> draws) {
    final blocks = <(int, int, int, int, VirtualShadowCasterSet), List<int>>{};
    for (var i = 0; i < draws.length; i++) {
      final page = draws[i].page;
      (blocks[(
                page.map,
                page.level,
                (page.x / side).floor(),
                (page.y / side).floor(),
                draws[i].casters,
              )] ??=
              [])
          .add(i);
    }
    final shared = blocks.values.where((pages) => pages.length > 1).toList()
      ..sort((a, b) => b.length.compareTo(a.length));
    final taken = shared.take(groupsPerSide * groupsPerSide).toList();
    final saved = taken.fold(0, (sum, pages) => sum + pages.length - 1);
    if (saved < leastSaved) return const [];
    return [for (var i = 0; i < taken.length; i++) _group(draws, taken[i], i)];
  }

  static VirtualShadowPageGroup _group(
    List<VirtualShadowPageDraw> draws,
    List<int> pages,
    int place,
  ) {
    const page = kVirtualShadowPageTexels;
    final first = draws[pages.first];
    final cornerX = (first.page.x / side).floor() * side;
    final cornerY = (first.page.y / side).floor() * side;
    final viewport = gpu.Viewport(
      x: place % groupsPerSide * side * page,
      y: place ~/ groupsPerSide * side * page,
      width: side * page,
      height: side * page,
    );
    double shift(int pageAt, int corner) =>
        (1.0 + 2.0 * (pageAt - corner)) / side - 1.0;
    return VirtualShadowPageGroup._(
      pages,
      VirtualShadowPageDraw(
        page: first.page,
        matrix:
            Matrix4(
              1.0 / side,
              0.0,
              0.0,
              0.0, //
              0.0,
              1.0 / side,
              0.0,
              0.0, //
              0.0,
              0.0,
              1.0,
              0.0, //
              shift(first.page.x, cornerX),
              shift(first.page.y, cornerY),
              0.0,
              1.0,
            ) *
            first.matrix,
        viewport: viewport,
        casterFaces: first.casterFaces,
        casterChannelMask: first.casterChannelMask,
        casters: first.casters,
      ),
      [
        for (final i in pages)
          (
            viewport.x + (draws[i].page.x - cornerX) * page,
            // Pages count upward, and texels down.
            viewport.y + (side - 1 - (draws[i].page.y - cornerY)) * page,
          ),
      ],
    );
  }
}
