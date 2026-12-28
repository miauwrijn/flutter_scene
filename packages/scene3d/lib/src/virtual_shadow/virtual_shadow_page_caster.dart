import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/light.dart' show ShadowCasterFaces;
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_page_cache.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';

/// Which of its casters a page takes in one pass.
enum VirtualShadowCasterSet {
  /// All of them.
  all,

  /// Those that keep still, for the static pool.
  still,

  /// Those that moved lately, over a copy of the still ones.
  moving,
}

/// A page to draw, for a [VirtualShadowPageCaster].
class VirtualShadowPageDraw {
  const VirtualShadowPageDraw({
    required this.page,
    required this.matrix,
    required this.viewport,
    required this.casterFaces,
    required this.casterChannelMask,
    required this.casters,
  });

  final VirtualShadowPage page;

  /// World space to the page's clip space.
  final Matrix4 matrix;

  /// Where the page lies in the pass's target. Draws have to be clipped to it.
  final gpu.Viewport viewport;

  final ShadowCasterFaces casterFaces;

  /// The light channels whose casters the light takes.
  final int casterChannelMask;

  final VirtualShadowCasterSet casters;
}

/// Draws casters into virtual shadow pages in a way of its own, such as geometry
/// a compute pass culls and draws.
///
/// It gets every page of a pass at once, so one dispatch can cull for all of
/// them. Add one to `RenderScene.virtualShadowPageCasters`.
abstract class VirtualShadowPageCaster {
  /// Whether this draws [item], which the pages then leave to it. Its changes
  /// are still tracked with those of the other items.
  bool draws(RenderItem item) => false;

  /// The most pages to draw in a frame, where more would not fit.
  int get maxPages => 1 << 12;

  /// Marks the pages under casters that changed since the last frame in
  /// [cache], with its `invalidate`.
  void invalidate(VirtualShadowPageCache cache);

  /// Whether a caster that moved lately may reach into [page] of [space].
  bool hasMovingIn(VirtualShadowPage page, VirtualShadowSpace space);

  /// Prepares to draw [pages], before their render pass begins. Compute passes
  /// go here. [isMoving] tells the items that moved lately.
  void prepare(
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
    bool Function(RenderItem) isMoving,
  );

  /// Draws into [pages] in [pass]. The depth is what fragments write in red.
  void draw(
    gpu.RenderPass pass,
    RenderGraphContext context,
    List<VirtualShadowPageDraw> pages,
  );
}
