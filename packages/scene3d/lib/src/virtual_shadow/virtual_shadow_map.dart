import 'package:scene3d/src/components/component.dart';
import 'package:scene3d/src/shader_variants/scene_entry_points.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_space.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';

/// What [VirtualShadowMap.debugView] shows in place of the picture.
/// {@category Lighting and environment}
enum VirtualShadowDebugView {
  /// The picture itself.
  none,

  /// The light's visibility, white where lit.
  shadowMask,

  /// The level of detail each pixel reads, a color per level. Striped where a
  /// coarser page stands in for one that is not drawn yet.
  level,

  /// The page each pixel reads, a color per page.
  virtualPage,

  /// What became of each page this frame. Green pages were kept, blue ones
  /// were drawn again over the still casters kept in the static pool, and red
  /// ones were drawn whole.
  cachedPage,

  /// The rays each pixel traced toward the light, from blue for few to red for
  /// all of [VirtualShadowMap.rayCount].
  rayCount,

  /// The page pool, each page with its casters and framed in its color of
  /// [cachedPage]. Unused slots are gray.
  pagePool,
}

/// What a virtual shadow map did in the last frame.
/// {@category Lighting and environment}
class VirtualShadowStatistics {
  /// The pages the pool holds at most.
  int poolPages = 0;

  /// The pages the view wants.
  int requestedPages = 0;

  /// The pages in the pool.
  int allocatedPages = 0;

  /// The pages kept as they were.
  int cachedPages = 0;

  /// The pages drawn whole.
  int drawnPages = 0;

  /// The pages drawn again over the still casters of the static pool.
  int staticCachedPages = 0;

  /// The pages drawn together with their neighbors, so that a caster across
  /// several was drawn once.
  int groupedPages = 0;

  /// The pages a changed caster made stale.
  int invalidatedPages = 0;

  /// The casters that moved or changed lately, whose shadows are kept out of
  /// the static pool.
  int dynamicCasters = 0;

  /// The finest level in use. Above 0 when the pool is too small for the view.
  int finestLevel = 0;

  /// What was added to [VirtualShadowMap.lodBias] for the pool to do.
  double poolLodBias = 0.0;

  @override
  String toString() =>
      'pool $poolPages, requested $requestedPages, allocated $allocatedPages, '
      'cached $cachedPages, drawn $drawnPages, static cached '
      '$staticCachedPages, grouped $groupedPages, invalidated $invalidatedPages, dynamic casters '
      '$dynamicCasters, finest level $finestLevel, pool bias '
      '${poolLodBias.toStringAsFixed(2)}';
}

/// How a scene draws its shadows into a virtual shadow map.
///
/// Instead of a few cascades for the directional light and a tile for each spot
/// and point light, the shadow of every directional, spot, point, and rect area
/// light is split into small pages at many levels of detail, each level half as
/// fine as the one before. Only the pages the view's pixels fall on are drawn, at
/// the level whose texels are about the size of a pixel, and a page is kept until
/// something in it moves. That gives sharp shadows close by and far away for the
/// memory of one large shadow map. A GPU whose textures stop below 4096 texels a
/// side draws regular shadow maps instead.
///
/// Set one on `Scene.virtualShadowMap`. The GPU reports the pages a view needs
/// a few frames late. Until then the view reads coarser ones, which
/// [predictsPages] draws in the frame that first needs them.
/// {@category Lighting and environment}
class VirtualShadowMap {
  /// Creates the settings. Throws an [ArgumentError] for a value out of range.
  VirtualShadowMap({
    double texelSize = 0.004,
    int maxPages = 1024,
    int pageBudget = 128,
    int requestLifetime = 12,
    int pixelSpacing = 8,
    int rayCount = 8,
    int samplesPerRay = 8,
    int maxDirectionalShadows = 2,
    int maxSpotShadows = 16,
    int maxPointShadows = 8,
    int detailedSpotShadows = 16,
    int detailedPointShadows = 8,
    this.lodBias = 0.0,
    this.movingLodBias = 2.0,
    this.maxPoolLodBias = 2.0,
    this.predictsPages = true,
    this.predictionLodBias = 2.0,
    int maxCapturePages = 512,
    this.depthOfFieldBias = 1.0,
    this.vertexAnimationDistance = double.infinity,
    this.vertexAnimationFalloff = 20.0,
    this.casterLodBias = 0.0,
    this.separatesStaticCasters = true,
    this.sunPerPixel = true,
    double faintestLight = 0.0,
    this.debugView = VirtualShadowDebugView.none,
    this.debugLight,
    this.debugSplit,
  }) {
    this.texelSize = texelSize;
    this.maxPages = maxPages;
    this.pageBudget = pageBudget;
    this.maxCapturePages = maxCapturePages;
    this.requestLifetime = requestLifetime;
    this.pixelSpacing = pixelSpacing;
    this.rayCount = rayCount;
    this.samplesPerRay = samplesPerRay;
    this.maxDirectionalShadows = maxDirectionalShadows;
    this.maxSpotShadows = maxSpotShadows;
    this.maxPointShadows = maxPointShadows;
    this.detailedSpotShadows = detailedSpotShadows;
    this.detailedPointShadows = detailedPointShadows;
    this.faintestLight = faintestLight;
    markSceneEntryPoint(SceneEntryPoint.virtualShadowMap);
  }

  /// The side of the directional light's finest texels, in world units. Its
  /// shadow never gets sharper than this.
  double get texelSize => _texelSize;
  double _texelSize = 0.004;
  set texelSize(double value) {
    if (!(value > 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'texelSize', 'Must be positive');
    }
    _texelSize = value;
  }

  /// The pages kept at once, 64 KiB each. When a view needs more, its shadows
  /// get coarser until they fit (see [maxPoolLodBias]).
  int get maxPages => _maxPages;
  int _maxPages = 1024;
  set maxPages(int value) {
    if (value < 32 || value > 3776) {
      throw ArgumentError.value(value, 'maxPages', 'Must be 32 to 3776');
    }
    _maxPages = value;
  }

  /// The most pages drawn in one frame. A higher budget catches up sooner and
  /// makes the frames that catch up slower. With more pages under moving
  /// casters than this, their shadows trail a frame or more behind.
  int get pageBudget => _pageBudget;
  int _pageBudget = 128;
  set pageBudget(int value) {
    if (value < 1) {
      throw ArgumentError.value(value, 'pageBudget', 'Must be at least 1');
    }
    _pageBudget = value;
  }

  /// The frames a page stays wanted after a pixel last asked for it.
  int get requestLifetime => _requestLifetime;
  int _requestLifetime = 12;
  set requestLifetime(int value) {
    if (value < 1) {
      throw ArgumentError.value(value, 'requestLifetime', 'Must be at least 1');
    }
    _requestLifetime = value;
  }

  /// The side, in pixels, of the screen blocks that each look up their pages.
  /// A block samples a different pixel every frame.
  int get pixelSpacing => _pixelSpacing;
  int _pixelSpacing = 8;
  set pixelSpacing(int value) {
    if (value < 1) {
      throw ArgumentError.value(value, 'pixelSpacing', 'Must be at least 1');
    }
    _pixelSpacing = value;
  }

  /// The most directional lights that cast a shadow at once, 1 to 4. The primary
  /// one comes first and then the strongest others, by
  /// [DirectionalLight.priority] and brightness. Those others always have edges
  /// that harden where casters touch the surface, whatever their
  /// [DirectionalLight.shadowFilter], and leave god rays alone.
  int get maxDirectionalShadows => _maxDirectionalShadows;
  int _maxDirectionalShadows = 2;
  set maxDirectionalShadows(int value) {
    if (value < 1 || value > kVirtualShadowMaxSuns) {
      throw ArgumentError.value(
        value,
        'maxDirectionalShadows',
        'Must be 1 to $kVirtualShadowMaxSuns',
      );
    }
    _maxDirectionalShadows = value;
  }

  /// The most spot lights that cast a shadow at once, 0 to 256. Those largest
  /// on screen win, and the rest shade unshadowed.
  int get maxSpotShadows => _maxSpotShadows;
  int _maxSpotShadows = 16;
  set maxSpotShadows(int value) {
    if (value < 0 || value > kVirtualShadowMaxSpots) {
      throw ArgumentError.value(
        value,
        'maxSpotShadows',
        'Must be 0 to $kVirtualShadowMaxSpots',
      );
    }
    _maxSpotShadows = value;
  }

  /// The most point and rect area lights that cast a shadow at once, 0 to 64.
  /// Each has six maps, one for every face of a cube around it.
  int get maxPointShadows => _maxPointShadows;
  int _maxPointShadows = 8;
  set maxPointShadows(int value) {
    if (value < 0 || value > kVirtualShadowMaxPoints) {
      throw ArgumentError.value(
        value,
        'maxPointShadows',
        'Must be 0 to $kVirtualShadowMaxPoints',
      );
    }
    _maxPointShadows = value;
  }

  /// How many of the [maxSpotShadows] have maps of 16384 texels, 0 to 64. Those
  /// largest on screen do, and the others have 1024 texels. Each takes about
  /// 100 KiB more than a small one, besides its pages.
  int get detailedSpotShadows => _detailedSpotShadows;
  int _detailedSpotShadows = 16;
  set detailedSpotShadows(int value) {
    if (value < 0 || value > kVirtualShadowMaxDetailedSpots) {
      throw ArgumentError.value(
        value,
        'detailedSpotShadows',
        'Must be 0 to $kVirtualShadowMaxDetailedSpots',
      );
    }
    _detailedSpotShadows = value;
  }

  /// As [detailedSpotShadows], for the [maxPointShadows], 0 to 24. Each has six
  /// maps.
  int get detailedPointShadows => _detailedPointShadows;
  int _detailedPointShadows = 8;
  set detailedPointShadows(int value) {
    if (value < 0 || value > kVirtualShadowMaxDetailedPoints) {
      throw ArgumentError.value(
        value,
        'detailedPointShadows',
        'Must be 0 to $kVirtualShadowMaxDetailedPoints',
      );
    }
    _detailedPointShadows = value;
  }

  /// Added to the level each pixel picks. 1 halves the resolution and takes
  /// about a quarter of the pages.
  double lodBias;

  /// Added to [lodBias] while the light turns, when every page has to be drawn
  /// again each frame. It fades out once the light stands still.
  double movingLodBias;

  /// The most that is added to [lodBias] while the view wants more pages than
  /// the pool holds. It grows and fades with the need, so detail goes evenly
  /// everywhere before any page is left out.
  double maxPoolLodBias;

  /// Whether a view that moves draws the pages it is about to need from its
  /// frustum, before the GPU reports what the pixels see. Without it a newly
  /// seen place has the coarsest shadow until that report arrives.
  bool predictsPages;

  /// Added to [lodBias] for the pages [predictsPages] draws, at least. They get
  /// coarser still when they would not fit in [pageBudget].
  double predictionLodBias;

  /// The pages kept for environment captures, 64 KiB each, while there are
  /// any. At least 64.
  int get maxCapturePages => _maxCapturePages;
  int _maxCapturePages = 512;
  set maxCapturePages(int value) {
    if (value < 64) {
      throw ArgumentError.value(
        value,
        'maxCapturePages',
        'Must be at least 64',
      );
    }
    _maxCapturePages = value;
  }

  /// How much of the blur of `Scene.depthOfField` coarsens the shadows under
  /// it, where fine ones would not be seen. 0 ignores the blur.
  double depthOfFieldBias;

  /// How far from the eye, in world units, a surface that a vertex stage moves
  /// has its shadow follow it. Past it the shadow keeps still, and its pages
  /// are kept. `Node.shadowInvalidation` overrides this for one node.
  double vertexAnimationDistance;

  /// The distance from the eye, in world units, up to which such a shadow is
  /// drawn again every frame. Twice as far it is every second frame, and so on
  /// to every fourth. [double.infinity] draws it every frame everywhere.
  double vertexAnimationFalloff;

  /// Added to the level of detail that an `LodComponent` casts its shadow with.
  /// At 0 it is the level the view would show at the size the caster has in the
  /// shadow map, and 1 picks it as if at half that size.
  /// [double.negativeInfinity] always takes the most detailed level.
  double casterLodBias;

  /// The rays each pixel traces toward a spot, point, or rect area light, and
  /// toward the directional light under `DirectionalShadowFilter.pcss`, 0 to
  /// 32. More make wide soft edges less grainy. 0 gives a hard shadow.
  int get rayCount => _rayCount;
  int _rayCount = 8;
  set rayCount(int value) {
    if (value < 0 || value > 32) {
      throw ArgumentError.value(value, 'rayCount', 'Must be 0 to 32');
    }
    _rayCount = value;
  }

  /// The steps each ray takes through the shadow map, 1 to 32. More let less
  /// light through between casters far from the surface.
  int get samplesPerRay => _samplesPerRay;
  int _samplesPerRay = 8;
  set samplesPerRay(int value) {
    if (value < 1 || value > 32) {
      throw ArgumentError.value(value, 'samplesPerRay', 'Must be 1 to 32');
    }
    _samplesPerRay = value;
  }

  /// Keeps the shadows of still casters in a pool of their own, so a page under
  /// a moving one is drawn again without them. The second pool takes as much
  /// memory as the first, from the first time a caster moves.
  bool separatesStaticCasters;

  /// Shows how the map serves the view, over the finished picture.
  VirtualShadowDebugView debugView;

  /// Whether the sun's shadow is looked up once per screen pixel for the
  /// opaque surfaces, before they are drawn, rather than by every material.
  ///
  /// Saves the lookups of surfaces that end up hidden and of small triangles,
  /// whose edges the GPU shades more than once. It takes a view whose depth
  /// prepass writes normals (as the surface cache and screen-space
  /// reflections do); any other keeps the lookup in the materials.
  bool sunPerPixel;

  /// How faint the light of a point or spot light is, as its intensity over the
  /// distance falloff, where its shadow has faded out. The fade starts at twice
  /// this.
  ///
  /// A shadow lookup costs far more than the rest of a light, and a shadow in
  /// light that nobody sees beside the sun's is wasted. The value depends on
  /// how bright the scene is, so 0, the default, keeps every shadow.
  double get faintestLight => _faintestLight;
  double _faintestLight = 0.0;
  set faintestLight(double value) {
    if (!(value >= 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'faintestLight', 'Must be 0 or more');
    }
    _faintestLight = value;
  }

  /// The light [debugView] shows, a `DirectionalLightComponent`,
  /// `SpotLightComponent`, `PointLightComponent`, or `RectAreaLightComponent`.
  /// Null shows the primary directional light. Pixels that the light does not
  /// reach keep the picture.
  Component? debugLight;

  /// Where [debugView] starts, as a fraction of the view's width. The picture
  /// stays visible left of it. Null shows the debug view everywhere.
  double? debugSplit;

  /// What the map did in the last frame. The scene fills this in.
  final VirtualShadowStatistics statistics = VirtualShadowStatistics();
}
