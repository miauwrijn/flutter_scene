import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';

/// What [VirtualGeometrySettings.debugView] shows in place of the materials.
/// {@category Geometry}
enum VirtualGeometryDebugView {
  /// The materials themselves.
  none,

  /// A color per cluster.
  clusters,

  /// A color per triangle.
  triangles,

  /// Green where small triangles were rasterized by the compute shader that
  /// takes whole triangles, red where large ones went through its tiles.
  rasterizer,

  /// A color per instance.
  instances,

  /// The simplification error of each cluster, from blue for none to red.
  levels,
}

/// What virtual geometry did in a recent frame.
/// {@category Geometry}
class VirtualGeometryStatistics {
  /// The meshes and instances that passed culling.
  int instances = 0;

  /// The clusters drawn.
  int clusters = 0;

  /// The triangles of the clusters drawn.
  int triangles = 0;

  /// The triangles every instance has at full detail.
  int sourceTriangles = 0;

  /// The pieces that displaced triangles were split into.
  int displacedPieces = 0;

  /// The error allowed, in pixels. It is [VirtualGeometrySettings.pixelError]
  /// unless [VirtualGeometrySettings.lowersDetailToFit] raised it.
  double pixelError = 0;

  /// What did not fit [VirtualGeometrySettings.maxInstances],
  /// [VirtualGeometrySettings.maxClusters] or
  /// [VirtualGeometrySettings.maxDisplacedPieces] and is missing from the
  /// picture.
  int dropped = 0;

  /// The triangles drawn into virtual shadow maps, in the last frame that drew
  /// any page. A triangle counts once for each page.
  int shadowTriangles = 0;

  /// What did not fit [VirtualGeometrySettings.maxShadowInstances],
  /// [VirtualGeometrySettings.maxShadowClusters] or
  /// [VirtualGeometrySettings.maxDisplacedPieces] and casts no shadow in a page.
  int shadowDropped = 0;

  /// The pages of streamed meshes in memory, and the bytes they take.
  int streamedPages = 0;
  int streamedBytes = 0;

  /// The pages that are wanted and not in memory yet.
  int pendingPages = 0;

  @override
  String toString() =>
      'instances $instances, clusters $clusters, triangles $triangles of '
      '$sourceTriangles, displaced pieces $displacedPieces, dropped $dropped, shadow triangles $shadowTriangles, '
      'shadow dropped $shadowDropped, streamed pages $streamedPages '
      '($streamedBytes bytes), pending $pendingPages';
}

/// How a scene draws its [VirtualGeometry].
///
/// It needs compute shaders and a perspective camera. Render textures,
/// environment captures, planar reflections, and devices without compute draw
/// the simplified mesh each [VirtualGeometry] carries, and so do shadows without
/// a virtual shadow map. Traced lighting sees it too, unless
/// [VirtualGeometry.tracedError] asks for another. `Scene.raycast` hits the
/// triangles at full detail, or the finest in memory of a streamed mesh.
/// {@category Geometry}
class VirtualGeometrySettings {
  /// Whether clusters are drawn. When false every [VirtualGeometry] draws its
  /// simplified mesh.
  bool enabled = true;

  /// How far a drawn surface may lie from the full detail one, in pixels.
  /// Raise it to draw fewer triangles.
  ///
  /// It measures how far the surface moves and not how its shading changes, so
  /// fine relief may look smoother. A smaller value keeps more of it.
  double get pixelError => _pixelError;
  double _pixelError = 1.0;
  set pixelError(double value) {
    if (!(value > 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'pixelError', 'must be positive');
    }
    _pixelError = value;
  }

  /// Whether a view allows a larger [pixelError] while it wants more than
  /// [maxInstances] or [maxClusters].
  ///
  /// What does not fit is missing from the picture otherwise.
  bool lowersDetailToFit = true;

  /// The mean triangle size, in pixels, up to which a cluster is drawn one
  /// whole triangle at a time. Larger ones are split over screen tiles.
  ///
  /// A higher value takes work off the tiles and leaves more pixels to each
  /// lane, so past some size it costs more than it saves. Past 32 the largest
  /// triangles go to the tiles anyway.
  double get smallTriangleSize => _smallTriangleSize;
  double _smallTriangleSize = 16.0;
  set smallTriangleSize(double value) {
    if (!(value >= 0.0)) {
      throw ArgumentError.value(
        value,
        'smallTriangleSize',
        'must not be negative',
      );
    }
    _smallTriangleSize = value;
  }

  /// How many pixels a triangle of a [VirtualGeometry.displacement] is wide, on
  /// screen and in virtual shadow maps. A larger value draws fewer of them.
  double get displacementPixels => _displacementPixels;
  double _displacementPixels = 3.0;
  set displacementPixels(double value) {
    if (!(value >= 0.5) || !value.isFinite) {
      throw ArgumentError.value(
        value,
        'displacementPixels',
        'must be at least 0.5',
      );
    }
    _displacementPixels = value;
  }

  /// The most pieces of displaced triangles drawn in a frame, for a view and for
  /// its virtual shadow maps. A piece has up to 64 triangles and takes 8 bytes.
  /// None are taken without a [VirtualGeometry.displacement].
  int get maxDisplacedPieces => _maxDisplacedPieces;
  int _maxDisplacedPieces = 1 << 18;
  set maxDisplacedPieces(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 24, 'maxDisplacedPieces');
    _maxDisplacedPieces = value;
  }

  /// Whether clusters hidden behind others are skipped.
  bool occlusionCulling = true;

  /// The most instances a view draws in a frame.
  int get maxInstances => _maxInstances;
  int _maxInstances = 1 << 20;
  set maxInstances(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 24, 'maxInstances');
    _maxInstances = value;
  }

  /// The most clusters of small triangles a view draws in a frame. The buffers
  /// for them take about 60 bytes each.
  int get maxClusters => _maxClusters;
  int _maxClusters = 1 << 19;
  set maxClusters(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 22, 'maxClusters');
    _maxClusters = value;
  }

  /// Whether clusters are drawn into virtual shadow maps. When false their
  /// shadows come from the simplified meshes.
  bool castsShadows = true;

  /// How far the surface that casts a shadow may lie from the full detail one,
  /// in texels of the virtual shadow map.
  double get shadowTexelError => _shadowTexelError;
  double _shadowTexelError = 1.0;
  set shadowTexelError(double value) {
    if (!(value > 0.0) || !value.isFinite) {
      throw ArgumentError.value(value, 'shadowTexelError', 'must be positive');
    }
    _shadowTexelError = value;
  }

  /// The most instances drawn into shadow pages in a frame, counted once for
  /// each page. The buffers take 96 bytes each.
  int get maxShadowInstances => _maxShadowInstances;
  int _maxShadowInstances = 1 << 18;
  set maxShadowInstances(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 22, 'maxShadowInstances');
    _maxShadowInstances = value;
  }

  /// About how many triangles to draw into shadow pages in a frame, counted once
  /// for each page. Pages beyond it wait for a next frame.
  int get maxShadowTriangles => _maxShadowTriangles;
  int _maxShadowTriangles = 1 << 26;
  set maxShadowTriangles(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 30, 'maxShadowTriangles');
    _maxShadowTriangles = value;
  }

  /// The most clusters drawn into shadow pages in a frame, counted once for
  /// each page. The buffer takes 16 bytes each.
  int get maxShadowClusters => _maxShadowClusters;
  int _maxShadowClusters = 1 << 19;
  set maxShadowClusters(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 22, 'maxShadowClusters');
    _maxShadowClusters = value;
  }

  /// The most bytes of GPU memory for the pages of streamed meshes. See
  /// `VirtualGeometry.open`.
  ///
  /// Pages unused for longest make way for others. When all of them are on
  /// screen the rest of the picture stays coarser. Changing it loads every page
  /// again.
  int get streamingMemory => _streamingMemory;
  int _streamingMemory = 256 << 20;
  set streamingMemory(int value) {
    RangeError.checkValueInInterval(value, 1 << 20, 1 << 31, 'streamingMemory');
    _streamingMemory = value;
  }

  /// The most pages of streamed meshes to load at once.
  int get maxConcurrentLoads => _maxConcurrentLoads;
  int _maxConcurrentLoads = 16;
  set maxConcurrentLoads(int value) {
    RangeError.checkValueInInterval(value, 1, 1024, 'maxConcurrentLoads');
    _maxConcurrentLoads = value;
  }

  /// The most bytes of loaded pages to copy to the GPU in a frame. At least one
  /// page is copied.
  int get maxStreamingUpload => _maxStreamingUpload;
  int _maxStreamingUpload = 4 << 20;
  set maxStreamingUpload(int value) {
    RangeError.checkValueInInterval(value, 1, 1 << 31, 'maxStreamingUpload');
    _maxStreamingUpload = value;
  }

  /// Whether raycasts hit the pages of streamed meshes that are in memory.
  ///
  /// It keeps them in main memory as well, up to [streamingMemory] more bytes.
  /// When false rays hit the simplified mesh, or the coarsest clusters of a
  /// character. Changing it loads every page again.
  bool raycastsStreamedPages = true;

  /// How long to wait before a page that failed to load is loaded again.
  Duration streamingRetryDelay = const Duration(seconds: 2);

  /// Called when a page of a streamed mesh failed to load. When null the error
  /// is reported like any other of the engine.
  void Function(Object error, StackTrace stack)? onStreamingError;

  /// What to show in place of the materials.
  VirtualGeometryDebugView debugView = VirtualGeometryDebugView.none;

  /// Whether [statistics] is read back from the GPU.
  bool collectStatistics = false;

  /// The first view's work, a few frames old. Zero until
  /// [collectStatistics] is set.
  final VirtualGeometryStatistics statistics = VirtualGeometryStatistics();
}
