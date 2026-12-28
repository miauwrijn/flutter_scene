import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skinned_fallback.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// A virtual geometry whose finer pages are loaded as views need them.
class VirtualGeometryStream {
  VirtualGeometryStream(VirtualGeometryIndex index, this.load)
    : mesh = index.mesh,
      rootPage = index.rootPage,
      skin = index.skin,
      assembly = index.assembly,
      part = switch (index.assembly) {
        null => null,
        final assembly => VirtualGeometryStream._part(assembly, load),
      },
      _prefix = '';

  VirtualGeometryStream._part(StreamedAssembly assembly, this.load)
    : mesh = assembly.part,
      rootPage = assembly.rootPage,
      skin = null,
      assembly = null,
      part = null,
      _prefix = kVirtualGeometryPartPrefix;

  final StreamedClusterMesh mesh;

  /// Page 0 of [mesh].
  final PackedClusterPage rootPage;
  final SkinnedFallback? skin;

  /// What [mesh] stands for from afar, and the pages of its part, or null.
  final StreamedAssembly? assembly;
  final VirtualGeometryStream? part;

  /// Loads the file of a page.
  final Future<Uint8List> Function(String name) load;
  final String _prefix;

  /// Loads a page finer than the coarsest.
  Future<PackedClusterPage> loadPage(int page) async =>
      VirtualGeometryIndex.decodePage(mesh, page, await load('$_prefix$page'));

  /// A page without geometry, which only shows the placements under it.
  PackedClusterPage emptyPage(int page) =>
      VirtualGeometryIndex.decodePage(mesh, page, Uint8List(0));

  // The pages in memory and how many scenes have each there.
  final Map<int, ({PackedClusterPage geometry, int users})> _held = {};

  /// Counts up with every page that comes or goes.
  int revision = 0;

  /// The geometry of [page] where it is in memory, for what is not on the GPU.
  /// The coarsest page always is.
  PackedClusterPage? pageAt(int page) =>
      page == 0 ? rootPage : _held[page]?.geometry;

  /// Whether any detail beyond the coarsest page is in memory.
  bool get hasFinerPages => _held.isNotEmpty;

  /// Keeps [geometry] as [page] until as many calls of [release].
  void hold(int page, PackedClusterPage geometry) {
    final held = _held[page];
    _held[page] = (
      geometry: held?.geometry ?? geometry,
      users: (held?.users ?? 0) + 1,
    );
    revision++;
  }

  void release(int page) {
    final held = _held[page];
    if (held == null) return;
    if (held.users > 1) {
      _held[page] = (geometry: held.geometry, users: held.users - 1);
    } else {
      _held.remove(page);
    }
    revision++;
  }
}

/// A page to copy into the geometry on the GPU.
typedef VirtualGeometryPageWrite = ({
  int firstVertex,
  int firstTriangle,
  PackedClusterPage page,
});

/// Keeps the pages of streamed meshes that views ask for in a fixed amount of
/// memory, at the start of the geometry of [VirtualGeometryTables].
///
/// The GPU asks for a page when it draws a cluster that is too coarse because
/// the finer ones are missing. A page is only placed after the pages it refines,
/// and only taken out before them, so what is drawn never has holes.
class VirtualGeometryStreaming {
  VirtualGeometryStreaming(
    this._tables, {
    required this.onLoadError,
    required this.onNews,
  });

  final VirtualGeometryTables _tables;

  /// The most bytes of geometry to keep.
  int memoryBytes = 256 << 20;

  /// The most files to load at once.
  int maxConcurrentLoads = 16;

  /// The most bytes to copy to the GPU in a frame.
  int maxUploadBytes = 4 << 20;

  /// Whether the pages in memory stay readable for raycasts.
  bool keepsPages = true;

  /// How long to wait before a page that failed is loaded again.
  Duration retryDelay = const Duration(seconds: 2);

  /// Called when a page could not be loaded.
  void Function(Object error, StackTrace stack) onLoadError;

  /// Called when another frame would show more, or ask for more.
  final void Function() onNews;

  /// Frames a page stays wanted after a view last asked for it.
  static const int _requestLifetime = 60;

  /// Frames a page counts as in use after a view last drew it. Requests are read
  /// back a few frames late.
  static const int _useLifetime = 30;

  final Map<VirtualGeometryStream, _Placement> _placements = Map.identity();
  final List<_Page?> _pages = [null];
  final Set<_Page> _wanted = {}, _resident = {};
  final List<_Page> _loaded = [];

  // The pages to load next, the most wanted one last.
  List<_Page> _queue = const [];
  final List<VirtualGeometryPageWrite> _writes = [];
  final Set<VirtualGeometryStream> _refined = Set.identity();
  _Ranges _vertices = _Ranges(0), _triangles = _Ranges(0);
  bool _hasSecondUvs = false, _hasInfluences = false, _keptPages = true;
  int _poolBytes = 0, _loading = 0, _frame = 0, _failures = 0;

  bool get isEmpty => _placements.isEmpty;

  /// One more than the largest page number.
  int get pageLimit => _pages.length;

  /// The pages in memory, the bytes they take, and the pages still to come.
  int get residentPages => _residentPages;
  int _residentPages = 0;
  int get residentBytes => _residentBytes;
  int _residentBytes = 0;
  int get pendingPages => _wanted.length;

  /// Page loads that failed so far.
  int get failures => _failures;

  /// Counts a user of [stream] and returns the number of its first page.
  int add(VirtualGeometryStream stream) {
    final placement = _placements[stream] ??= _place(stream);
    _hasNewMeshes = _hasNewMeshes || placement.users == 0;
    placement.users++;
    return placement.firstPage;
  }

  _Placement _place(VirtualGeometryStream stream) {
    final count = stream.mesh.pages.length;
    // The numbers of a removed mesh are used again when they suffice.
    var first = _freeNumbers.indexWhere((run) => run.count >= count);
    if (first >= 0) {
      final run = _freeNumbers.removeAt(first);
      if (run.count > count) {
        _freeNumbers.add((first: run.first + count, count: run.count - count));
      }
      first = run.first;
    } else {
      first = _pages.length;
      _pages.length += count;
    }
    for (var p = 0; p < count; p++) {
      _pages[first + p] = _Page(stream, p, first + p);
    }
    return _Placement(first);
  }

  final List<({int first, int count})> _freeNumbers = [];

  // Whether meshes were added since room was made for them.
  bool _hasNewMeshes = false;

  /// Takes back one [add]. After the last its pages are freed.
  void remove(VirtualGeometryStream stream) {
    final placement = _placements[stream];
    if (placement == null || --placement.users > 0) return;
    _placements.remove(stream);
    final count = stream.mesh.pages.length;
    for (var n = placement.firstPage; n < placement.firstPage + count; n++) {
      final page = _pages[n]!;
      _pages[n] = null;
      page.isGone = true;
      _wanted.remove(page);
      if (_resident.contains(page)) _free(page);
    }
    _tables.placePages({
      for (var p = 0; p < count; p++) placement.firstPage + p: null,
    });
    _loaded.removeWhere((page) => page.isGone);
    _freeNumbers.add((first: placement.firstPage, count: count));
  }

  /// Takes what the GPU noted for each page: 0 for nothing, 1 when a cluster of
  /// it was drawn, and more the more it was missed.
  void takeRequests(Uint32List requests, {bool isForShadows = false}) {
    final count = math.min(requests.length, _pages.length);
    final before = _wanted.length;
    for (var n = 1; n < count; n++) {
      final value = requests[n];
      final page = _pages[n];
      if (value == 0 || page == null) continue;
      page.lastUsed = _frame;
      if (value <= 1) continue;
      if (!_resident.contains(page)) {
        _want(page, value.toDouble(), isForShadows);
      } else if (isForShadows && page.placedAt >= _frame - _useLifetime) {
        // It came for a view after the shadow was drawn without it.
        _refined.add(page.stream);
        onNews();
      }
    }
    if (_wanted.length > before) onNews();
  }

  void _want(_Page page, double priority, bool isForShadows) {
    final isNew = _wanted.add(page);
    page
      ..priority = isNew || page.lastWanted != _frame
          ? priority
          : math.max(page.priority, priority)
      ..lastWanted = _frame
      // The pages of a shadow map ask once and are then kept.
      ..isForShadows = isForShadows || (!isNew && page.isForShadows);
    for (final parent in _parentsOf(page)) {
      parent.lastUsed = _frame;
      if (!_resident.contains(parent)) _want(parent, priority, isForShadows);
    }
  }

  Iterable<_Page> _parentsOf(_Page page) => page.source.parents.map(
    (parent) => _pages[page.number - page.index + parent]!,
  );

  /// Places the pages that arrived and starts loading others. Called once a
  /// frame, before the tables are uploaded.
  void update() {
    _frame++;
    if (_placements.isEmpty) return;
    if (_hasNewMeshes || _madeFor != memoryBytes || _keptPages != keepsPages) {
      _makeRoom();
      _hasNewMeshes = false;
    }
    final moves = <int, int?>{};
    var uploaded = 0;
    // Coarser pages first, since the others wait for them.
    final arrived = _loaded.toList()
      ..sort((a, b) => a.index.compareTo(b.index));
    _loaded.clear();
    for (final page in arrived) {
      if (uploaded >= maxUploadBytes && !page.source.isEmpty) {
        _loaded.add(page);
        continue;
      }
      if (!_parentsOf(page).every(_resident.contains)) {
        // Its parent was given up.
        if (_parentsOf(
          page,
        ).any((p) => !_wanted.contains(p) && !_resident.contains(p))) {
          _forget(page);
        } else {
          _loaded.add(page);
        }
        continue;
      }
      if (!_allocate(page, moves)) {
        // Everything in memory is on screen, so the rest stays coarse.
        _forget(page);
        continue;
      }
      _wanted.remove(page);
      _writes.add((
        firstVertex: page.firstVertex,
        firstTriangle: page.firstTriangle,
        page: page.geometry!,
      ));
      if (page.index != 0) {
        if (keepsPages) {
          page
            ..isHeld = true
            ..stream.hold(page.index, page.geometry!);
        }
        page.geometry = null;
      }
      moves[page.number] = page.firstTriangle;
      uploaded += _bytesOf(page.source);
      if (page.isForShadows) _refined.add(page.stream);
      page.isForShadows = false;
    }
    if (moves.isNotEmpty) _tables.placePages(moves);
    if (_loaded.isNotEmpty) onNews();
    _startLoads();
  }

  // Sets the memory aside, and again when more geometry arrives than it was
  // made for. Every page is then loaded again, so it doubles at least.
  void _makeRoom() {
    var bytes = 0, vertices = 0, triangles = 0;
    var hasSecondUvs = false, hasInfluences = false;
    for (final stream in _placements.keys) {
      hasSecondUvs = hasSecondUvs || stream.mesh.hasSecondUvs;
      hasInfluences = hasInfluences || stream.mesh.hasInfluences;
      for (final page in stream.mesh.pages) {
        bytes += _bytesOf(page);
        vertices += page.vertexCount;
        triangles += page.triangleRoom;
      }
    }
    var roots = 0;
    for (final stream in _placements.keys) {
      roots += _bytesOf(stream.mesh.pages.first);
    }
    // The coarsest pages have to fit in any case, with room for one more.
    final least = roots * 2 + (1 << 20);
    final wanted = math.max(math.min(bytes + bytes ~/ 8, memoryBytes), least);
    final isLarger = wanted > _poolBytes;
    if (!isLarger &&
        _madeFor == memoryBytes &&
        _keptPages == keepsPages &&
        (_hasSecondUvs || !hasSecondUvs) &&
        (_hasInfluences || !hasInfluences)) {
      _addRoots();
      return;
    }
    _madeFor = memoryBytes;
    _keptPages = keepsPages;
    _hasSecondUvs = hasSecondUvs;
    _hasInfluences = hasInfluences;
    _poolBytes = _poolBytes == 0
        ? wanted
        : math.max(
            least,
            math.min(math.max(wanted, _poolBytes * 2), memoryBytes),
          );
    final share = _poolBytes / math.max(1, bytes);
    // Whole texels, and an even number for the second texture channel.
    final vertexRoom = (vertices * share).ceil() + 4 & ~3;
    final triangleRoom = (triangles * share).ceil() + 4 & ~3;
    _vertices = _Ranges(vertexRoom);
    _triangles = _Ranges(triangleRoom);
    _writes.clear();
    _resident.forEach(_release);
    const triangleWords = VirtualGeometryTables.triangleWords;
    final uvRoom = hasSecondUvs ? vertexRoom ~/ triangleWords : 0;
    final influenceRoom = hasInfluences
        ? vertexRoom * influenceWords ~/ triangleWords
        : 0;
    _tables
      ..placePages({for (final page in _resident) page.number: null})
      ..firstStreamedUv = triangleRoom * triangleWords
      ..firstStreamedInfluence = (triangleRoom + uvRoom) * triangleWords
      ..reserveGeometry(
        vertices: vertexRoom,
        triangles: triangleRoom + uvRoom + influenceRoom,
      );
    _resident.clear();
    _residentBytes = 0;
    _residentPages = 0;
    _addRoots();
  }

  int _madeFor = 0;

  // The coarsest pages came with the index.
  void _addRoots() {
    for (final MapEntry(key: stream, value: placement) in _placements.entries) {
      final root = _pages[placement.firstPage]!;
      if (_resident.contains(root) || _loaded.contains(root)) continue;
      root.geometry = stream.rootPage;
      _loaded.add(root);
    }
  }

  // Finds room for a page, for which the ones unused for longest make way.
  bool _allocate(_Page page, Map<int, int?> moves) {
    final ClusterPage(:vertexCount, :triangleRoom) = page.source;
    while (true) {
      final vertex = _vertices.take(vertexCount);
      final triangle = vertex < 0 ? -1 : _triangles.take(triangleRoom);
      if (triangle >= 0) {
        page
          ..firstVertex = vertex
          ..firstTriangle = triangle;
        for (final parent in _parentsOf(page)) {
          parent.children++;
        }
        _resident.add(page);
        page.placedAt = _frame;
        _residentBytes += _bytesOf(page.source);
        if (!page.source.isEmpty) _residentPages++;
        return true;
      }
      if (vertex >= 0) _vertices.give(vertex, vertexCount);
      final oldest = _oldest(keeping: page);
      if (oldest == null) return false;
      _free(oldest);
      moves[oldest.number] = null;
    }
  }

  _Page? _oldest({required _Page keeping}) {
    final parents = _parentsOf(keeping).toSet();
    _Page? oldest;
    for (final page in _resident) {
      if (page.index == 0 || page.children > 0 || parents.contains(page)) {
        continue;
      }
      if (page.lastUsed >= _frame - _useLifetime && keeping.index != 0) {
        continue;
      }
      if (oldest == null || page.lastUsed < oldest.lastUsed) oldest = page;
    }
    return oldest;
  }

  static void _release(_Page page) {
    if (!page.isHeld) return;
    page
      ..isHeld = false
      ..stream.release(page.index);
  }

  void _free(_Page page) {
    _resident.remove(page);
    _release(page);
    _residentBytes -= _bytesOf(page.source);
    if (!page.source.isEmpty) _residentPages--;
    _vertices.give(page.firstVertex, page.source.vertexCount);
    _triangles.give(page.firstTriangle, page.source.triangleRoom);
    for (final parent in page.source.parents) {
      _pages[page.number - page.index + parent]?.children--;
    }
  }

  void _forget(_Page page) {
    _wanted.remove(page);
    page
      ..geometry = null
      ..isForShadows = false
      ..retryAt = _frame + _requestLifetime;
  }

  void _startLoads() {
    _wanted.removeWhere(
      (page) =>
          !page.isForShadows &&
          !page.isLoading &&
          page.geometry == null &&
          _frame - page.lastWanted > _requestLifetime,
    );
    final now = DateTime.now();
    final next = [
      for (final page in _wanted)
        if (!page.isLoading &&
            page.geometry == null &&
            page.retryAt <= _frame &&
            (page.retryTime == null || !now.isBefore(page.retryTime!)))
          page,
    ];
    for (final page in next) {
      if (!page.source.isEmpty) continue;
      page.geometry = page.stream.emptyPage(page.index);
      _loaded.add(page);
    }
    next
      ..removeWhere((page) => page.source.isEmpty)
      // Views before shadows, coarse pages before the ones that wait for them.
      ..sort((a, b) {
        if (a.isForShadows != b.isForShadows) return a.isForShadows ? -1 : 1;
        final order = a.priority.compareTo(b.priority);
        return order != 0 ? order : b.index.compareTo(a.index);
      });
    _queue = next;
    _loadQueued();
  }

  // Starts loads until enough of them run, or what arrived fills the next two
  // uploads.
  void _loadQueued() {
    var waiting = _loaded.fold(0, (sum, page) => sum + _bytesOf(page.source));
    while (_queue.isNotEmpty &&
        _loading < maxConcurrentLoads &&
        waiting < maxUploadBytes * 2) {
      final page = _queue.removeLast();
      if (page.isGone || page.isLoading || page.geometry != null) continue;
      waiting += _bytesOf(page.source);
      unawaited(_load(page));
    }
  }

  Future<void> _load(_Page page) async {
    page.isLoading = true;
    _loading++;
    try {
      final geometry = await page.stream.loadPage(page.index);
      if (page.isGone) return;
      page.geometry = geometry;
      _loaded.add(page);
      onNews();
    } catch (error, stack) {
      if (page.isGone) return;
      _failures++;
      page.retryTime = DateTime.now().add(retryDelay);
      onLoadError(error, stack);
      Timer(retryDelay, () {
        if (!page.isGone) onNews();
      });
    } finally {
      page.isLoading = false;
      _loading--;
      _loadQueued();
    }
  }

  int _bytesOf(ClusterPage page) =>
      page.vertexCount *
          (VirtualGeometryTables.vertexWords +
              1 +
              (_hasInfluences ? influenceWords : 0)) *
          4 +
      page.triangleRoom * VirtualGeometryTables.triangleWords * 4;

  /// The pages placed since the last call, in the order to copy them.
  List<VirtualGeometryPageWrite> takeWrites() {
    final out = _writes.toList();
    _writes.clear();
    return out;
  }

  /// The meshes with more detail since the last call that shadows had asked for.
  Set<VirtualGeometryStream> takeRefined() {
    final out = Set<VirtualGeometryStream>.identity()..addAll(_refined);
    _refined.clear();
    return out;
  }

  void dispose() {
    for (final page in _pages) {
      page?.isGone = true;
    }
    _resident.forEach(_release);
    _placements.clear();
    _wanted.clear();
    _resident.clear();
    _loaded.clear();
    _queue = const [];
    _writes.clear();
  }
}

class _Placement {
  _Placement(this.firstPage);

  final int firstPage;
  int users = 0;
}

class _Page {
  _Page(this.stream, this.index, this.number);

  final VirtualGeometryStream stream;

  /// Its number in the mesh, and over all of them.
  final int index, number;

  ClusterPage get source => stream.mesh.pages[index];

  /// What was loaded, until it is placed. The coarsest page keeps it.
  PackedClusterPage? geometry;
  int firstVertex = 0, firstTriangle = 0;

  /// The pages in memory that refine it.
  int children = 0;
  int lastUsed = -1, lastWanted = -1, retryAt = 0, placedAt = 0;
  double priority = 0;
  DateTime? retryTime;
  bool isLoading = false, isForShadows = false, isGone = false;
  bool isHeld = false;
}

/// Runs of free places, sorted, no two of them touching.
class _Ranges {
  _Ranges(int count) : _free = [if (count > 0) (first: 0, count: count)];

  final List<({int first, int count})> _free;

  /// The start of [count] places now taken, or -1.
  int take(int count) {
    if (count == 0) return 0;
    for (var i = 0; i < _free.length; i++) {
      final run = _free[i];
      if (run.count < count) continue;
      if (run.count == count) {
        _free.removeAt(i);
      } else {
        _free[i] = (first: run.first + count, count: run.count - count);
      }
      return run.first;
    }
    return -1;
  }

  void give(int first, int count) {
    if (count == 0) return;
    var i = _free.indexWhere((run) => run.first > first);
    if (i < 0) i = _free.length;
    var start = first, end = first + count;
    if (i < _free.length && _free[i].first == end) {
      end += _free.removeAt(i).count;
    }
    if (i > 0 && _free[i - 1].first + _free[i - 1].count == start) {
      start = _free.removeAt(--i).first;
    }
    _free.insert(i, (first: start, count: end - start));
  }
}
