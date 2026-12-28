import 'dart:math' as math;
import 'dart:typed_data';

import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/virtual_shadow/virtual_shadow_clipmap.dart';
import 'package:scene3d/src/virtual_shadow/virtual_shadow_local_map.dart';

/// What became of a page this frame.
enum VirtualShadowPageState {
  /// The slot holds no page.
  empty,

  /// The page was kept as it was.
  cached,

  /// The page was drawn again over its still casters, which were kept.
  staticCached,

  /// The whole page was drawn.
  drawn,
}

// A list the compiler knows the class of: read through any other reference, each
// entry becomes an object.
class _Table {
  _Table(int length) : entries = Float32List(length);

  final Float32List entries;
}

/// A page kept in one square of the page pool.
class VirtualShadowSlot {
  VirtualShadowSlot._(this.index, this.page);

  /// Where the page lies in the pool.
  final int index;

  /// The page this slot holds.
  VirtualShadowPage page;

  /// Whether the slot holds the page's depths yet.
  bool isDrawn = false;

  /// Whether a caster in the page changed since it was drawn. It is still
  /// read until it is drawn again.
  bool isStale = false;

  /// Whether a caster in the page has more detail than it was drawn with. The
  /// page is close without it, so others go first.
  bool isCoarse = false;

  /// Whether the static pool holds the page's still casters.
  bool hasStatic = false;

  VirtualShadowPageState state = VirtualShadowPageState.cached;

  int _wantedFrame = 0;

  // The update the slot first waited in to be drawn again, or 0.
  int _waitingSince = 0;
}

/// Decides which pages are kept and drawn, for every directional light's
/// [VirtualShadowClipmap] and every [VirtualShadowLocalMap] in one pool.
///
/// Holds no GPU state, so its choices can be tested on their own.
class VirtualShadowPageCache {
  VirtualShadowPageCache(this.clipmap, {required this.capacity});

  /// The primary directional light's clipmap.
  final VirtualShadowClipmap clipmap;

  /// Whether the primary directional light has a shadow. Its pages are dropped
  /// otherwise.
  bool usesClipmap = true;

  /// The other directional lights' clipmaps, by their index.
  final Map<int, VirtualShadowClipmap> sunMaps = {};

  /// Every clipmap that has a shadow.
  Iterable<VirtualShadowClipmap> get usedClipmaps => [
    if (usesClipmap) clipmap,
    ...sunMaps.values,
  ];

  /// The maps whose pages keep their depths when casters change, for lights
  /// that draw their shadow on demand.
  final Set<int> frozenMaps = {};

  final Map<int, VirtualShadowLocalMap> _localMaps = {};

  /// The spot and point lights' maps, by their index.
  Map<int, VirtualShadowLocalMap> get localMaps => _localMaps;

  /// The slots in the pool.
  final int capacity;

  final Map<VirtualShadowPage, int> _requests = {};
  final Map<VirtualShadowPage, VirtualShadowSlot> _slots = {};
  // The slots of each map, or null when that has to be worked out again.
  Map<int, List<VirtualShadowSlot>>? _slotsByMap;
  final List<int> _free = [];
  int _used = 0;
  int _frame = 0;
  // The maps whose page table changed.
  final Set<int> _changedTables = {kVirtualShadowClipmapIndex};

  // The list each clipmap's table is written to. One takes most of a megabyte,
  // and a walk needs another nearly every frame.
  final Map<int, _Table> _tables = {};
  final Map<int, (int, int)> _tableEyes = {};

  /// The finest level kept this frame. Above 0 when the pool cannot hold all
  /// that was asked for.
  int get finestLevel => _finestLevel;
  int _finestLevel = 0;

  /// The pages held, by page.
  Map<VirtualShadowPage, VirtualShadowSlot> get slots => _slots;

  Map<int, List<VirtualShadowSlot>> get _mapSlots {
    if (_slotsByMap case final known?) return known;
    final slots = _slotsByMap = {};
    for (final slot in _slots.values) {
      (slots[slot.page.map] ??= []).add(slot);
    }
    return slots;
  }

  /// The pages asked for within their lifetime.
  int get requestCount => _requests.length;

  /// The drawn pages that a changed caster made stale since the last frame.
  int invalidatedCount = 0;

  /// The space with index [map], or null when nothing uses it now.
  VirtualShadowSpace? spaceOf(int map) =>
      isVirtualShadowSunMap(map) ? clipmapOf(map) : _localMaps[map];

  /// The clipmap with index [map], or null when nothing uses it now.
  VirtualShadowClipmap? clipmapOf(int map) => map == kVirtualShadowClipmapIndex
      ? (usesClipmap ? clipmap : null)
      : sunMaps[map];

  bool _isUsed(VirtualShadowPage page) =>
      spaceOf(page.map)?.contains(page) ?? false;

  /// Puts [map] in use. Its pages are drawn again when the light moved.
  void setLocalMap(VirtualShadowLocalMap map) {
    final old = _localMaps[map.index];
    if (old != null && old.worldToClip == map.worldToClip) return;
    _localMaps[map.index] = map;
    _changedTables.add(map.index);
    // So a small map starts with a page as well.
    request(map.coarsestPage);
    // The old pages show the shadow from where the light was, so a coarse page
    // drawn now is the better one to read.
    for (final slot in _slots.values) {
      if (slot.page.map != map.index) continue;
      slot
        ..isDrawn = false
        ..hasStatic = false;
    }
  }

  /// Drops the pages of the local map with [index].
  void removeLocalMap(int index) => _localMaps.remove(index);

  /// Asks for [page] and every coarser page over it.
  void request(VirtualShadowPage page) {
    final space = spaceOf(page.map);
    if (space == null) return;
    var current = page;
    while (space.contains(current) && _requests[current] != _frame) {
      _requests[current] = _frame;
      current = current.parent;
    }
  }

  /// Asks for the pages of a clipmap's [level] within [reach] of a light-space
  /// point.
  void requestAround(
    int level,
    double x,
    double y,
    double reach, {
    int map = kVirtualShadowClipmapIndex,
  }) {
    final first = clipmap.pageAt(level, x - reach, y - reach);
    final last = clipmap.pageAt(level, x + reach, y + reach);
    for (var pageY = first.y; pageY <= last.y; pageY++) {
      for (var pageX = first.x; pageX <= last.x; pageX++) {
        request(VirtualShadowPage(level, pageX, pageY, map: map));
      }
    }
  }

  /// Asks for the pages of a local map's [level] within [reach] of ([u], [v]),
  /// both as fractions of the map.
  void requestLocal(int map, int level, double u, double v, double reach) {
    final side = VirtualShadowLocalMap.pagesPerSide(level);
    int page(double at) => (at * side).floor().clamp(0, side - 1);
    for (var y = page(v - reach); y <= page(v + reach); y++) {
      for (var x = page(u - reach); x <= page(u + reach); x++) {
        request(VirtualShadowPage(level, x, y, map: map));
      }
    }
  }

  /// Marks the drawn pages under [bounds] to be drawn again. Null marks all,
  /// or only those of [map] when that is given. Without it [frozenMaps] keep
  /// theirs.
  ///
  /// With [keepStatic] only moving casters changed, so what the static pool
  /// holds of the pages stays good.
  ///
  /// With [isRefinement] the casters only got more detail, and the pages are
  /// drawn again as there is time.
  void invalidate(
    Aabb3? bounds, {
    bool keepStatic = false,
    bool isRefinement = false,
    int? map,
  }) {
    void mark(VirtualShadowSlot slot) {
      if (map == null && frozenMaps.contains(slot.page.map)) return;
      if (isRefinement) {
        slot.isCoarse = true;
        return;
      }
      if (!slot.isStale) invalidatedCount++;
      slot.isStale = true;
      if (!keepStatic) slot.hasStatic = false;
    }

    _mapSlots.forEach((slotMap, slots) {
      if (map != null && slotMap != map) return;
      if (bounds == null) return slots.forEach(mark);
      final test = spaceOf(slotMap)?.overlapTest(bounds);
      if (test == null) return;
      for (final slot in slots) {
        if (slot.isStale && (keepStatic || !slot.hasStatic)) continue;
        if (test(slot.page)) mark(slot);
      }
    });
  }

  /// Marks those of [pages] that are still held to be drawn again whole, since
  /// something was left out of them.
  void redraw(Iterable<VirtualShadowPage> pages) {
    for (final page in pages) {
      _slots[page]
        ?..isStale = true
        ..hasStatic = false;
    }
  }

  /// Carries the requests over to a new layout of the clipmap with index [map]
  /// and drops its pages, since none was drawn for it.
  void relocate(
    VirtualShadowPage Function(VirtualShadowPage) moved, {
    int map = kVirtualShadowClipmapIndex,
  }) {
    final requests = Map.of(_requests);
    _requests.clear();
    requests.forEach((page, frame) {
      _requests[page.map == map ? moved(page) : page] = frame;
    });
    _dropSlots((page) => page.map != map);
  }

  /// Drops every page.
  void clear() {
    _slots.clear();
    _slotsByMap = null;
    _free.clear();
    _used = 0;
    _changedTables
      ..add(kVirtualShadowClipmapIndex)
      ..addAll(sunMaps.keys)
      ..addAll(_localMaps.keys);
  }

  void _dropSlots(bool Function(VirtualShadowPage) keeps) {
    _slots.removeWhere((page, slot) {
      if (keeps(page)) return false;
      _slotsByMap = null;
      _free.add(slot.index);
      _changedTables.add(page.map);
      return true;
    });
  }

  /// Starts a frame and returns the slots to draw in it, at most [budget].
  ///
  /// Pages wanted within [lifetime] frames get a slot, taking the longest
  /// unwanted ones when the pool is full.
  ///
  /// At most [refinements] pages are drawn only for more detail.
  List<VirtualShadowSlot> update({
    required int budget,
    required int lifetime,
    int? refinements,
  }) {
    _frame++;
    for (final clipmap in usedClipmaps) {
      clipmap.fallbackPages.forEach(request);
    }
    for (final map in _localMaps.values) {
      map.fallbackPages.forEach(request);
    }
    _requests.removeWhere(
      (page, frame) => _frame - frame > lifetime || !_isUsed(page),
    );

    // Leave out the finest levels until the rest fits. Every map keeps its
    // coarsest.
    int coarsestOf(VirtualShadowPage page) => spaceOf(page.map)!.levelCount - 1;
    final counts = List.filled(kVirtualShadowMaxLevels, 0);
    var total = _requests.length;
    for (final page in _requests.keys) {
      if (page.level < coarsestOf(page)) counts[page.level]++;
    }
    _finestLevel = 0;
    while (total > capacity && _finestLevel < counts.length - 1) {
      total -= counts[_finestLevel++];
    }

    _dropSlots(_isUsed);

    // Coarse pages first, so a new area gets a rough shadow right away.
    final wanted = [
      for (final page in _requests.keys)
        if (page.level >= _finestLevel || page.level == coarsestOf(page)) page,
    ];
    // Counted from each map's coarsest, so no map waits for another's.
    int rank(VirtualShadowPage page) => coarsestOf(page) - page.level;
    wanted.sort((a, b) => rank(a).compareTo(rank(b)));
    final missing = <VirtualShadowPage>[];
    for (final page in wanted) {
      final slot = _slots[page];
      if (slot == null) {
        missing.add(page);
      } else {
        slot._wantedFrame = _frame;
      }
    }

    // Pages with moved casters, and pages with none yet, share the budget, so
    // neither can hold up the other for good.
    final stale = <VirtualShadowSlot>[];
    for (final slot in _slots.values) {
      if (!slot.isStale && slot.isDrawn) continue;
      if (slot._wantedFrame == _frame) {
        if (slot._waitingSince == 0) slot._waitingSince = _frame;
        stale.add(slot);
      } else if (slot.isDrawn) {
        // Nothing will draw it again until it is wanted, so what reads it takes
        // a coarser page rather than a shadow that is no longer there.
        slot.isDrawn = false;
        _changedTables.add(slot.page.map);
      }
    }
    // The longest waiting first. By level alone, coarse pages that change every
    // frame would keep the fine ones from ever being drawn.
    stale.sort((a, b) {
      final byAge = a._waitingSince.compareTo(b._waitingSince);
      return byAge != 0 ? byAge : rank(a.page).compareTo(rank(b.page));
    });
    final forMissing = missing.length.clamp(
      0,
      stale.length < budget - budget ~/ 2
          ? budget - stale.length
          : (budget + 1) ~/ 2,
    );
    for (final slot in _slots.values) {
      slot.state = VirtualShadowPageState.cached;
    }
    final drawn = <VirtualShadowSlot>[
      for (final page in missing.take(forMissing))
        if (_allocate(page) case final slot?) slot,
    ];
    drawn.addAll(stale.take(budget - drawn.length));
    final coarse = [
      for (final slot in _slots.values)
        if (slot.isCoarse &&
            slot.isDrawn &&
            !slot.isStale &&
            slot._wantedFrame == _frame)
          slot,
    ]..sort((a, b) => rank(a.page).compareTo(rank(b.page)));
    final refined = math.min(refinements ?? budget, budget - drawn.length);
    hasCoarsePages = coarse.length > refined;
    for (final slot in coarse.take(refined)) {
      drawn.add(slot..hasStatic = false);
    }
    for (final slot in drawn) {
      if (!slot.isDrawn) _changedTables.add(slot.page.map);
      slot
        ..isDrawn = true
        ..isStale = false
        // Only its moving casters are drawn again over what the static pool has.
        ..isCoarse = slot.isCoarse && slot.hasStatic
        .._waitingSince = 0
        ..state = VirtualShadowPageState.drawn;
    }
    return drawn;
  }

  /// Whether pages in view still wait to be drawn with more detail.
  bool hasCoarsePages = false;

  VirtualShadowSlot? _allocate(VirtualShadowPage page) {
    final int index;
    if (_free.isNotEmpty) {
      index = _free.removeLast();
    } else if (_used < capacity) {
      index = _used++;
    } else {
      VirtualShadowSlot? oldest;
      for (final slot in _slots.values) {
        if (slot._wantedFrame == _frame) continue;
        if (oldest == null || slot._wantedFrame < oldest._wantedFrame) {
          oldest = slot;
        }
      }
      if (oldest == null) return null;
      _slots.remove(oldest.page);
      _changedTables.add(oldest.page.map);
      index = oldest.index;
    }
    _slotsByMap = null;
    return _slots[page] = VirtualShadowSlot._(index, page)
      .._wantedFrame = _frame;
  }

  /// Multiplies the level in a table entry.
  static const int entryLevelScale = 65536;

  /// The page table of the clipmap with index [map], or null while it equals the
  /// last one returned.
  ///
  /// One square of [kVirtualShadowPagesPerSide] entries per level, side by
  /// side, where a page sits at its coordinates modulo the square's side. An
  /// entry names the page's slot, or that of the finest drawn page over it, as
  /// `1 + slot + level * entryLevelScale`, and is 0 where none is drawn.
  ///
  /// The same list is filled again by the next call for the map.
  Float32List? takeTable([int map = kVirtualShadowClipmapIndex]) {
    final clipmap = clipmapOf(map);
    if (clipmap == null) return null;
    // The windows move with the finest page under the eye.
    final eye = clipmap.windowOrigin(0);
    final isChanged = _changedTables.remove(map);
    if (!isChanged && eye == _tableEyes[map]) return null;
    _tableEyes[map] = eye;
    const side = kVirtualShadowPagesPerSide;
    // The side is a power of two, so this is the remainder.
    const last = side - 1;
    final levels = clipmap.levelCount;
    final width = side * levels;
    var kept = _tables[map];
    if (kept == null || kept.entries.length != width * side) {
      kept = _tables[map] = _Table(width * side);
    } else {
      kept.entries.fillRange(0, width * side, 0.0);
    }
    final table = kept.entries;
    final drawn = List.generate(levels, (_) => <VirtualShadowSlot>[]);
    for (final slot in _mapSlots[map] ?? const <VirtualShadowSlot>[]) {
      if (slot.isDrawn) drawn[slot.page.level].add(slot);
    }
    for (var level = levels - 1; level >= 0; level--) {
      if (level + 1 < levels) {
        final (firstX, firstY) = clipmap.windowOrigin(level);
        final (parentX, parentY) = clipmap.windowOrigin(level + 1);
        // The part of the window that the coarser one covers.
        final startX = math.max(firstX, parentX * 2);
        final startY = math.max(firstY, parentY * 2);
        final endX = math.min(firstX + side, (parentX + side) * 2);
        final endY = math.min(firstY + side, (parentY + side) * 2);
        for (var y = startY; y < endY; y++) {
          final row = (y & last) * width + level * side;
          final parentRow =
              (((y - (y & 1)) ~/ 2) & last) * width + (level + 1) * side;
          for (var x = startX; x < endX; x++) {
            table[row + (x & last)] =
                table[parentRow + (((x - (x & 1)) ~/ 2) & last)];
          }
        }
      }
      for (final slot in drawn[level]) {
        final page = slot.page;
        table[(page.y & last) * width + level * side + (page.x & last)] =
            1.0 + slot.index + level * entryLevelScale;
      }
    }
    return table;
  }

  /// The page tables of the local maps that changed since the last call, by
  /// index.
  ///
  /// A block of [VirtualShadowLocalMap.tableSize] entries, with each level at
  /// its [VirtualShadowLocalMap.tableOffset]. The entries read as in
  /// [takeTable].
  Map<int, Float32List> takeLocalTables() {
    Float32List emptyTable(int map) {
      final (width, height) = VirtualShadowLocalMap.tableSize(map);
      return Float32List(width * height);
    }

    final tables = <int, Float32List>{
      for (final map in _changedTables)
        if (_localMaps.containsKey(map)) map: emptyTable(map),
    };
    _changedTables.removeWhere((map) => !isVirtualShadowSunMap(map));
    if (tables.isEmpty) return tables;
    final slots = <(int, int), List<VirtualShadowSlot>>{};
    for (final slot in _slots.values) {
      final page = slot.page;
      if (!slot.isDrawn || !tables.containsKey(page.map)) continue;
      (slots[(page.map, page.level)] ??= []).add(slot);
    }
    tables.forEach((map, table) {
      final (width, _) = VirtualShadowLocalMap.tableSize(map);
      final finest = VirtualShadowLocalMap.firstLevelOf(map);
      for (
        var level = kVirtualShadowLocalLevels - 1;
        level >= finest;
        level--
      ) {
        final (firstX, firstY) = VirtualShadowLocalMap.tableOffset(map, level);
        if (level + 1 < kVirtualShadowLocalLevels) {
          final (parentFirstX, parentFirstY) =
              VirtualShadowLocalMap.tableOffset(map, level + 1);
          final side = VirtualShadowLocalMap.pagesPerSide(level);
          for (var y = 0; y < side; y++) {
            for (var x = 0; x < side; x++) {
              table[(firstY + y) * width + firstX + x] =
                  table[(parentFirstY + y ~/ 2) * width +
                      parentFirstX +
                      x ~/ 2];
            }
          }
        }
        for (final slot in slots[(map, level)] ?? const <VirtualShadowSlot>[]) {
          table[(firstY + slot.page.y) * width + firstX + slot.page.x] =
              1.0 + slot.index + level * entryLevelScale;
        }
      }
    });
    return tables;
  }
}
