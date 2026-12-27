import 'dart:collection';
import 'dart:math' as math;

import 'package:scene_core/src/base/foundation.dart';

import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// A page and its slot in the pool.
/// {@category Rendering}
@immutable
class VirtualTexturePoolEntry {
  const VirtualTexturePoolEntry(
    this.page,
    this.column,
    this.row, {
    this.fade = 1,
  });

  final VirtualTexturePage page;
  final int column;
  final int row;

  /// How far the page has faded in over the coarser one, from 0 to 1.
  final double fade;
}

/// Which pages a runtime virtual texture holds and where. Reached through
/// `RuntimeVirtualTexture.pool`, for debug views.
/// {@category Rendering}
class VirtualTexturePagePool {
  @internal
  VirtualTexturePagePool(this.layout) {
    reset();
  }

  final VirtualTextureLayout layout;

  // Least recently used first.
  final LinkedHashMap<VirtualTexturePage, _Resident> _residents =
      LinkedHashMap();
  final List<int> _freeSlots = [];

  // The pages not all the way in yet.
  final Set<VirtualTexturePage> _fading = {};

  /// The pages in the pool.
  Iterable<VirtualTexturePoolEntry> get entries =>
      _residents.entries.map((e) => _entry(e.key, e.value));

  int get residentCount => _residents.length;

  /// How many pages the last update asked for.
  int get requestedCount => _requestedCount;
  int _requestedCount = 0;

  /// How many of those still wait to be baked, missing or out of date.
  int get pendingCount => _pendingCount;
  int _pendingCount = 0;

  /// How many pages are still fading in.
  int get fadingCount => _fading.length;

  /// Whether the page over the whole area is in, so there is something to read
  /// everywhere.
  bool get isReady =>
      _residents.containsKey(VirtualTexturePage(layout.levelCount - 1, 0, 0));

  bool isResident(VirtualTexturePage page) => _residents.containsKey(page);

  /// Forgets every page.
  @internal
  void reset() {
    _residents.clear();
    _fading.clear();
    _requestedCount = 0;
    _pendingCount = 0;
    _freeSlots
      ..clear()
      ..addAll([for (var i = layout.poolPageCount - 1; i >= 0; i--) i]);
  }

  /// Marks the pages [touches] picks out of date. They stay readable until
  /// they are baked again.
  @internal
  void invalidate(bool Function(VirtualTexturePage page) touches) {
    _residents.forEach((page, resident) {
      if (touches(page)) resident.isStale = true;
    });
  }

  /// Makes room for [requested] and returns the pages to bake, at most
  /// [budget] of them. [requested] holds the page over the whole area, which is
  /// baked over budget if it has to be, and the parent of every other page.
  ///
  /// [fadeStep] is the share of a fade that has passed since the last update.
  /// From 1 on, pages show at once.
  @internal
  VirtualTexturePoolUpdate update(
    Set<VirtualTexturePage> requested, {
    required int budget,
    double fadeStep = 1,
  }) {
    final missing = <VirtualTexturePage>[];
    final stale = <VirtualTexturePage>[];
    final finestFirst = requested.toList()
      ..sort((a, b) => a.level.compareTo(b.level));
    for (final page in finestFirst) {
      // Taken out and put back, so it moves to the recently used end, and a
      // page never goes before the finer ones that fade in from it.
      final resident = _residents.remove(page);
      if (resident == null) {
        missing.add(page);
        continue;
      }
      _residents[page] = resident;
      if (resident.isStale) stale.add(page);
    }
    var mappingChanged = false;
    // Out of date and out of sight, so not worth baking again.
    _residents.removeWhere((page, resident) {
      if (!resident.isStale || requested.contains(page)) return false;
      _freeSlots.add(resident.slot);
      _fading.remove(page);
      mappingChanged = true;
      return true;
    });

    // Coarse first, since a coarse page stands in for every finer one it
    // covers. For what only changed, the finest are the ones on screen.
    missing.sort((a, b) => b.level.compareTo(a.level));
    stale.sort((a, b) => a.level.compareTo(b.level));
    final bakes = <VirtualTexturePoolEntry>[];
    final limit = math.max(budget, isReady ? 0 : 1);
    for (final page in missing) {
      if (bakes.length >= limit) break;
      final isFull = _freeSlots.isEmpty;
      final slot = _takeSlot(requested);
      if (slot == null) break;
      if (isFull) mappingChanged = true;
      final resident = _residents[page] = _Resident(slot);
      // Under finer pages that show already, there is nothing to fade from.
      if (page.level == layout.levelCount - 1 || _hasShownChild(page)) {
        resident.fade = 1;
        mappingChanged = true;
      } else {
        _fading.add(page);
      }
      bakes.add(_entry(page, resident));
    }
    for (final page in stale) {
      if (bakes.length >= limit) break;
      final resident = _residents[page]!..isStale = false;
      bakes.add(_entry(page, resident));
    }
    _requestedCount = requested.length;
    _pendingCount = missing.length + stale.length - bakes.length;
    return VirtualTexturePoolUpdate(
      bakes,
      mappingChanged: mappingChanged,
      faded: _advanceFades(fadeStep),
    );
  }

  // A page fades in from its parent, so it waits for the parent to be all the
  // way in. The more pages wait for one, the faster it goes.
  List<VirtualTexturePoolEntry> _advanceFades(double step) {
    if (_fading.isEmpty) return const [];
    final waiting = <VirtualTexturePage, int>{};
    for (final page in _fading) {
      var at = page;
      for (var below = 1; at.level < layout.levelCount - 1; below++) {
        at = at.parent;
        if (!_fading.contains(at) || (waiting[at] ?? 0) >= below) break;
        waiting[at] = below;
      }
    }
    final faded = <VirtualTexturePoolEntry>[];
    final coarseFirst = _fading.toList()
      ..sort((a, b) => b.level.compareTo(a.level));
    for (final page in coarseFirst) {
      if (_fading.contains(page.parent)) continue;
      final resident = _residents[page]!;
      resident.fade = math.min(
        resident.fade + step * (1 + (waiting[page] ?? 0)),
        1,
      );
      if (resident.fade == 1) _fading.remove(page);
      faded.add(_entry(page, resident));
    }
    return faded;
  }

  bool _hasShownChild(VirtualTexturePage page) {
    if (page.level == 0) return false;
    for (var i = 0; i < 4; i++) {
      final child = VirtualTexturePage(
        page.level - 1,
        page.x * 2 + (i & 1),
        page.y * 2 + (i >> 1),
      );
      if ((_residents[child]?.fade ?? 0) > 0) return true;
    }
    return false;
  }

  int? _takeSlot(Set<VirtualTexturePage> requested) {
    if (_freeSlots.isNotEmpty) return _freeSlots.removeLast();
    final oldest = _residents.keys.first;
    if (requested.contains(oldest)) return null;
    _fading.remove(oldest);
    return _residents.remove(oldest)!.slot;
  }

  VirtualTexturePoolEntry _entry(VirtualTexturePage page, _Resident resident) =>
      VirtualTexturePoolEntry(
        page,
        resident.slot % layout.poolColumns,
        resident.slot ~/ layout.poolColumns,
        fade: resident.fade,
      );
}

class _Resident {
  _Resident(this.slot);

  final int slot;
  bool isStale = false;
  double fade = 0;
}

/// What one pool update changed.
@internal
class VirtualTexturePoolUpdate {
  const VirtualTexturePoolUpdate(
    this.bakes, {
    required this.mappingChanged,
    required this.faded,
  });

  final List<VirtualTexturePoolEntry> bakes;

  /// Whether pages went, or came under finer ones, so the page table has to be
  /// redrawn.
  final bool mappingChanged;

  /// The pages that came or faded in further, coarse first. No finer page shows
  /// over them, so drawing them over the page table brings it up to date.
  final List<VirtualTexturePoolEntry> faded;
}
