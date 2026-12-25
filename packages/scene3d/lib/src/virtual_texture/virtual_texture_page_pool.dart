import 'dart:collection';
import 'dart:math' as math;

import 'package:scene_core/src/base/foundation.dart';

import 'package:scene3d/src/virtual_texture/virtual_texture_layout.dart';

/// A page and its slot in the pool.
/// {@category Rendering}
@immutable
class VirtualTexturePoolEntry {
  const VirtualTexturePoolEntry(this.page, this.column, this.row);

  final VirtualTexturePage page;
  final int column;
  final int row;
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

  /// The pages in the pool.
  Iterable<VirtualTexturePoolEntry> get entries =>
      _residents.entries.map((e) => _entry(e.key, e.value.slot));

  int get residentCount => _residents.length;

  /// How many pages the last update asked for.
  int get requestedCount => _requestedCount;
  int _requestedCount = 0;

  /// How many of those still wait to be baked, missing or out of date.
  int get pendingCount => _pendingCount;
  int _pendingCount = 0;

  /// Whether the page over the whole area is in, so there is something to read
  /// everywhere.
  bool get isReady =>
      _residents.containsKey(VirtualTexturePage(layout.levelCount - 1, 0, 0));

  bool isResident(VirtualTexturePage page) => _residents.containsKey(page);

  /// Forgets every page.
  @internal
  void reset() {
    _residents.clear();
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
  @internal
  VirtualTexturePoolUpdate update(
    Set<VirtualTexturePage> requested, {
    required int budget,
  }) {
    final missing = <VirtualTexturePage>[];
    final stale = <VirtualTexturePage>[];
    for (final page in requested) {
      // Taken out and put back, so it moves to the recently used end.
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
      final slot = _takeSlot(requested);
      if (slot == null) break;
      _residents[page] = _Resident(slot);
      bakes.add(_entry(page, slot));
      mappingChanged = true;
    }
    for (final page in stale) {
      if (bakes.length >= limit) break;
      final resident = _residents[page]!..isStale = false;
      bakes.add(_entry(page, resident.slot));
    }
    _requestedCount = requested.length;
    _pendingCount = missing.length + stale.length - bakes.length;
    return VirtualTexturePoolUpdate(bakes, mappingChanged: mappingChanged);
  }

  int? _takeSlot(Set<VirtualTexturePage> requested) {
    if (_freeSlots.isNotEmpty) return _freeSlots.removeLast();
    final oldest = _residents.keys.first;
    if (requested.contains(oldest)) return null;
    return _residents.remove(oldest)!.slot;
  }

  VirtualTexturePoolEntry _entry(VirtualTexturePage page, int slot) =>
      VirtualTexturePoolEntry(
        page,
        slot % layout.poolColumns,
        slot ~/ layout.poolColumns,
      );
}

class _Resident {
  _Resident(this.slot);

  final int slot;
  bool isStale = false;
}

/// What one pool update changed.
@internal
class VirtualTexturePoolUpdate {
  const VirtualTexturePoolUpdate(this.bakes, {required this.mappingChanged});

  final List<VirtualTexturePoolEntry> bakes;

  /// Whether pages came or went, so the page table has to be redrawn.
  final bool mappingChanged;
}
