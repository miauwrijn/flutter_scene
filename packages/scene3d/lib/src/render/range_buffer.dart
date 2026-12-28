import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/gpu/frame_traffic.dart';
import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

/// The free ranges of a sequence that grows at its end.
class RangeAllocator {
  // In order, none empty, no two touching.
  final List<({int start, int end})> _free = [];
  int _length = 0;

  /// The end of the last range ever taken.
  int get length => _length;

  /// Takes [count] in a row and returns the first, growing when no free range
  /// has room.
  int take(int count) {
    assert(count > 0);
    for (var i = 0; i < _free.length; i++) {
      final (:start, :end) = _free[i];
      if (end - start < count) continue;
      if (end - start == count) {
        _free.removeAt(i);
      } else {
        _free[i] = (start: start + count, end: end);
      }
      return start;
    }
    final start = _length;
    _length += count;
    return start;
  }

  /// Frees the [count] from [start] on.
  void give(int start, int count) {
    var end = start + count;
    var at = 0;
    while (at < _free.length && _free[at].start < start) {
      at++;
    }
    if (at < _free.length && _free[at].start == end) {
      end = _free.removeAt(at).end;
    }
    if (at > 0 && _free[at - 1].end == start) {
      start = _free.removeAt(--at).start;
    }
    _free.insert(at, (start: start, end: end));
  }
}

/// A storage buffer of records that come and go in blocks.
///
/// A block keeps its place for as long as it is in, so adding one uploads that
/// block alone. Growing uploads all of them again, from the lists they were
/// added as.
class RangeBuffer {
  RangeBuffer(this.recordBytes);

  /// The bytes of a record.
  final int recordBytes;

  // Frames that may still read a block after it was removed.
  static const int _framesInFlight = 3;

  final RangeAllocator _ranges = RangeAllocator();
  final Map<int, TypedData> _blocks = {};
  final List<({int frame, int start, int count})> _removed = [];
  gpu.DeviceBuffer? _buffer;
  int _capacity = 0;
  int _frame = 0;

  /// The bytes uploaded so far, for tests.
  @visibleForTesting
  int uploadedBytes = 0;

  /// Holds every block, and at least one record.
  gpu.DeviceBuffer get buffer => _buffer ?? _grow(1);

  /// Starts a frame, which frees what no earlier one reads any more.
  void beginFrame() {
    _frame++;
    _removed.removeWhere((block) {
      if (_frame - block.frame < _framesInFlight) return false;
      _ranges.give(block.start, block.count);
      return true;
    });
  }

  /// Uploads [records] and returns the index of the first. They must not change
  /// while they are in.
  int add(TypedData records) {
    final start = _ranges.take(_countOf(records));
    _blocks[start] = records;
    if (_ranges.length > _capacity) {
      _grow(_ranges.length);
    } else {
      _write(start, records);
    }
    return start;
  }

  /// Removes the block that [add] put at [start].
  void remove(int start) => _removed.add((
    frame: _frame,
    start: start,
    count: _countOf(_blocks.remove(start)!),
  ));

  int _countOf(TypedData records) =>
      math.max(1, records.lengthInBytes ~/ recordBytes);

  gpu.DeviceBuffer _grow(int needed) {
    _capacity = math.max(needed, _capacity + _capacity ~/ 2);
    final buffer = _buffer = gpu.gpuContext.createDeviceBuffer(
      gpu.StorageMode.hostVisible,
      _capacity * recordBytes,
    );
    if (_blocks.isEmpty) _write(0, Uint8List(recordBytes));
    _blocks.forEach(_write);
    return buffer;
  }

  void _write(int start, TypedData records) {
    if (records.lengthInBytes == 0) return;
    _buffer!.overwrite(
      ByteData.sublistView(records),
      destinationOffsetInBytes: start * recordBytes,
    );
    uploadedBytes += records.lengthInBytes;
    debugCountTraffic(
      'upload range, $recordBytes B a record',
      records.lengthInBytes,
    );
  }
}
