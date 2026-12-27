import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/range_buffer.dart';

void main() {
  test('grows at the end and fills freed ranges first', () {
    final ranges = RangeAllocator();
    expect(ranges.take(4), 0);
    expect(ranges.take(2), 4);
    expect(ranges.take(3), 6);
    ranges.give(4, 2);
    expect(ranges.take(3), 9, reason: 'two free ones have no room for three');
    expect(ranges.take(1), 4);
    expect(ranges.take(1), 5);
    expect(ranges.length, 12);
  });

  test('joins freed neighbours, in any order', () {
    for (final order in const [
      [0, 1, 2],
      [2, 1, 0],
      [0, 2, 1],
      [1, 0, 2],
    ]) {
      final ranges = RangeAllocator()..take(9);
      for (final i in order) {
        ranges.give(i * 3, 3);
      }
      expect(ranges.take(9), 0, reason: '$order');
      expect(ranges.length, 9);
    }
  });
}
