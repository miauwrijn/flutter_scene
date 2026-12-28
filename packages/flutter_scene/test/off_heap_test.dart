import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/off_heap.dart';

void main() {
  test('a large list is copied whole, and the copy is its own', () {
    final floats = Float32List.fromList([
      for (var i = 0; i < 100000; i++) i / 7,
    ]);
    final kept = float32OffHeap(floats);
    expect(kept, isNot(same(floats)));
    expect(kept, floats);
    floats[5] = -1;
    expect(kept[5], isNot(-1));

    final words = Uint32List.fromList([
      for (var i = 0; i < 100000; i++) 0xffffffff - i,
    ]);
    expect(uint32OffHeap(words), words);
    final signed = Int32List.fromList([for (var i = 0; i < 100000; i++) -i]);
    expect(int32OffHeap(signed), signed);
  });

  test('bytes of any length can be viewed as wider elements', () {
    final bytes = Uint8List.fromList([
      for (var i = 0; i < 100002; i++) i & 0xff,
    ]);
    final kept = uint8OffHeap(bytes);
    expect(kept, bytes);
    expect(Uint16List.sublistView(kept)[1], Uint16List.sublistView(bytes)[1]);
    expect(kept.offsetInBytes % 4, 0);
  });

  test('a small list stays where it is', () {
    final small = Float32List(12);
    expect(float32OffHeap(small), same(small));
  });
}
