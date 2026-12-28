import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

// A list above 256 KB has pages of its own in the heap, and every young
// collection visits each of those. A few thousand of them made it seven times
// as slow. Smaller ones cost less, but not nothing.
const int _leastBytes = 64 << 10;

/// A copy of [list] outside the Dart heap when it is large, else [list] itself.
///
/// For lists that are kept for long. The copy is freed when it is collected, or
/// when the isolate that made it ends, so make it on the isolate that keeps it
/// and never return it from another one.
Float32List float32OffHeap(Float32List list) {
  if (list.lengthInBytes < _leastBytes) return list;
  final memory = malloc<Float>(list.length);
  return memory.asTypedList(list.length, finalizer: malloc.nativeFree)
    ..setAll(0, list);
}

/// As [float32OffHeap].
Uint32List uint32OffHeap(Uint32List list) {
  if (list.lengthInBytes < _leastBytes) return list;
  final memory = malloc<Uint32>(list.length);
  return memory.asTypedList(list.length, finalizer: malloc.nativeFree)
    ..setAll(0, list);
}

/// As [float32OffHeap].
Int32List int32OffHeap(Int32List list) {
  if (list.lengthInBytes < _leastBytes) return list;
  final memory = malloc<Int32>(list.length);
  return memory.asTypedList(list.length, finalizer: malloc.nativeFree)
    ..setAll(0, list);
}

/// As [float32OffHeap].
Uint8List uint8OffHeap(Uint8List list) {
  if (list.lengthInBytes < _leastBytes) return list;
  // Aligned for a view of wider elements.
  final memory = malloc<Uint32>((list.length + 3) ~/ 4).cast<Uint8>();
  return memory.asTypedList(list.length, finalizer: malloc.nativeFree)
    ..setAll(0, list);
}
