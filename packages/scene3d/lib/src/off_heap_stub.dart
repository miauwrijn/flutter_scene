import 'dart:typed_data';

/// [list] itself on the web, whose collector does not visit it either way.
Float32List float32OffHeap(Float32List list) => list;

/// As [float32OffHeap].
Uint32List uint32OffHeap(Uint32List list) => list;

/// As [float32OffHeap].
Int32List int32OffHeap(Int32List list) => list;

/// As [float32OffHeap].
Uint8List uint8OffHeap(Uint8List list) => list;
