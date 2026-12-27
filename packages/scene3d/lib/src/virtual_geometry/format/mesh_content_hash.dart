import 'dart:typed_data';

/// A hash of the geometry a bake was made from, for finding a stored bake
/// again.
///
/// It is an FNV-1a over the positions and indices in 30-bit arithmetic, which
/// gives the same number on every platform. It is not cryptographic.
int meshContentHash(
  Float32List positions,
  Uint32List indices, {
  int variant = 0,
}) {
  // The version makes an older bake a miss. [variant] tells apart bakes of the
  // same geometry made with other options.
  var h = 0x811c9dc5 ^ clusterBakeVersion ^ (variant * 0x9e3779b1 & 0x3fffffff);
  h = (h ^ (positions.length & 0x3fffffff)) * 0x01000193 & 0x3fffffff;
  h = (h ^ (indices.length & 0x3fffffff)) * 0x01000193 & 0x3fffffff;

  // Over the raw words rather than the doubles: a float read costs a
  // conversion each time, and the bit pattern is what has to match anyway.
  final words = Uint32List.sublistView(positions);
  for (var i = 0; i < words.length; i++) {
    h = (h ^ (words[i] & 0x3fffffff)) * 0x01000193 & 0x3fffffff;
  }
  for (var i = 0; i < indices.length; i++) {
    h = (h ^ (indices[i] & 0x3fffffff)) * 0x01000193 & 0x3fffffff;
  }
  return h;
}

/// Raise it whenever a bake of the same geometry comes out different.
const clusterBakeVersion = 25;
