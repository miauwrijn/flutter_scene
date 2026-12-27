import 'dart:typed_data';

/// Vertex attributes carried per **corner**, and which welded vertices are
/// seams.
typedef WeldedAttributes = ({
  /// For each triangle the attributes of its three corners.
  Float32List cornerAttributes,

  /// One byte per welded vertex: 1 where the corners meeting at it do not
  /// agree on their attributes.
  Uint8List seamVertices,
});

/// Lifts a mesh's attributes, [size] floats per vertex, onto the welded
/// triangles, per corner, and finds the seams.
///
/// A seam vertex is locked for the whole bake. Simplifying across a seam would
/// drag one chart's texture, or one side's color, over the other's.
WeldedAttributes weldAttributesToCorners(
  Float32List source,
  int size,
  Uint32List sourceIndices,
  Uint32List keptTriangles,
  Uint32List weldedIndices,
  int weldedVertexCount, {
  int? comparedSize,
  double epsilon = 1e-4,
}) {
  final corners = Float32List(keptTriangles.length * 3 * size);
  for (var t = 0, at = 0; t < keptTriangles.length; t++) {
    for (var k = 0; k < 3; k++, at += size) {
      final from = sourceIndices[keptTriangles[t] * 3 + k] * size;
      if (from + size <= source.length) {
        corners.setRange(at, at + size, source, from);
      }
    }
  }
  return (
    cornerAttributes: corners,
    seamVertices: seamsOf(
      weldedIndices,
      corners,
      size,
      weldedVertexCount,
      comparedSize: comparedSize,
      epsilon: epsilon,
    ),
  );
}

/// The seams of a mesh that already has [size] attributes per corner. Only the
/// first [comparedSize] of them, or all, make a seam.
Uint8List seamsOf(
  Uint32List indices,
  Float32List cornerAttributes,
  int size,
  int vertexCount, {
  int? comparedSize,
  double epsilon = 1e-4,
}) {
  final seams = Uint8List(vertexCount);
  if (cornerAttributes.isEmpty) return seams;
  // The first corner seen at each vertex, which the others are held against.
  final seen = Int32List(vertexCount)..fillRange(0, vertexCount, -1);
  for (var corner = 0; corner < indices.length; corner++) {
    final v = indices[corner];
    final first = seen[v];
    if (first < 0) {
      seen[v] = corner;
      continue;
    }
    for (var i = 0; i < (comparedSize ?? size); i++) {
      final difference =
          cornerAttributes[first * size + i] -
          cornerAttributes[corner * size + i];
      if (difference.abs() > epsilon) {
        seams[v] = 1;
        break;
      }
    }
  }
  return seams;
}
