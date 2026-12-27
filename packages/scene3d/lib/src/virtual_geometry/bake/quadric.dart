import 'dart:typed_data';

/// Garland-Heckbert error quadrics, ten doubles per vertex in one flat array.
///
/// A quadric is the symmetric 4x4 matrix that sums squared distances to a set
/// of planes, stored as `a00 a01 a02 a03 a11 a12 a13 a22 a23 a33`. The
/// differences that decide a collapse are far smaller than the terms, so floats
/// would lose them.
abstract final class Quadrics {
  /// Ten doubles per vertex.
  static const stride = 10;

  static Float64List forVertices(int vertexCount) =>
      Float64List(vertexCount * stride);

  /// Adds the plane `n*x + d = 0`, weighted by [weight] (the face area).
  static void addPlane(
    Float64List q,
    int vertex,
    double nx,
    double ny,
    double nz,
    double d,
    double weight,
  ) {
    final at = vertex * stride;
    q[at] += weight * nx * nx;
    q[at + 1] += weight * nx * ny;
    q[at + 2] += weight * nx * nz;
    q[at + 3] += weight * nx * d;
    q[at + 4] += weight * ny * ny;
    q[at + 5] += weight * ny * nz;
    q[at + 6] += weight * ny * d;
    q[at + 7] += weight * nz * nz;
    q[at + 8] += weight * nz * d;
    q[at + 9] += weight * d * d;
  }

  /// `into += from`, the merge a contraction performs.
  static void add(Float64List q, int into, int from) {
    final a = into * stride;
    final b = from * stride;
    for (var i = 0; i < stride; i++) {
      q[a + i] += q[b + i];
    }
  }

  /// The squared distance from a point to the planes [vertex] accumulated.
  /// Clamped at zero, since rounding can take it just below.
  static double error(Float64List q, int vertex, double x, double y, double z) {
    final at = vertex * stride;
    final v =
        q[at] * x * x +
        2 * q[at + 1] * x * y +
        2 * q[at + 2] * x * z +
        2 * q[at + 3] * x +
        q[at + 4] * y * y +
        2 * q[at + 5] * y * z +
        2 * q[at + 6] * y +
        q[at + 7] * z * z +
        2 * q[at + 8] * z +
        q[at + 9];
    return v > 0 ? v : 0;
  }

  /// The position with the least [error] for the quadric of [vertex], written
  /// into [out]. False when the matrix is too close to singular, as it is on a
  /// flat region or a straight crease.
  static bool solve(Float64List q, int vertex, Float64List out) {
    final at = vertex * stride;
    final a00 = q[at], a01 = q[at + 1], a02 = q[at + 2];
    final a11 = q[at + 4], a12 = q[at + 5], a22 = q[at + 7];
    final c0 = a11 * a22 - a12 * a12;
    final c1 = a02 * a12 - a01 * a22;
    final c2 = a01 * a12 - a02 * a11;
    final det = a00 * c0 + a01 * c1 + a02 * c2;
    // Scaled against the matrix's own size, so units do not matter.
    final scale = a00.abs() + a11.abs() + a22.abs();
    if (det.abs() < 1e-12 * scale * scale * scale || scale == 0) return false;
    final b0 = -q[at + 3], b1 = -q[at + 6], b2 = -q[at + 8];
    final inv = 1 / det;
    out[0] = inv * (c0 * b0 + c1 * b1 + c2 * b2);
    out[1] =
        inv *
        (c1 * b0 + (a00 * a22 - a02 * a02) * b1 + (a02 * a01 - a00 * a12) * b2);
    out[2] =
        inv *
        (c2 * b0 + (a02 * a01 - a00 * a12) * b1 + (a00 * a11 - a01 * a01) * b2);
    return true;
  }
}
