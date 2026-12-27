import 'dart:math' as math;
import 'dart:typed_data';

/// Shapes to bake, shared by the tests.

/// A mesh as the baker takes it: packed positions and indices.
typedef ClusterTestMesh = ({Float32List positions, Uint32List indices});

/// A shape that carries texture coordinates, for the bakes that have to keep
/// them: two floats per vertex, in the same order as [ClusterTestMesh.positions].
typedef ClusterTexturedMesh = ({
  Float32List positions,
  Float32List uvs,
  Uint32List indices,
});

/// An `n`x`n` quad grid in the XY plane (the world is Z-up), displaced in Z so
/// it has curvature to lose - a flat sheet simplifies to two triangles at zero
/// error and proves nothing about the error metric.
ClusterTestMesh grid(int n, {double amplitude = 0.2, double size = 10}) {
  final positions = Float32List(n * n * 3);
  for (var y = 0; y < n; y++) {
    for (var x = 0; x < n; x++) {
      final u = x / (n - 1), v = y / (n - 1);
      final at = (y * n + x) * 3;
      positions[at] = u * size;
      positions[at + 1] = v * size;
      positions[at + 2] =
          amplitude * math.sin(u * math.pi * 2) * math.cos(v * math.pi * 2);
    }
  }
  final indices = Uint32List((n - 1) * (n - 1) * 6);
  var at = 0;
  for (var y = 0; y < n - 1; y++) {
    for (var x = 0; x < n - 1; x++) {
      final a = y * n + x, b = a + 1, c = a + n, d = c + 1;
      indices[at++] = a;
      indices[at++] = b;
      indices[at++] = d;
      indices[at++] = a;
      indices[at++] = d;
      indices[at++] = c;
    }
  }
  return (positions: positions, indices: indices);
}

/// A closed, manifold icosphere - the shape with no boundary at all, so every
/// edge of it is a fair test of the collapse rules.
ClusterTestMesh icosphere(int subdivisions, {double radius = 1}) {
  final t = (1 + math.sqrt(5)) / 2;
  final verts = <List<double>>[
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], //
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  var faces = <List<int>>[
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], //
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  for (var s = 0; s < subdivisions; s++) {
    final midpoints = <String, int>{};
    final next = <List<int>>[];
    int middle(int a, int b) {
      final key = a < b ? '$a:$b' : '$b:$a';
      return midpoints.putIfAbsent(key, () {
        verts.add([
          (verts[a][0] + verts[b][0]) / 2,
          (verts[a][1] + verts[b][1]) / 2,
          (verts[a][2] + verts[b][2]) / 2,
        ]);
        return verts.length - 1;
      });
    }

    for (final f in faces) {
      final ab = middle(f[0], f[1]);
      final bc = middle(f[1], f[2]);
      final ca = middle(f[2], f[0]);
      next
        ..add([f[0], ab, ca])
        ..add([f[1], bc, ab])
        ..add([f[2], ca, bc])
        ..add([ab, bc, ca]);
    }
    faces = next;
  }

  final positions = Float32List(verts.length * 3);
  for (var v = 0; v < verts.length; v++) {
    final p = verts[v];
    final len = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    positions[v * 3] = p[0] / len * radius;
    positions[v * 3 + 1] = p[1] / len * radius;
    positions[v * 3 + 2] = p[2] / len * radius;
  }
  final indices = Uint32List(faces.length * 3);
  for (var f = 0; f < faces.length; f++) {
    indices[f * 3] = faces[f][0];
    indices[f * 3 + 1] = faces[f][1];
    indices[f * 3 + 2] = faces[f][2];
  }
  return (positions: positions, indices: indices);
}

/// The same mesh with every triangle given its own three vertices and a float
/// of drift on each - what an exporter hands us, and what welding has to put
/// back together.
ClusterTestMesh unweld(ClusterTestMesh mesh, {double drift = 1e-6}) {
  final count = mesh.indices.length;
  final positions = Float32List(count * 3);
  final indices = Uint32List(count);
  for (var i = 0; i < count; i++) {
    final v = mesh.indices[i];
    positions[i * 3] = mesh.positions[v * 3] + (i % 3 - 1) * drift;
    positions[i * 3 + 1] = mesh.positions[v * 3 + 1];
    positions[i * 3 + 2] = mesh.positions[v * 3 + 2];
    indices[i] = i;
  }
  return (positions: positions, indices: indices);
}

/// An `n`x`n` grid with a planar unwrap: `u` and `v` run 0..1 across it, so
/// every level of a bake can be checked against the mapping in closed form.
ClusterTexturedMesh texturedGrid(int n, {double size = 10, double height = 1}) {
  final flat = grid(n, amplitude: height, size: size);
  final uvs = Float32List(n * n * 2);
  for (var y = 0; y < n; y++) {
    for (var x = 0; x < n; x++) {
      uvs[(y * n + x) * 2] = x / (n - 1);
      uvs[(y * n + x) * 2 + 1] = y / (n - 1);
    }
  }
  return (positions: flat.positions, uvs: uvs, indices: flat.indices);
}

/// A latitude-longitude sphere, **with the seam a real unwrap has**: the
/// column where `u` wraps from 1 back to 0 is duplicated, so the two sides
/// share a position and not a texture coordinate.
///
/// That duplication is the case the bake has to survive. Welding puts the two
/// copies back together (or the topology has a slit in it), and the seam is
/// then a line of vertices that may never move - simplify across it and the
/// texture is dragged around the sphere.
ClusterTexturedMesh uvSphere(int segments, int rings, {double radius = 1}) {
  final positions = Float32List((segments + 1) * (rings + 1) * 3);
  final uvs = Float32List((segments + 1) * (rings + 1) * 2);
  for (var ring = 0; ring <= rings; ring++) {
    final v = ring / rings;
    final phi = v * math.pi;
    for (var segment = 0; segment <= segments; segment++) {
      final u = segment / segments;
      final theta = u * math.pi * 2;
      final at = (ring * (segments + 1) + segment);
      positions[at * 3] = radius * math.sin(phi) * math.cos(theta);
      positions[at * 3 + 1] = radius * math.sin(phi) * math.sin(theta);
      positions[at * 3 + 2] = radius * math.cos(phi);
      uvs[at * 2] = u;
      uvs[at * 2 + 1] = v;
    }
  }
  final indices = <int>[];
  for (var ring = 0; ring < rings; ring++) {
    for (var segment = 0; segment < segments; segment++) {
      final a = ring * (segments + 1) + segment;
      final b = a + 1;
      final c = a + segments + 1;
      final d = c + 1;
      if (ring != 0) {
        indices.addAll([a, c, b]);
      }
      if (ring != rings - 1) {
        indices.addAll([b, c, d]);
      }
    }
  }
  return (
    positions: positions,
    uvs: uvs,
    indices: Uint32List.fromList(indices),
  );
}

/// A closed plate [thickness] deep over a grid of [columns] by [rows] cells of
/// [cell] units. [height] displaces the sheet and [place] moves its points.
ClusterTestMesh plate(
  int columns,
  int rows, {
  required double cell,
  required double thickness,
  double Function(double x, double y)? height,
  (double, double) Function(double x, double y)? place,
}) {
  final positions = <double>[];
  final indices = <int>[];
  final side = (columns + 1) * (rows + 1);
  for (final depth in [0.0, thickness]) {
    for (var y = 0; y <= rows; y++) {
      for (var x = 0; x <= columns; x++) {
        final (px, py) =
            place?.call(x * cell, y * cell) ?? (x * cell, y * cell);
        positions.addAll([px, py, (height?.call(px, py) ?? 0) - depth]);
      }
    }
  }
  int at(int x, int y) => y * (columns + 1) + x;
  void rim(int a, int b) =>
      indices.addAll([a, a + side, b, b, a + side, b + side]);
  for (var y = 0; y < rows; y++) {
    for (var x = 0; x < columns; x++) {
      final a = at(x, y), b = at(x + 1, y);
      final c = at(x + 1, y + 1), d = at(x, y + 1);
      indices.addAll([a, b, c, a, c, d]);
      indices.addAll([a, c, b, a, d, c].map((i) => i + side));
      if (y == 0) rim(a, b);
      if (x == columns - 1) rim(b, c);
      if (y == rows - 1) rim(c, d);
      if (x == 0) rim(d, a);
    }
  }
  return (
    positions: Float32List.fromList(positions),
    indices: Uint32List.fromList(indices),
  );
}
