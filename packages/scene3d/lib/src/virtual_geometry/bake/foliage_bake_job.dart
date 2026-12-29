import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/aggregate_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/foliage_options.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';

/// A foliage bake, packaged to cross an isolate boundary.
class FoliageBakeRequest {
  const FoliageBakeRequest({
    required this.positions,
    required this.indices,
    required this.options,
    required this.leafCoverage,
    required this.fallbackTriangles,
    this.normals,
    this.uvs,
    this.colors,
    this.leafOfTriangle,
    this.stemOfTriangle,
    this.exposureOfTriangle,
    this.placements,
    this.shades,
  });

  final Float32List positions;
  final Uint32List indices;
  final Float32List? normals;
  final Float32List? uvs;
  final Float32List? colors;
  final Uint32List? leafOfTriangle;
  final Uint8List? stemOfTriangle;

  /// For every triangle, placement by placement.
  final Float32List? exposureOfTriangle;

  /// Column-major 4x4 matrices, or null for foliage that is not placed.
  final Float32List? placements;
  final Float32List? shades;
  final FoliageOptions options;
  final double leafCoverage;
  final int fallbackTriangles;
}

/// What a foliage bake makes: every level, or with an [assembly] those that take
/// over from its part.
typedef FoliageBakeResult = ({
  ClusterMesh mesh,
  PackedClusterMesh packed,
  ClusterAssembly? assembly,
  PackedClusterMesh? packedPart,
  ClusterSubMesh fallback,
  double fallbackError,
});

/// The entry point of a foliage bake for `compute`.
FoliageBakeResult bakeFoliageJob(FoliageBakeRequest request) {
  final options = request.options;
  final placements = request.placements;
  final leaves = FoliageLeaves(
    positions: request.positions,
    normals:
        request.normals ?? _smoothNormals(request.positions, request.indices),
    indices: request.indices,
    uvs: request.uvs,
    colors: request.colors,
    leafOf:
        request.leafOfTriangle ??
        leavesOf(request.indices, request.positions.length ~/ 3),
    stemOf: request.stemOfTriangle,
  );
  final whole = placements == null
      ? leaves
      : leaves.placed(placements, request.shades!);
  final (:mesh, :partGroups) = bakeAggregateAssembly(
    positions: whole.positions,
    normals: whole.normals,
    indices: whole.indices,
    leafOfTriangle: whole.leafOf,
    partOfTriangle: whole.partOf,
    uvs: whole.uvs,
    colors: whole.colors,
    twigOfTriangle: whole.stemOf,
    exposureOfTriangle: request.exposureOfTriangle,
    maxGrowth: options.maxLeafGrowth,
    voxelFromGrowth: options.voxelFromGrowth,
    voxelSize: options.voxelSize,
    voxelsPerTriangle: options.voxelsPerTriangle,
    maxVoxelShare: options.maxVoxelShare,
    minExposure: options.minExposure,
    minVoxelCoverage: options.minVoxelCoverage,
    leafCoverage: request.leafCoverage,
    maxTrianglesPerCluster: options.trianglesPerCluster,
    maxClustersPerGroup: options.clustersPerGroup,
    simplifyRoot: placements != null,
    dropSource: placements != null,
  );
  final assembly = placements == null
      ? null
      : ClusterAssembly(
          part: bakeAggregateMesh(
            positions: leaves.positions,
            normals: leaves.normals,
            indices: leaves.indices,
            leafOfTriangle: leaves.leafOf,
            uvs: leaves.uvs,
            colors: leaves.colors,
            twigOfTriangle: leaves.stemOf,
            maxGrowth: options.maxLeafGrowth,
            leafCoverage: request.leafCoverage,
            maxTrianglesPerCluster: options.trianglesPerCluster,
            maxClustersPerGroup: options.clustersPerGroup,
            maxLevels: _partLevels,
            simplifyRoot: true,
            errorScale: options.partErrorScale,
          ),
          placements: placements,
          shades: request.shades!,
          partGroups: partGroups,
        );
  final fallback = whole.thinned(request.fallbackTriangles);
  return (
    mesh: mesh,
    packed: PackedClusterMesh.pack(mesh),
    assembly: assembly,
    packedPart: assembly == null ? null : PackedClusterMesh.pack(assembly.part),
    fallback: fallback,
    fallbackError: fallback.indices.length < whole.indices.length
        ? double.infinity
        : 0,
  );
}

/// Bakes foliage straight to the files of `VirtualGeometry.open`.
Map<String, Uint8List> bakeFoliagePages(
  FoliageBakeRequest request, {
  required int pageBytes,
}) {
  final baked = bakeFoliageJob(request);
  return encodeClusterPagesJob(
    ClusterPagesRequest(
      baked.mesh,
      pageBytes: pageBytes,
      fallbackError: baked.fallbackError,
      foliageFallback: baked.fallback,
      assembly: baked.assembly,
    ),
  );
}

// The far mesh takes over before a part needs more.
const int _partLevels = 5;

/// Numbers the pieces of a mesh whose triangles share vertices, by triangle.
Uint32List leavesOf(Uint32List indices, int vertexCount) {
  final parent = Uint32List(vertexCount);
  for (var v = 0; v < vertexCount; v++) {
    parent[v] = v;
  }
  int find(int v) {
    while (parent[v] != v) {
      v = parent[v] = parent[parent[v]];
    }
    return v;
  }

  for (var i = 0; i < indices.length; i += 3) {
    final a = find(indices[i]);
    parent[find(indices[i + 1])] = a;
    parent[find(indices[i + 2])] = a;
  }
  final numbers = <int, int>{};
  final out = Uint32List(indices.length ~/ 3);
  for (var t = 0; t < out.length; t++) {
    out[t] = numbers.putIfAbsent(find(indices[t * 3]), () => numbers.length);
  }
  return out;
}

Float32List _smoothNormals(Float32List p, Uint32List indices) {
  final out = Float32List(p.length);
  for (var i = 0; i < indices.length; i += 3) {
    final a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    final ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    final vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    // Its length is twice the area, which weighs the faces.
    final nx = uy * vz - uz * vy;
    final ny = uz * vx - ux * vz;
    final nz = ux * vy - uy * vx;
    for (final v in [a, b, c]) {
      out[v] += nx;
      out[v + 1] += ny;
      out[v + 2] += nz;
    }
  }
  for (var v = 0; v < out.length; v += 3) {
    _normalize(out, v);
  }
  return out;
}

void _normalize(Float32List n, int at) {
  final x = n[at], y = n[at + 1], z = n[at + 2];
  final length = math.sqrt(x * x + y * y + z * z);
  final scale = length > 1e-20 ? 1 / length : 0.0;
  n
    ..[at] = x * scale
    ..[at + 1] = y * scale
    ..[at + 2] = length > 1e-20 ? z * scale : 1;
}

/// Triangles that belong to leaves.
class FoliageLeaves {
  FoliageLeaves({
    required this.positions,
    required this.normals,
    required this.indices,
    required this.uvs,
    required this.colors,
    required this.leafOf,
    required this.stemOf,
    this.partOf,
  });

  final Float32List positions;
  final Float32List normals;
  final Uint32List indices;
  final Float32List? uvs;
  final Float32List? colors;

  /// Per triangle: its leaf, whether it is a stem, and its placement.
  final Uint32List leafOf;
  final Uint8List? stemOf;
  final Uint32List? partOf;

  /// These leaves once for each matrix of [placements], colored by [shades].
  FoliageLeaves placed(Float32List placements, Float32List shades) {
    final count = shades.length;
    final vertices = positions.length ~/ 3, triangles = indices.length ~/ 3;
    var leaves = 0;
    for (final leaf in leafOf) {
      leaves = math.max(leaves, leaf + 1);
    }
    final p = Float32List(positions.length * count);
    final n = Float32List(p.length);
    final c = Float32List(vertices * 4 * count);
    final uv = uvs == null ? null : Float32List(vertices * 2 * count);
    final index = Uint32List(indices.length * count);
    final leaf = Uint32List(triangles * count), part = Uint32List(leaf.length);
    final stem = stemOf == null ? null : Uint8List(leaf.length);
    for (var k = 0; k < count; k++) {
      final m = Float32List.sublistView(placements, k * 16, k * 16 + 16);
      final (:cofactors, :isMirrored) = _cofactors(m);
      for (var v = 0; v < vertices; v++) {
        final from = v * 3, to = (k * vertices + v) * 3;
        final x = positions[from];
        final y = positions[from + 1];
        final z = positions[from + 2];
        final nx = normals[from], ny = normals[from + 1];
        final nz = normals[from + 2];
        for (var r = 0; r < 3; r++) {
          p[to + r] = m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r];
          n[to + r] =
              cofactors[r] * nx + cofactors[3 + r] * ny + cofactors[6 + r] * nz;
        }
        _normalize(n, to);
        final color = (k * vertices + v) * 4;
        for (var channel = 0; channel < 4; channel++) {
          c[color + channel] =
              (colors?[v * 4 + channel] ?? 1) * (channel < 3 ? shades[k] : 1);
        }
      }
      uv?.setAll(k * vertices * 2, uvs!);
      final first = k * indices.length;
      for (var i = 0; i < indices.length; i += 3) {
        // A mirror turns the triangles around.
        final b = isMirrored ? 2 : 1;
        index
          ..[first + i] = k * vertices + indices[i]
          ..[first + i + b] = k * vertices + indices[i + 1]
          ..[first + i + 3 - b] = k * vertices + indices[i + 2];
      }
      for (var t = 0; t < triangles; t++) {
        leaf[k * triangles + t] = k * leaves + leafOf[t];
      }
      part.fillRange(k * triangles, (k + 1) * triangles, k);
      stem?.setAll(k * triangles, stemOf!);
    }
    return FoliageLeaves(
      positions: p,
      normals: n,
      indices: index,
      uvs: uv,
      colors: c,
      leafOf: leaf,
      stemOf: stem,
      partOf: part,
    );
  }

  // What turns normals, by columns, which is right for a stretched or mirrored
  // matrix too.
  static ({List<double> cofactors, bool isMirrored}) _cofactors(Float32List m) {
    List<double> cross(int a, int b) => [
      m[a + 1] * m[b + 2] - m[a + 2] * m[b + 1],
      m[a + 2] * m[b] - m[a] * m[b + 2],
      m[a] * m[b + 1] - m[a + 1] * m[b],
    ];
    final out = [...cross(4, 8), ...cross(8, 0), ...cross(0, 4)];
    final turned = m[0] * out[0] + m[1] * out[1] + m[2] * out[2];
    return (
      cofactors: turned < 0 ? [for (final v in out) -v] : out,
      isMirrored: turned < 0,
    );
  }

  /// About [maxTriangles] of these triangles as whole leaves, grown to cover as
  /// much as all of them.
  ClusterSubMesh thinned(int maxTriangles) {
    // The triangles of each leaf.
    final byLeaf = <int, List<int>>{};
    for (var t = 0; t < leafOf.length; t++) {
      (byLeaf[leafOf[t]] ??= []).add(t);
    }
    var kept = byLeaf.values.toList();
    var growth = 1.0;
    if (leafOf.length > maxTriangles) {
      final leaves = [
        for (final leaf in kept)
          if (stemOf == null || stemOf![leaf.first] == 0) leaf,
      ];
      if (leaves.isEmpty) leaves.addAll(kept);
      var total = 0;
      for (final leaf in leaves) {
        total += leaf.length;
      }
      final count = math.min(
        leaves.length,
        math.max(1, leaves.length * maxTriangles ~/ total),
      );
      // One from each stretch of the leaves, at random so that placements do
      // not all keep the same ones.
      final random = math.Random(1), stretch = leaves.length / count;
      kept = [
        for (var i = 0; i < count; i++)
          leaves[((i + random.nextDouble()) * stretch).floor().clamp(
            0,
            leaves.length - 1,
          )],
      ];
      // More growth would show as single large leaves.
      growth = math.min(math.sqrt(stretch), 3);
    }
    final p = <double>[], n = <double>[], uv = <double>[], c = <double>[];
    final index = <int>[];
    for (final leaf in kept) {
      final ids = <int, int>{};
      final first = p.length ~/ 3;
      for (final t in leaf) {
        for (var k = 0; k < 3; k++) {
          final v = indices[t * 3 + k];
          index.add(first + ids.putIfAbsent(v, () => ids.length));
        }
      }
      var x = 0.0, y = 0.0, z = 0.0;
      for (final v in ids.keys) {
        x += positions[v * 3] / ids.length;
        y += positions[v * 3 + 1] / ids.length;
        z += positions[v * 3 + 2] / ids.length;
      }
      for (final v in ids.keys) {
        p
          ..add(x + (positions[v * 3] - x) * growth)
          ..add(y + (positions[v * 3 + 1] - y) * growth)
          ..add(z + (positions[v * 3 + 2] - z) * growth);
        n.addAll(Float32List.sublistView(normals, v * 3, v * 3 + 3));
        if (uvs case final uvs?) {
          uv.addAll(Float32List.sublistView(uvs, v * 2, v * 2 + 2));
        }
        if (colors case final colors?) {
          c.addAll(Float32List.sublistView(colors, v * 4, v * 4 + 4));
        }
      }
    }
    return (
      positions: Float32List.fromList(p),
      normals: Float32List.fromList(n),
      uvs: uvs == null ? null : Float32List.fromList(uv),
      uvs1: null,
      colors: colors == null ? null : Float32List.fromList(c),
      tangents: null,
      indices: Int32List.fromList(index),
    );
  }
}
