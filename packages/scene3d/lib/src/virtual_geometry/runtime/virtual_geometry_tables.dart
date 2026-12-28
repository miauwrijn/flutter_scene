import 'dart:math' as math;
import 'dart:typed_data';

import 'package:collection/collection.dart' show lowerBound;
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';
import 'package:scene3d/src/virtual_geometry/format/voxel_bricks.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_tree.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';

/// What the rasterizer has to know about a material.
class VirtualGeometryMaterial {
  const VirtualGeometryMaterial({
    this.mask = -1,
    this.doubleSided = false,
    this.sway,
    this.heightMap = -1,
  });

  /// The mask that cuts out the surface, from [VirtualGeometryTables.addMask],
  /// or -1 for none.
  final int mask;

  /// Whether clusters that face away from the camera are still drawn.
  final bool doubleSided;

  /// The height map that moves the surface, from
  /// [VirtualGeometryTables.addHeightMap], or -1 for none.
  final int heightMap;

  /// What `SurfaceSway.pack` wrote, or null when the surface keeps still.
  final Float32List? sway;
}

/// Center (x, y, z) and radius.
typedef ClusterSphere = (double, double, double, double);

/// The tables of virtual geometry, packed as the compute shaders read them.
///
/// A texel is four floats. Counts and small ids are stored as exact floats,
/// larger ones as [packIndex] bits. A dash marks an unused value.
///
/// | table      | texels | layout |
/// |------------|-------:|--------|
/// | meshes     | 7 | (first cluster, clusters, first vertex, first triangle), (material, finest error, levels, tree root), bounding sphere, (position origin, step), (uv origin, uv step), the same for the second uv, (first second uv, 1 if there are any, step of the voxel sizes, first joints) |
/// | clusters   | 7 | bounding sphere, own error sphere, parent error sphere, (own error, parent error, first triangle, triangles), normal cone (axis, sine) or bricks, spheres of the triangle groups (2) |
/// | instances  | 5 | three rows of the transform, (kind, mesh or assembly, reach, 1 + first joint or 0), (tint, -) |
/// | assemblies | 2 | (part mesh, far mesh, first placement, placements), (part radius, tree root, -, -) |
/// | placements | 6 | three rows of the transform, (shade, -, -, -), group sphere, (group error or 0 to hide it, page or 0, group error, -) |
/// | nodes      | 4 | bounding sphere, error sphere, (largest error, first, count, 1 for a leaf), (first item, items, levels, -) |
/// | items      | 1/4 | the cluster or placement ids under the leaf nodes |
/// | cluster pages | 1/2 | (the cluster's page, the page of the finer clusters it stands for), 0 for none |
///
/// [vertices] takes five words each: the position in 3 times 21 bits on the
/// mesh's grid, the normal in 24 bits, the color in 24, alpha in 16, and u and v
/// in 16 each over the mesh's range. [triangles] takes two: its lowest vertex,
/// and how far above it the other two are in 14 bits each. Vertices are written
/// in the order triangles use them, and again when one is out of reach.
///
/// A voxel has one vertex. The second word of its two triangles has the top bit
/// set, half its size in 16 bits, and the corners of its square that they span
/// (see [voxelCornerOf]).
///
/// An assembly is a part placed many times, plus one far mesh that stands for
/// all of them. A part is drawn where its group's error is too large for the
/// screen, and the far mesh's clusters elsewhere.
///
/// Every mesh has a tree over its clusters and every assembly one over its
/// placements. A node that is off screen, hidden, or has a small enough largest
/// error is not opened, since every item under it would fail the same test.
///
/// Spheres are (x, y, z, radius) in local units, and [infiniteError] is the
/// parent error of a root.
class VirtualGeometryTables {
  static const int meshTexels = 7;
  static const int clusterTexels = 7;

  /// Triangles a group of a cluster, and the groups a cluster has room for:
  /// what the depth pass culls by (virtualGeometry_raster_depth.comp).
  static const int groupTriangles = 16, clusterGroups = 8;

  /// The sphere round triangles [first] .. [first] + [count] of [mesh], packed
  /// from its cluster's own [bounds] ([packSphere]).
  static double packGroup(
    ClusterMesh mesh,
    int first,
    int count,
    ClusterSphere bounds,
  ) {
    final p = mesh.positions, out = _groupPoints;
    var n = 0;
    for (var i = first * 3; i < (first + count) * 3; i++) {
      final v = mesh.indices[i] * 3;
      out[n++] = p[v];
      out[n++] = p[v + 1];
      out[n++] = p[v + 2];
    }
    return packSphere(out, n, bounds);
  }

  /// A group's points while it is packed: a brick's eight corners each.
  static final Float64List _groupPoints = Float64List(groupTriangles * 8 * 3);

  /// As [packGroup], round bricks [first] .. [first] + [count].
  static double packBrickGroup(
    VoxelBricks bricks,
    int first,
    int count,
    ClusterSphere bounds,
  ) {
    final o = bricks.origin, out = _groupPoints;
    var n = 0;
    for (var b = first; b < first + count; b++) {
      final side = 4 * o[b * 4 + 3];
      for (var corner = 0; corner < 8; corner++) {
        for (var k = 0; k < 3; k++) {
          out[n++] = o[b * 4 + k] + ((corner >> k) & 1) * side;
        }
      }
    }
    return packSphere(out, n, bounds);
  }

  /// A sphere around the first [length] numbers of [points], x, y, z each,
  /// packed relative to [bounds] as `GroupSphere` in
  /// virtual_geometry_common.glsl reads it: center and radius in six bits each.
  /// Never smaller than the points, and -1 when no code holds them.
  static double packSphere(
    Float64List points,
    int length,
    ClusterSphere bounds,
  ) {
    final center = [bounds.$1, bounds.$2, bounds.$3], r = bounds.$4;
    if (r <= 0 || length == 0) return -1;
    var packed = 0;
    for (var k = 0; k < 3; k++) {
      var lo = double.infinity, hi = double.negativeInfinity;
      for (var i = k; i < length; i += 3) {
        lo = math.min(lo, points[i]);
        hi = math.max(hi, points[i]);
      }
      final q = ((((lo + hi) / 2 - center[k]) / r + 1) * 31.5).round().clamp(
        0,
        63,
      );
      packed |= q << (6 * k);
      center[k] += (q / 31.5 - 1) * r;
    }
    var far = 0.0;
    for (var i = 0; i < length; i += 3) {
      final dx = points[i] - center[0], dy = points[i + 1] - center[1];
      final dz = points[i + 2] - center[2];
      far = math.max(far, dx * dx + dy * dy + dz * dz);
    }
    // (A step over: the vertices' own grid rounds them a little.)
    final radius = (math.sqrt(far) / r * 62).ceil() + 1;
    return radius > 63 ? -1 : (packed | radius << 18).toDouble();
  }

  static const int vertexWords = 5;
  static const int triangleWords = 2;

  /// The furthest a triangle's corners lie apart in the vertex table.
  static const int cornerReach = (1 << 14) - 1;

  /// Whether triangle [t] is half of a voxel's square.
  bool isVoxel(int t) => _triangles[t * triangleWords + 1] >> 31 != 0;

  /// Whether a mesh ever had tangents or a second texture channel, which the
  /// surface of a pixel then has room for.
  bool hasSurfaceDetail = false;

  /// Corner [k]'s vertex, of a triangle's two words.
  static int cornerVertex(int a, int b, int k) {
    if (b >> 31 != 0) return a;
    return switch ((k - ((b >> 28) & 3) + 3) % 3) {
      0 => a,
      1 => a + (b & cornerReach),
      _ => a + ((b >> 14) & cornerReach),
    };
  }

  /// The places a brick takes in the triangle table (two texels).
  static const int brickTriangles = 4;
  static const int brickWords = brickTriangles * triangleWords;

  /// An index as the float a table holds: its bits plus 2^23, which sets an
  /// exponent bit so that a GPU does not flush it as a denormal. A float's
  /// value counts exactly only to 2^24. `VirtualGeometryIndex` reads it back.
  static const int indexBias = 0x00800000;

  /// The float whose bits name vertex [id] (see [indexBias]).
  static double packIndex(int id) {
    _packBits[0] = id + indexBias;
    return _packFloat[0];
  }

  /// The vertex id a triangle texel's float names (see [packIndex]).
  static int unpackIndex(double f) {
    _packFloat[0] = f;
    return _packBits[0] - indexBias;
  }

  /// The bits of [f] as a 32-bit float.
  static int bitsOf(double f) {
    _packFloat[0] = f;
    return _packBits[0];
  }

  static final Uint32List _packBits = Uint32List(1);
  static final Float32List _packFloat = _packBits.buffer.asFloat32List();
  static const int instanceTexels = 5;
  static const int assemblyTexels = 2;
  static const int placementTexels = 6;
  static const int nodeTexels = 4;
  static const int nodeWidth = 8;

  /// Texels a material takes in [materialTable].
  static const int materialTexels = 4;

  /// The mask of each material, whether it shows both sides, its height map, and
  /// how it sways.
  Float32List get materialTable {
    final out = Float32List(materials.length * materialTexels * 4);
    for (var m = 0; m < materials.length; m++) {
      final o = m * materialTexels * 4;
      out[o] = materials[m].mask.toDouble();
      out[o + 1] = materials[m].doubleSided ? 1 : 0;
      final heightMap = materials[m].heightMap;
      if (heightMap >= 0) {
        out[o + 2] = 1.0 + _maskTexels + _heightMaps[heightMap].first;
      }
      final sway = materials[m].sway;
      if (sway != null) out.setAll(o + 4, sway);
    }
    return out;
  }

  /// The texture masks ([addMask]): each one's side, bits (row-major, y
  /// down the image as stored) and uv scale.
  final List<(int, Uint8List, double)> _masks = [];

  /// Bumped by every [addMask]: the GPU re-uploads [maskTable].
  int maskVersion = 0;

  /// Adds a cutout from the alpha of [rgba], four bytes a pixel with the top
  /// row first, and returns its id for [VirtualGeometryMaterial.mask].
  ///
  /// A bit is set where the mean alpha under it reaches [cutoff]. [side] is a
  /// power of two up to 512. Texture coordinates are multiplied by [uvScale].
  int addMask(
    Uint8List rgba,
    int width,
    int height, {
    int side = 256,
    double cutoff = 0.5,
    double uvScale = 1,
  }) {
    assert(side > 0 && side <= 512 && (side & (side - 1)) == 0);
    assert(rgba.length >= width * height * 4);
    final bits = Uint8List(side * side);
    for (var y = 0; y < side; y++) {
      final y0 = y * height ~/ side;
      final y1 = math.max(y0 + 1, (y + 1) * height ~/ side);
      for (var x = 0; x < side; x++) {
        final x0 = x * width ~/ side;
        final x1 = math.max(x0 + 1, (x + 1) * width ~/ side);
        var sum = 0, n = 0;
        for (var yy = y0; yy < y1 && yy < height; yy++) {
          for (var xx = x0; xx < x1 && xx < width; xx++) {
            sum += rgba[(yy * width + xx) * 4 + 3];
            n++;
          }
        }
        bits[y * side + x] = n > 0 && sum >= cutoff * 255 * n ? 1 : 0;
      }
    }
    _masks.add((side, bits, uvScale));
    maskVersion++;
    return _masks.length - 1;
  }

  // The height maps, and where the header of each lies after the masks. Those
  // with the same heights share them.
  final List<({int first, Float32List header})> _heightMaps = [];
  final Map<SurfaceDisplacement, int> _firstHeights = Map.identity();
  final _Floats _heights = _Floats();

  /// Adds a map that moves the surface of a mesh whose texture coordinates pass
  /// [pixelsPerUnit] of its pixels in a local unit, and returns its id for
  /// [VirtualGeometryMaterial.heightMap].
  int addHeightMap(SurfaceDisplacement map, double pixelsPerUnit) {
    var levels = 1;
    while (math.max(map.width, map.height) >> levels > 0) {
      levels++;
    }
    final heights = _firstHeights[map] ??= _addHeights(map, levels);
    final (low, span) = _rangeOf(map);
    final first = _heights.length ~/ 4;
    // Heights are stored from the lowest of the map to the highest.
    final header = Float32List.fromList([
      heights.toDouble(), map.width.toDouble(), map.height.toDouble(), //
      levels.toDouble(),
      map.scale * span, (map.middle - low) / span, map.repeat, pixelsPerUnit,
    ]);
    header.forEach(_heights.add);
    _heightMaps.add((first: first, header: header));
    maskVersion++;
    return _heightMaps.length - 1;
  }

  static (double, double) _rangeOf(SurfaceDisplacement map) {
    var low = double.infinity, high = double.negativeInfinity;
    for (final height in map.heights) {
      low = math.min(low, height);
      high = math.max(high, height);
    }
    return (low, high > low ? high - low : 1);
  }

  // Four heights of 16 bits to a texel, level by level. Each is half the size of
  // the one before and holds the means of its pixels.
  int _addHeights(SurfaceDisplacement map, int levels) {
    final first = _heights.length ~/ 4;
    final (low, span) = _rangeOf(map);
    var width = map.width, height = map.height;
    var level = Float32List.fromList([
      for (final value in map.heights) (value - low) / span,
    ]);
    for (var l = 0; l < levels; l++) {
      for (final value in level) {
        _heights.add((value * 65535).roundToDouble());
      }
      while (_heights.length % 4 != 0) {
        _heights.add(0);
      }
      final w = math.max(width >> 1, 1), h = math.max(height >> 1, 1);
      final next = Float32List(w * h);
      for (var y = 0; y < h; y++) {
        final y0 = y * height ~/ h, y1 = (y + 1) * height ~/ h;
        for (var x = 0; x < w; x++) {
          final x0 = x * width ~/ w, x1 = (x + 1) * width ~/ w;
          var sum = 0.0;
          for (var yy = y0; yy < y1; yy++) {
            for (var xx = x0; xx < x1; xx++) {
              sum += level[yy * width + xx];
            }
          }
          next[y * w + x] = sum / ((y1 - y0) * (x1 - x0));
        }
      }
      level = next;
      width = w;
      height = h;
    }
    return first;
  }

  /// Whether mask [mask] is set at (u, v), repeating, as the shaders read it.
  bool maskAt(int mask, double u, double v) {
    if (mask < 0 || mask >= _masks.length) return true;
    final (side, bits, scale) = _masks[mask];
    u *= scale;
    v *= scale;
    final x = ((u - u.floorToDouble()) * side).floor().clamp(0, side - 1);
    final y = ((v - v.floorToDouble()) * side).floor().clamp(0, side - 1);
    return bits[y * side + x] != 0;
  }

  // The texels of the masks themselves, before the height maps.
  int get _maskTexels => _masks.fold(
    math.max(1, _masks.length),
    (texels, mask) => texels + (mask.$1 * mask.$1 + 63) ~/ 64,
  );

  /// The masks as the shaders read them: a header texel a mask (offset in
  /// texels, side, uv scale, 0), then each mask's bits row by row, 16 to a float,
  /// 64 to a texel. The height maps follow, each with a header (first texel,
  /// width, height, levels), (scale, middle, repeat, pixels a unit). Never empty.
  Float32List get maskTable {
    if (_maskTable case final table? when _maskTableVersion == maskVersion) {
      return table;
    }
    _maskTableVersion = maskVersion;
    return _maskTable = _packMasks();
  }

  Float32List? _maskTable;
  int _maskTableVersion = -1;

  Float32List _packMasks() {
    var texels = math.max(1, _masks.length);
    final offsets = <int>[];
    for (final (side, _, _) in _masks) {
      offsets.add(texels);
      texels += (side * side + 63) ~/ 64;
    }
    final out = Float32List(texels * 4 + _heights.length)
      ..setAll(texels * 4, _heights.view);
    for (final (:first, :header) in _heightMaps) {
      out[(texels + first) * 4] = texels + header[0];
    }
    for (var m = 0; m < _masks.length; m++) {
      final (side, bits, scale) = _masks[m];
      out
        ..[m * 4] = offsets[m].toDouble()
        ..[m * 4 + 1] = side.toDouble()
        ..[m * 4 + 2] = scale;
      for (var b = 0; b < bits.length; b += 16) {
        var word = 0;
        for (var k = 0; k < 16 && b + k < bits.length; k++) {
          if (bits[b + k] != 0) word |= 1 << k;
        }
        out[offsets[m] * 4 + b ~/ 16] = word.toDouble();
      }
    }
    return out;
  }

  /// A root's parent error.
  static const double infiniteError = 1e30;

  /// Instance kinds; [kindDead]: a row whose block is gone, drawn by nothing.
  static const int kindMesh = 0, kindAssembly = 1, kindDead = -1;

  final List<VirtualGeometryMaterial> materials = [
    const VirtualGeometryMaterial(),
  ];

  final _Floats _meshes = _Floats(), _clusters = _Floats();
  final _Floats _clusterPages = _Floats();
  final _Words _vertices = _Words(), _triangles = _Words();
  final _Floats _instances = _Floats(), _assemblies = _Floats();
  final _Floats _placements = _Floats();
  final _Floats _nodes = _Floats(), _items = _Floats();
  int _nodeCount = 0;

  int _meshCount = 0, _clusterCount = 0, _vertexCount = 0, _triangleCount = 0;
  int _instanceCount = 0, _assemblyCount = 0, _placementCount = 0;

  int get meshCount => _meshCount;
  int get clusterCount => _clusterCount;
  int get vertexCount => _vertexCount;
  int get triangleCount => _triangleCount;
  int get instanceCount => _instanceCount;
  int get assemblyCount => _assemblyCount;
  int get placementCount => _placementCount;

  Float32List get meshes => _meshes.view;
  Float32List get clusters => _clusters.view;

  /// For each cluster the page it is in and the page of the finer clusters it
  /// stands for, counted over all streamed meshes from 1, or 0.
  Float32List get clusterPages => _padded(_clusterPages);
  Uint32List get vertices => _vertices.view;
  Uint32List get triangles => _triangles.view;
  Float32List get instances => _instances.view;
  Float32List get assemblies => _assemblies.view;
  Float32List get placements => _placements.view;
  Float32List get nodes => _nodes.view;

  /// The item ids of the leaf nodes, padded to whole texels.
  Float32List get items => _padded(_items);

  static Float32List _padded(_Floats list) {
    while (list.length % 4 != 0) {
      list.add(0);
    }
    return list.view;
  }

  int get nodeCount => _nodeCount;

  /// Changes when [compact] builds the geometry tables again. In between they
  /// only grow at their ends.
  int geometryEpoch = 0;

  /// Adds a material; its id.
  int addMaterial(VirtualGeometryMaterial material) {
    materials.add(material);
    return materials.length - 1;
  }

  /// Adds every level of [mesh], drawn with [material], and returns its id.
  ///
  /// [errorScale] multiplies its errors. Below 1 it is drawn coarser. Unless
  /// [finestIsLeaf], the finest clusters in memory give way to something finer,
  /// such as the parts of an assembly.
  int addMesh(
    ClusterMesh mesh, {
    int material = 0,
    bool finestIsLeaf = true,
    double errorScale = 1,
  }) => addPackedMesh(
    PackedClusterMesh.pack(mesh),
    material: material,
    finestIsLeaf: finestIsLeaf,
    errorScale: errorScale,
  );

  /// As [addMesh], for a mesh that was packed before.
  int addPackedMesh(
    PackedClusterMesh mesh, {
    int material = 0,
    bool finestIsLeaf = true,
    double errorScale = 1,
  }) {
    final clusters = _clustersFor(mesh, material, finestIsLeaf, errorScale);
    final row = Float32List.fromList(mesh.row)
      ..[4] = material.toDouble()
      ..[5] *= errorScale;
    final id = _newMesh(mesh.sourceTriangles);
    if (mesh.hasSurfaceDetail) hasSurfaceDetail = true;
    _append(
      id,
      _MeshRows(
        row,
        mesh.vertices,
        mesh.triangles,
        clusters,
        mesh.triangleCount,
        mesh.tree,
        errorScale,
        vertex: 0,
        triangle: 0,
      ),
    );
    return id;
  }

  /// Adds [mesh], whose pages [pageAddresses] places. The first is page
  /// [firstPage]. Until its root page is placed nothing of it is drawn.
  int addStreamedMesh(
    StreamedClusterMesh mesh, {
    required int firstPage,
    int material = 0,
  }) {
    final id = _newMesh(mesh.packed.sourceTriangles);
    if (mesh.packed.hasSurfaceDetail) hasSurfaceDetail = true;
    _streamed[id] = (
      mesh: mesh,
      firstPage: firstPage,
      clusters: _clustersFor(mesh.packed, material, true, 1),
      row: Float32List.fromList(mesh.packed.row)..[4] = material.toDouble(),
    );
    _appendStreamed(id);
    return id;
  }

  int _newMesh(int sourceTriangles) {
    final id = _freeMeshes.isNotEmpty ? _freeMeshes.removeLast() : _meshCount++;
    while (_meshFull.length <= id) {
      _meshFull.add(0);
      _placed.add(null);
    }
    _meshFull[id] = sourceTriangles;
    return id;
  }

  // The rows of [mesh]'s clusters as [material] draws them.
  Float32List _clustersFor(
    PackedClusterMesh mesh,
    int material,
    bool finestIsLeaf,
    double errorScale,
  ) {
    if (material < 0 || material >= materials.length) {
      throw RangeError.index(material, materials, 'material');
    }
    final doubleSided = materials[material].doubleSided;
    final hasLeaves = finestIsLeaf && mesh.leaves.isNotEmpty;
    if (!doubleSided && !hasLeaves && errorScale == 1) return mesh.clusters;
    final out = Float32List.fromList(mesh.clusters);
    for (var o = 0; o < out.length; o += clusterTexels * 4) {
      out[o + 12] *= errorScale;
      // A root's error stays infinite.
      if (out[o + 13] < infiniteError) {
        out[o + 13] = math.min(out[o + 13] * errorScale, infiniteError);
      }
      // Only the clusters of a single-sided material can face away.
      if (doubleSided && out[o + 19] != brickClusterMarker) {
        out.setAll(o + 16, noCone);
      }
    }
    if (hasLeaves) {
      for (final c in mesh.leaves) {
        out[c * clusterTexels * 4 + 12] = 0;
      }
    }
    return out;
  }

  /// Each mesh id's triangles at full detail. Kept past [removeMesh], since the
  /// instances freed after it still take off what they added.
  final List<int> _meshFull = [];

  /// Where each mesh's rows are, or null for a removed one, whose id is free.
  final List<_MeshPlace?> _placed = [];

  // Where the next mesh's clusters go. A texel of [clusterPages] is of two
  // clusters and is uploaded whole, so each mesh starts at one of its own.
  int _startClusters() {
    if (_clusterCount.isOdd) {
      _clusters.addAll(Float32List(clusterTexels * 4));
      _clusterCount++;
    }
    while (_clusterPages.length < _clusterCount * 2) {
      _clusterPages.add(0);
    }
    return _clusterCount;
  }

  void _append(int id, _MeshRows rows) {
    const stride = clusterTexels * 4;
    final firstVertex = _vertexCount, firstTriangle = _triangleCount;
    final firstCluster = _startClusters();
    _vertices.addAll(rows.vertices);
    // A triangle's first word is a vertex. The bricks after them have none.
    final at = _triangles.length;
    _triangles.addAll(rows.triangles);
    final dv = firstVertex - rows.vertex, dt = firstTriangle - rows.triangle;
    if (dv != 0) {
      for (var t = 0; t < rows.triangleCount; t++) {
        _triangles.shift(at + t * triangleWords, dv);
      }
    }
    final n = rows.clusters.length ~/ stride;
    final o = _clusters.length;
    _clusters.addAll(rows.clusters);
    double moved(double id) => packIndex(unpackIndex(id) + dt);
    final d = _clusters._d;
    for (var c = o; c < o + n * stride; c += stride) {
      d[c + 14] = moved(d[c + 14]);
      if (d[c + 19] == brickClusterMarker) d[c + 16] = moved(d[c + 16]);
    }
    // In no page. What the table held here before may be anything.
    _clusterPages.addAll(Float32List(n * 2));
    _clusterCount += n;
    _vertexCount += rows.vertices.length ~/ vertexWords;
    _triangleCount += rows.triangles.length ~/ triangleWords;
    final row = Float32List.fromList(rows.row)
      ..[0] = firstCluster.toDouble()
      ..[2] = packIndex(firstVertex)
      ..[3] = packIndex(firstTriangle)
      ..[24] = moved(rows.row[24])
      ..[27] = moved(rows.row[27])
      ..[7] = _addTree(rows.tree, firstCluster, rows.errorScale).toDouble();
    _placed[id] = (
      vertex: firstVertex,
      vertices: rows.vertices.length ~/ vertexWords,
      triangle: firstTriangle,
      triangles: rows.triangles.length ~/ triangleWords,
      triangleCount: rows.triangleCount,
      cluster: firstCluster,
      clusters: n,
      tree: rows.tree,
      errorScale: rows.errorScale,
    );
    _setMeshRow(id, row);
  }

  // --- Streamed meshes -----------------------------------------------------

  final Map<int, _StreamedPlace> _streamed = {};

  /// Where the triangles of each page in memory start. A page not in it is
  /// drawn as the coarser clusters it replaces.
  final Map<int, int> _pageTriangles = {};

  /// Clusters and placements changed by [placePages] since they were taken.
  final Set<int> _changedClusters = {}, _changedPlacements = {};

  /// The word of [triangles] from which streamed meshes' second texture
  /// channel lies, one for each vertex from the first on.
  int firstStreamedUv = 0;

  /// The word of [triangles] from which the joints of streamed meshes lie,
  /// [influenceWords] for each vertex from the first on.
  int firstStreamedInfluence = 0;

  void _appendStreamed(int id) {
    final (:mesh, :firstPage, :clusters, :row) = _streamed[id]!;
    final first = _startClusters(), n = mesh.packed.clusterCount;
    _clusters.addAll(clusters);
    _clusterCount += n;
    final pages = _clusterPages.grow(n * 2);
    for (var c = 0; c < n; c++) {
      final own = mesh.pageOf[c], finer = mesh.finerPageOf[c];
      _clusterPages
        ..set(pages + c * 2, own == 0 ? 0 : (firstPage + own).toDouble())
        ..set(
          pages + c * 2 + 1,
          finer == 0 ? 0 : (firstPage + finer).toDouble(),
        );
    }
    _placed[id] = (
      vertex: 0,
      vertices: 0,
      triangle: 0,
      triangles: 0,
      triangleCount: 0,
      cluster: first,
      clusters: n,
      tree: mesh.packed.tree,
      errorScale: 1,
    );
    for (var c = 0; c < n; c++) {
      _placeCluster(id, c);
    }
    _setMeshRow(
      id,
      Float32List.fromList(row)
        ..[0] = first.toDouble()
        ..[2] = packIndex(0)
        ..[3] = packIndex(0)
        ..[7] = _addTree(mesh.packed.tree, first).toDouble()
        ..[24] = packIndex(firstStreamedUv ~/ triangleWords)
        ..[27] = packIndex(firstStreamedInfluence ~/ triangleWords),
    );
  }

  // Sets the errors and the triangles of a streamed cluster by the pages in
  // memory. A parent error of 0 hides it, and a negative error draws it in place
  // of finer clusters that are missing.
  void _placeCluster(int id, int c) {
    final (:mesh, :firstPage, :clusters, row: _) = _streamed[id]!;
    const stride = clusterTexels * 4;
    final o = (_placed[id]!.cluster + c) * stride, from = c * stride;
    final triangles = _pageTriangles[firstPage + mesh.pageOf[c]];
    final finer = mesh.finerPageOf[c];
    final hasFiner =
        finer == 0 || _pageTriangles.containsKey(firstPage + finer);
    final error = clusters[from + 12];
    _clusters
      ..set(o + 12, hasFiner ? error : -error)
      ..set(o + 13, triangles == null ? 0 : clusters[from + 13])
      ..set(
        o + 14,
        packIndex((triangles ?? 0) + unpackIndex(clusters[from + 14])),
      );
    if (hasBricks(clusters, c)) {
      _clusters.set(
        o + 16,
        packIndex((triangles ?? 0) + unpackIndex(clusters[from + 16])),
      );
    }
  }

  /// Whether cluster [c] of the rows [clusters] is made of voxels.
  static bool hasBricks(Float32List clusters, int c) =>
      clusters[c * clusterTexels * 4 + 19] == brickClusterMarker;

  // The placements of each page of a streamed far mesh, by assembly.
  final Map<int, Map<int, List<int>>> _placementsOfPage = {};

  // Shows a placement only while the page it stands under is in memory.
  void _showPlacement(int placement) {
    final o = placement * placementTexels * 4 + 20;
    final page = _placements._d[o + 1].round();
    final isShown = page == 0 || _pageTriangles.containsKey(page);
    _placements.set(o, isShown ? _placements._d[o + 2] : 0);
  }

  /// Moves pages in, to where their triangles now start, or out where that is
  /// null.
  void placePages(Map<int, int?> pages) {
    pages.forEach((page, triangle) {
      if (triangle == null) {
        _pageTriangles.remove(page);
      } else {
        _pageTriangles[page] = triangle;
      }
    });
    final sorted = pages.keys.toList()..sort();
    _streamed.forEach((id, place) {
      final first = _placed[id]!.cluster;
      final end = place.firstPage + place.mesh.pages.length;
      for (
        var i = lowerBound(sorted, place.firstPage);
        i < sorted.length && sorted[i] < end;
        i++
      ) {
        for (final c in place.mesh.clustersOf(sorted[i] - place.firstPage)) {
          _placeCluster(id, c);
          _changedClusters.add(first + c);
        }
      }
    });
    _placementsOfPage.forEach((id, placementsOf) {
      final first = _assemblies._d[id * assemblyTexels * 4 + 2].round();
      for (final page in pages.keys) {
        for (final k in placementsOf[page] ?? const <int>[]) {
          _showPlacement(first + k);
          _changedPlacements.add(first + k);
        }
      }
    });
  }

  /// The clusters whose fourth texel [placePages] changed since the last call,
  /// and of voxels the fifth.
  List<int> takeChangedClusters() {
    final out = _changedClusters.toList();
    _changedClusters.clear();
    return out;
  }

  /// The placements whose last texel [placePages] changed since the last call.
  List<int> takeChangedPlacements() {
    final out = _changedPlacements.toList();
    _changedPlacements.clear();
    return out;
  }

  /// Vertices and triangles kept free at the start of their tables, where the
  /// pages of streamed meshes go. They are not in [vertices] and [triangles].
  int get reservedVertices => _reservedVertices;
  int get reservedTriangles => _reservedTriangles;
  int _reservedVertices = 0, _reservedTriangles = 0;

  /// Sets them, which builds the tables again.
  void reserveGeometry({required int vertices, required int triangles}) {
    _reservedVertices = vertices;
    _reservedTriangles = triangles;
    compact();
  }

  final List<int> _freeMeshes = [];

  /// Clusters of removed meshes still in the tables.
  int _garbageClusters = 0;

  /// Removes mesh [id] and frees the id. Instances that still name it draw
  /// nothing. Its geometry stays until [compact].
  void removeMesh(int id) {
    final place = id < _placed.length ? _placed[id] : null;
    if (place == null) return;
    _placed[id] = null;
    _streamed.remove(id);
    _freeMeshes.add(id);
    _garbageClusters += place.clusters;
    _setMeshRow(id, _emptyMeshRow());
  }

  /// Removes assembly [id], but not its meshes. Instances must no longer name
  /// it. Its placements stay until [compact], which frees the id.
  void removeAssembly(int id) {
    if (!_removedAssemblies.add(id)) return;
    _placementsOfPage.remove(id);
    _garbagePlacements += _assemblies.view[id * assemblyTexels * 4 + 3].round();
  }

  final Set<int> _removedAssemblies = {};
  final List<int> _freeAssemblies = [];
  int _garbagePlacements = 0;

  /// Whether most of the tables is the geometry of removed meshes, or the
  /// placements of removed assemblies.
  bool get wantsCompact =>
      (_garbageClusters > 1024 && _garbageClusters * 2 > _clusterCount) ||
      (_garbagePlacements > 1024 && _garbagePlacements * 2 > _placementCount);

  /// Builds the geometry tables again with only the meshes that are left. Every
  /// id stays the same.
  void compact() {
    geometryEpoch++;
    final rows = [
      for (var id = 0; id < _meshCount; id++)
        _placed[id] == null || _streamed.containsKey(id) ? null : _rowsOf(id),
    ];
    _clusters.length = 0;
    _clusterPages.length = 0;
    _changedClusters.clear();
    _changedPlacements.clear();
    _vertices.clear(_reservedVertices * vertexWords);
    _triangles.clear(_reservedTriangles * triangleWords);
    _nodes.length = 0;
    _items.length = 0;
    _nodeCount = 0;
    _clusterCount = 0;
    _vertexCount = _reservedVertices;
    _triangleCount = _reservedTriangles;
    _garbageClusters = 0;
    for (var id = 0; id < _meshCount; id++) {
      if (_streamed.containsKey(id)) {
        _appendStreamed(id);
      } else if (rows[id] case final kept?) {
        _append(id, kept);
      } else {
        _setMeshRow(id, _emptyMeshRow());
      }
    }
    _compactAssemblies();
  }

  void _compactAssemblies() {
    final a = _assemblies._d;
    final placements = Float32List.fromList(_placements.view);
    _placements.length = 0;
    _placementCount = 0;
    for (var k = 0; k < _assemblyCount; k++) {
      final o = k * assemblyTexels * 4;
      if (_removedAssemblies.contains(k)) {
        a.fillRange(o, o + assemblyTexels * 4, 0);
        if (!_freeAssemblies.contains(k)) _freeAssemblies.add(k);
      } else {
        const stride = placementTexels * 4;
        final from = a[o + 2].round(), count = a[o + 3].round();
        _placements.addAll(
          Float32List.sublistView(
            placements,
            from * stride,
            (from + count) * stride,
          ),
        );
        a[o + 2] = _placementCount.toDouble();
        _placementCount += count;
      }
      final part = a[o].round(), first = a[o + 2].round();
      a[o + 5] = _placementTree(part, first, a[o + 3].round()).toDouble();
    }
    _garbagePlacements = 0;
  }

  // A copy of a mesh's rows.
  _MeshRows _rowsOf(int id) {
    final at = _placed[id]!;
    const stride = clusterTexels * 4;
    return _MeshRows(
      _meshes._d.sublist(id * meshTexels * 4, (id + 1) * meshTexels * 4),
      _vertices.copy(
        at.vertex * vertexWords,
        (at.vertex + at.vertices) * vertexWords,
      ),
      _triangles.copy(
        at.triangle * triangleWords,
        (at.triangle + at.triangles) * triangleWords,
      ),
      _clusters._d.sublist(
        at.cluster * stride,
        (at.cluster + at.clusters) * stride,
      ),
      at.triangleCount,
      at.tree,
      at.errorScale,
      vertex: at.vertex,
      triangle: at.triangle,
    );
  }

  Float32List _emptyMeshRow() => Float32List(meshTexels * 4)
    ..[2] = packIndex(0)
    ..[3] = packIndex(0)
    ..[24] = packIndex(0)
    ..[27] = packIndex(0)
    ..[7] = _addTree(ClusterTree.over(const []), 0).toDouble();

  void _setMeshRow(int id, Float32List row) {
    final o = id * meshTexels * 4;
    while (_meshes.length < o + row.length) {
      _meshes.add(0);
    }
    for (var k = 0; k < row.length; k++) {
      _meshes.set(o + k, row[k]);
    }
  }

  /// Adds an assembly and returns its id: the mesh [part] placed at
  /// [placements], 16 floats each and column-major, and [far], the mesh that
  /// stands for all of them from afar, added with `finestIsLeaf: false`.
  ///
  /// [partGroups] holds the sphere and error of each placement's group, five
  /// floats each (see [bakeAggregateAssembly]). Without it every part is drawn.
  /// [placementShades] multiply the colors. [errorScale] must equal the one [far] was added
  /// with.
  ///
  /// When [far] is streamed, [pageOfPlacement] is the page each placement stands
  /// under, or 0, counted from [firstPage].
  int addAssembly({
    required int part,
    required Float32List placements,
    required int far,
    Float32List? placementShades,
    Float32List? partGroups,
    double errorScale = 1,
    int firstPage = 0,
    Uint32List? pageOfPlacement,
  }) {
    final n = placements.length ~/ 16;
    final first = _placementCount;
    for (var k = 0; k < n; k++) {
      _rows(placements, k * 16, _placements);
      _placements
        ..add(placementShades?[k] ?? 1)
        ..add(0)
        ..add(0)
        ..add(0);
      final g = partGroups != null && partGroups.length >= (k + 1) * 5
          ? partGroups
          : null;
      for (var j = 0; j < 4; j++) {
        _placements.add(g == null ? 0 : g[k * 5 + j]);
      }
      final error = g == null || g[k * 5 + 4] >= infiniteError
          ? infiniteError
          : g[k * 5 + 4] * errorScale;
      final page = pageOfPlacement?[k] ?? 0;
      _placements
        ..add(error)
        ..add(page == 0 ? 0 : (firstPage + page).toDouble())
        ..add(error)
        ..add(0);
      if (page != 0) _showPlacement(first + k);
    }
    _placementCount += n;
    final id = _freeAssemblies.isEmpty
        ? _assemblyCount++
        : _freeAssemblies.removeLast();
    _removedAssemblies.remove(id);
    if (pageOfPlacement != null) {
      final placementsOf = _placementsOfPage[id] = <int, List<int>>{};
      for (var k = 0; k < n; k++) {
        if (pageOfPlacement[k] == 0) continue;
        (placementsOf[firstPage + pageOfPlacement[k]] ??= []).add(k);
      }
    }
    final row = [
      part.toDouble(),
      far.toDouble(),
      first.toDouble(),
      n.toDouble(),
      meshes[part * meshTexels * 4 + 11].toDouble(),
      _placementTree(part, first, n).toDouble(),
      0.0,
      0.0,
    ];
    final o = id * assemblyTexels * 4;
    while (_assemblies.length < o + row.length) {
      _assemblies.add(0);
    }
    for (var k = 0; k < row.length; k++) {
      _assemblies.set(o + k, row[k]);
    }
    return id;
  }

  /// Adds an instance of a mesh or an assembly (exactly one of [mesh],
  /// [assembly]) at [transform] (16 floats, column-major); its id.
  int addInstance(
    Float32List transform, {
    int? mesh,
    int? assembly,
    double tintR = 1,
    double tintG = 1,
    double tintB = 1,
  }) {
    if ((mesh == null) == (assembly == null)) {
      throw ArgumentError('an instance is of a mesh or of an assembly');
    }
    _writeInstance(
      _instances.grow(instanceTexels * 4),
      transform,
      0,
      mesh != null ? kindMesh : kindAssembly,
      mesh ?? assembly!,
      tintR,
      tintG,
      tintB,
    );
    _wrote(_instanceCount, 1);
    drawableCount += _drawablesIn(_instanceCount, 1);
    instancedTriangles += _trianglesIn(_instanceCount, 1);
    return _instanceCount++;
  }

  /// The cone around the normals of [count] indices of [mesh] from [first]: its
  /// axis and the sine of its half-angle, or [noCone] when they spread too far
  /// for any view to see all of them from behind.
  static Float32List coneOf(ClusterMesh mesh, int first, int count) {
    final p = mesh.positions, ix = mesh.indices;
    var sx = 0.0, sy = 0.0, sz = 0.0;
    final ns = <double>[];
    for (var t = first; t + 2 < first + count; t += 3) {
      final a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      final ux = p[b] - p[a],
          uy = p[b + 1] - p[a + 1],
          uz = p[b + 2] - p[a + 2];
      final vx = p[c] - p[a],
          vy = p[c + 1] - p[a + 1],
          vz = p[c + 2] - p[a + 2];
      var nx = uy * vz - uz * vy,
          ny = uz * vx - ux * vz,
          nz = ux * vy - uy * vx;
      final l = math.sqrt(nx * nx + ny * ny + nz * nz);
      if (l < 1e-20) continue;
      nx /= l;
      ny /= l;
      nz /= l;
      ns
        ..add(nx)
        ..add(ny)
        ..add(nz);
      sx += nx;
      sy += ny;
      sz += nz;
    }
    final sl = math.sqrt(sx * sx + sy * sy + sz * sz);
    if (ns.isEmpty || sl < 1e-9) return noCone;
    sx /= sl;
    sy /= sl;
    sz /= sl;
    var minDot = 1.0;
    for (var k = 0; k < ns.length; k += 3) {
      minDot = math.min(minDot, ns[k] * sx + ns[k + 1] * sy + ns[k + 2] * sz);
    }
    if (minDot < 0.1) return noCone;
    return Float32List.fromList([
      sx,
      sy,
      sz,
      math.sqrt(math.max(0, 1 - minDot * minDot)),
    ]);
  }

  /// No cone: never culled as facing away.
  static final Float32List noCone = Float32List.fromList([0, 0, 0, 2]);

  /// Marks a fifth texel that names bricks and is not a cone.
  static const double brickClusterMarker = 3;

  /// Whether a cluster with [cone] and world bounds (x, y, z, radius), drawn
  /// with the 3x4 rows [m], faces wholly away from the eye.
  static bool backfacing(
    List<double> cone,
    List<double> m,
    double x,
    double y,
    double z,
    double r,
    double ex,
    double ey,
    double ez,
  ) {
    if (cone[3] > 1) return false;
    // By the cofactors, since an uneven scale turns normals differently from
    // points.
    double cx(int a, int b) => m[a + 1] * m[b + 2] - m[a + 2] * m[b + 1];
    double cy(int a, int b) => m[a + 2] * m[b] - m[a] * m[b + 2];
    double cz(int a, int b) => m[a] * m[b + 1] - m[a + 1] * m[b];
    final n0 = cone[0], n1 = cone[1], n2 = cone[2];
    var ax = cx(4, 8) * n0 + cy(4, 8) * n1 + cz(4, 8) * n2;
    var ay = cx(8, 0) * n0 + cy(8, 0) * n1 + cz(8, 0) * n2;
    var az = cx(0, 4) * n0 + cy(0, 4) * n1 + cz(0, 4) * n2;
    final det =
        m[0] * (m[5] * m[10] - m[6] * m[9]) -
        m[1] * (m[4] * m[10] - m[6] * m[8]) +
        m[2] * (m[4] * m[9] - m[5] * m[8]);
    if (det < 0) {
      ax = -ax;
      ay = -ay;
      az = -az;
    }
    final la = math.sqrt(ax * ax + ay * ay + az * az);
    if (la < 1e-12) return false;
    // The outward normals as the matrix carries them (a mirror turns the
    // winding, not the side the eye sees).
    final s = 1 / la;
    ax *= s;
    ay *= s;
    az *= s;
    final vx = x - ex, vy = y - ey, vz = z - ez;
    final d = math.sqrt(vx * vx + vy * vy + vz * vz);
    return vx * ax + vy * ay + vz * az - r >= cone[3] * (d + r);
  }

  /// Adds [count] instances of one [mesh] or [assembly], their column-major 4x4
  /// matrices end to end in [transforms].
  void addInstances(
    Float32List transforms,
    int count, {
    int? mesh,
    int? assembly,
  }) {
    if ((mesh == null) == (assembly == null)) {
      throw ArgumentError('an instance is of a mesh or of an assembly');
    }
    addInstanceBlock(
      packInstances(transforms, count, mesh: mesh, assembly: assembly),
    );
  }

  /// The rows [addInstances] adds, for [addInstanceBlock]: a caller that adds
  /// the same ones again and again keeps them.
  static Float32List packInstances(
    Float32List transforms,
    int count, {
    int? mesh,
    int? assembly,
  }) {
    const floats = instanceTexels * 4;
    final d = Float32List(count * floats);
    final kind = (mesh != null ? kindMesh : kindAssembly).toDouble();
    final id = (mesh ?? assembly!).toDouble();
    for (var k = 0, o = 0, at = 0; k < count; k++, o += floats, at += 16) {
      for (var r = 0; r < 3; r++) {
        d[o + r * 4] = transforms[at + r];
        d[o + r * 4 + 1] = transforms[at + 4 + r];
        d[o + r * 4 + 2] = transforms[at + 8 + r];
        d[o + r * 4 + 3] = transforms[at + 12 + r];
      }
      d[o + 12] = kind;
      d[o + 13] = id;
      d[o + 16] = 1;
      d[o + 17] = 1;
      d[o + 18] = 1;
    }
    return d;
  }

  void _writeInstance(
    int o,
    Float32List m,
    int at,
    int kind,
    int id,
    double tintR,
    double tintG,
    double tintB,
  ) {
    final d = _instances._d;
    for (var r = 0; r < 3; r++) {
      d[o + r * 4] = m[at + r];
      d[o + r * 4 + 1] = m[at + 4 + r];
      d[o + r * 4 + 2] = m[at + 8 + r];
      d[o + r * 4 + 3] = m[at + 12 + r];
    }
    d[o + 12] = kind.toDouble();
    d[o + 13] = id.toDouble();
    d[o + 14] = 0;
    d[o + 15] = 0;
    d[o + 16] = tintR;
    d[o + 17] = tintG;
    d[o + 18] = tintB;
    d[o + 19] = 0;
  }

  /// Adds instances already packed by [packInstance] and returns the first
  /// one's id.
  ///
  /// [size] is what the same instances added to [drawableCount] and
  /// [instancedTriangles] before, which saves counting them again.
  int addInstanceBlock(
    Float32List texels, {
    ({int drawables, int triangles})? size,
  }) {
    assert(texels.length % (instanceTexels * 4) == 0);
    final first = _instanceCount, n = texels.length ~/ (instanceTexels * 4);
    _instances.addAll(texels);
    _instanceCount += n;
    _wrote(first, n);
    drawableCount += size?.drawables ?? _drawablesIn(first, n);
    instancedTriangles += size?.triangles ?? _trianglesIn(first, n);
    return first;
  }

  // The instance table is one buffer that is written in place (see
  // [takeInstanceWrites]). A freed block is marked dead, and its rows are used
  // again only once no frame on the GPU can still be reading them.

  /// Counted by the renderer, once a frame it records: what a dead run's age
  /// is told by.
  int instanceFrame = 0;

  /// Frames a dead run waits before it is written again: one more than can be
  /// in flight.
  static const int instanceCooling = 5;

  /// Bumped when the table starts over ([clearInstances]): what the GPU holds
  /// of it is then of another table.
  int instanceEpoch = 0;

  /// The rows placed for drawing: every live instance, and every placement
  /// of every assembly instance.
  int drawableCount = 0;

  /// The triangles of every live instance at full detail, an assembly's as
  /// its placed parts: what a renderer without levels of detail would draw.
  int instancedTriangles = 0;

  /// Dead rows in the table.
  int deadInstances = 0;

  final List<({int first, int count})> _freeRuns = [];
  final List<({int first, int count, int frame})> _coolingRuns = [];
  final List<({int first, int count})> _writes = [];

  /// What [texels] (packed rows, all of one mesh or one assembly) add to
  /// [drawableCount] and [instancedTriangles].
  ({int drawables, int triangles}) sizeOf(Float32List texels) {
    final n = texels.length ~/ (instanceTexels * 4);
    if (n == 0) return (drawables: 0, triangles: 0);
    final id = texels[13].round();
    int of(int mesh) => mesh < _meshFull.length ? _meshFull[mesh] : 0;
    if (texels[12].round() != kindAssembly) {
      return (drawables: n, triangles: n * of(id));
    }
    final a = id * assemblyTexels * 4;
    final parts = _assemblies._d[a + 3].round();
    return (
      drawables: n * (1 + parts),
      triangles: n * parts * of(_assemblies._d[a].round()),
    );
  }

  /// Puts [texels] (packed rows) in the table, in a dead run they fit in or
  /// at its end; the first one's id.
  int placeInstanceBlock(
    Float32List texels, {
    ({int drawables, int triangles})? size,
  }) {
    const floats = instanceTexels * 4;
    assert(texels.length % floats == 0);
    final n = texels.length ~/ floats;
    _releaseCooled();
    // The tightest run that holds them.
    var best = -1;
    for (var i = 0; i < _freeRuns.length; i++) {
      final c = _freeRuns[i].count;
      if (c >= n && (best < 0 || c < _freeRuns[best].count)) best = i;
    }
    if (best < 0) return addInstanceBlock(texels, size: size);
    final run = _freeRuns[best];
    if (run.count == n) {
      _freeRuns.removeAt(best);
    } else {
      _freeRuns[best] = (first: run.first + n, count: run.count - n);
    }
    _instances._d.setAll(run.first * floats, texels);
    _wrote(run.first, n);
    deadInstances -= n;
    drawableCount += size?.drawables ?? _drawablesIn(run.first, n);
    instancedTriangles += size?.triangles ?? _trianglesIn(run.first, n);
    return run.first;
  }

  /// Puts [texels] over the rows from [first] on, which are as many.
  void rewriteInstanceBlock(
    int first,
    Float32List texels, {
    ({int drawables, int triangles})? size,
    ({int drawables, int triangles})? lastSize,
  }) {
    const floats = instanceTexels * 4;
    final n = texels.length ~/ floats;
    drawableCount -= lastSize?.drawables ?? _drawablesIn(first, n);
    instancedTriangles -= lastSize?.triangles ?? _trianglesIn(first, n);
    _instances._d.setAll(first * floats, texels);
    _wrote(first, n);
    drawableCount += size?.drawables ?? _drawablesIn(first, n);
    instancedTriangles += size?.triangles ?? _trianglesIn(first, n);
  }

  /// Marks the [count] rows from [first] dead.
  ///
  /// [size] is what they add to [drawableCount] and [instancedTriangles], for
  /// rows whose mesh may be gone by now.
  void freeInstanceBlock(
    int first,
    int count, {
    ({int drawables, int triangles})? size,
  }) {
    if (count <= 0) return;
    drawableCount -= size?.drawables ?? _drawablesIn(first, count);
    instancedTriangles -= size?.triangles ?? _trianglesIn(first, count);
    for (var i = first; i < first + count; i++) {
      _instances.set(i * instanceTexels * 4 + 12, kindDead.toDouble());
    }
    _wrote(first, count);
    deadInstances += count;
    _coolingRuns.add((first: first, count: count, frame: instanceFrame));
  }

  /// The runs of rows written since the last call, in rows.
  List<({int first, int count})> takeInstanceWrites() {
    final out = [..._writes];
    _writes.clear();
    return out;
  }

  void _wrote(int first, int count) {
    if (_writes.isNotEmpty) {
      final last = _writes.last;
      if (last.first + last.count == first) {
        _writes.last = (first: last.first, count: last.count + count);
        return;
      }
    }
    _writes.add((first: first, count: count));
  }

  void _releaseCooled() {
    var freed = false;
    _coolingRuns.removeWhere((r) {
      if (instanceFrame - r.frame < instanceCooling) return false;
      _freeRuns.add((first: r.first, count: r.count));
      return freed = true;
    });
    if (!freed) return;
    // Neighbors as one run.
    _freeRuns.sort((a, b) => a.first.compareTo(b.first));
    var kept = 0;
    for (var i = 1; i < _freeRuns.length; i++) {
      final a = _freeRuns[kept], b = _freeRuns[i];
      if (a.first + a.count == b.first) {
        _freeRuns[kept] = (first: a.first, count: a.count + b.count);
      } else {
        _freeRuns[++kept] = b;
      }
    }
    _freeRuns.length = kept + 1;
  }

  int _trianglesIn(int first, int count) {
    final d = _instances._d;
    int of(int mesh) => mesh < _meshFull.length ? _meshFull[mesh] : 0;
    var n = 0;
    for (var i = first; i < first + count; i++) {
      final o = i * instanceTexels * 4, kind = d[o + 12].round();
      if (kind == kindDead) continue;
      final id = d[o + 13].round();
      if (kind == kindAssembly) {
        final a = id * assemblyTexels * 4;
        n += of(_assemblies._d[a].round()) * _assemblies._d[a + 3].round();
      } else {
        n += of(id);
      }
    }
    return n;
  }

  int _drawablesIn(int first, int count) {
    final d = _instances._d;
    var n = 0;
    for (var i = first; i < first + count; i++) {
      final o = i * instanceTexels * 4, kind = d[o + 12].round();
      if (kind == kindDead) continue;
      n++;
      if (kind == kindAssembly) {
        n += _assemblies._d[d[o + 13].round() * assemblyTexels * 4 + 3].round();
      }
    }
    return n;
  }

  /// Packs an instance of a mesh, or [ofAssembly] of an assembly, into slot [i]
  /// of [out], as [addInstance] would, from the column-major 4x4 matrix at [at]
  /// of [transform].
  ///
  /// [reach] is how far its material or its joints may move it. [firstJoint] is
  /// where its joints start among those of the frame, or null without any.
  static void packInstance(
    Float32List out,
    int i,
    Float32List transform,
    int id, {
    bool ofAssembly = false,
    int at = 0,
    double reach = 0,
    int? firstJoint,
    double tintR = 1,
    double tintG = 1,
    double tintB = 1,
    double drawDistance = 0,
  }) {
    final o = i * instanceTexels * 4;
    for (var r = 0; r < 3; r++) {
      out[o + r * 4] = transform[at + r];
      out[o + r * 4 + 1] = transform[at + 4 + r];
      out[o + r * 4 + 2] = transform[at + 8 + r];
      out[o + r * 4 + 3] = transform[at + 12 + r];
    }
    out
      ..[o + 12] = (ofAssembly ? kindAssembly : kindMesh).toDouble()
      ..[o + 13] = id.toDouble()
      ..[o + 14] = reach
      ..[o + 15] = firstJoint == null ? 0 : 1.0 + firstJoint
      ..[o + 16] = tintR
      ..[o + 17] = tintG
      ..[o + 18] = tintB
      ..[o + 19] = drawDistance;
  }

  // --- Hierarchies ---------------------------------------------------------

  /// Adds [tree] over the items from [firstId] on and returns its root.
  int _addTree(ClusterTree tree, int firstId, [double errorScale = 1]) {
    _nodes.addAll(tree.nodesFrom(_nodeCount, _items.length, errorScale));
    for (final id in tree.items) {
      _items.add(firstId + id);
    }
    return (_nodeCount += tree.nodeCount) - 1;
  }

  /// Builds the tree over an assembly's placements and returns its root.
  int _placementTree(int part, int first, int n) {
    final p = _placements.view;
    final mo = part * meshTexels * 4 + 8;
    final ms = meshes;
    final items = <ClusterTreeItem>[];
    for (var k = 0; k < n; k++) {
      final o = (first + k) * placementTexels * 4;
      final x = ms[mo], y = ms[mo + 1], z = ms[mo + 2];
      var scale = 0.0;
      for (var col = 0; col < 3; col++) {
        final l =
            p[o + col] * p[o + col] +
            p[o + 4 + col] * p[o + 4 + col] +
            p[o + 8 + col] * p[o + 8 + col];
        scale = math.max(scale, l);
      }
      items.add((
        id: k,
        cull: [
          p[o] * x + p[o + 1] * y + p[o + 2] * z + p[o + 3],
          p[o + 4] * x + p[o + 5] * y + p[o + 6] * z + p[o + 7],
          p[o + 8] * x + p[o + 9] * y + p[o + 10] * z + p[o + 11],
          ms[mo + 3] * math.sqrt(scale),
        ],
        errorSphere: [p[o + 16], p[o + 17], p[o + 18], p[o + 19]],
        error: p[o + 22],
      ));
    }
    return _addTree(ClusterTree.over(items), first);
  }

  /// Forgets every instance (the meshes, assemblies and materials stay):
  /// a planting that changed adds its instances again.
  void clearInstances() {
    _instances.length = 0;
    _instanceCount = 0;
    instanceEpoch++;
    drawableCount = 0;
    instancedTriangles = 0;
    deadInstances = 0;
    _freeRuns.clear();
    _coolingRuns.clear();
    _writes.clear();
  }

  /// Which corner of its voxel's square corner [k] of triangle [t] is.
  int voxelCornerOf(int t, int k) =>
      (((_triangles[t * triangleWords + 1] & 127) - 1) >> (2 * k)) & 3;

  /// Half the size of the voxel of triangle [t] of [mesh], in local units.
  double voxelHalfSizeOf(int mesh, int t) =>
      ((_triangles[t * triangleWords + 1] >> 8) & 0xFFFF) *
      _meshes._d[(mesh * meshTexels + 6) * 4 + 2];

  /// Corner [k] of triangle [t] of [mesh], decoded as the shaders decode it.
  ({
    double x,
    double y,
    double z,
    double u,
    double v,
    double nx,
    double ny,
    double nz,
    double r,
    double g,
    double b,
    double u1,
    double v1,
    int tangent,
  })
  cornerOf(int mesh, int t, int k) {
    final a = _triangles[t * triangleWords];
    final b = _triangles[t * triangleWords + 1];
    final o = cornerVertex(a, b, k) * vertexWords;
    final m = _meshes._d, g = (mesh * meshTexels + 3) * 4;
    final d = _vertices;
    final w0 = d[o], w1 = d[o + 1], w2 = d[o + 2], w3 = d[o + 3];
    final w4 = d[o + 4];
    final (nx, ny, nz) = unpackNormal((w2 & 0xFFFFFF).toDouble());
    final (r, gr, bl) = unpackRgb((w3 & 0xFFFFFF).toDouble());
    var u1 = 0.0, v1 = 0.0;
    if (m[g + 13] > 0) {
      final first = unpackIndex(m[mesh * meshTexels * 4 + 2]);
      final word =
          _triangles[unpackIndex(m[g + 12]) * triangleWords +
              cornerVertex(a, b, k) -
              first];
      u1 = m[g + 8] + (word & 0xFFFF) * m[g + 10];
      v1 = m[g + 9] + (word >> 16) * m[g + 11];
    }
    return (
      x: m[g] + (w0 & 0x1FFFFF) * m[g + 3],
      y: m[g + 1] + (w0 >> 21 | (w1 & 1023) << 11) * m[g + 3],
      z: m[g + 2] + ((w1 >> 10) & 0x1FFFFF) * m[g + 3],
      u: m[g + 4] + (w4 & 0xFFFF) * m[g + 6],
      v: m[g + 5] + (w4 >> 16) * m[g + 7],
      nx: nx,
      ny: ny,
      nz: nz,
      r: r,
      g: gr,
      b: bl,
      u1: u1,
      v1: v1,
      tangent: w2 >> 24 | (w3 >> 24) << 8,
    );
  }

  /// A unit normal as 24 bits (octahedral, 12 + 12), exact in a float.
  static double packNormal(double x, double y, double z) {
    final l = x.abs() + y.abs() + z.abs();
    if (l < 1e-12) return packNormal(0, 0, 1);
    var ex = x / l, ey = y / l;
    if (z < 0) {
      final ox = (1 - ey.abs()) * (ex >= 0 ? 1 : -1);
      final oy = (1 - ex.abs()) * (ey >= 0 ? 1 : -1);
      ex = ox;
      ey = oy;
    }
    final qx = ((ex * 0.5 + 0.5) * 4095).round().clamp(0, 4095);
    final qy = ((ey * 0.5 + 0.5) * 4095).round().clamp(0, 4095);
    return (qx * 4096 + qy).toDouble();
  }

  static (double, double, double) unpackNormal(double p) {
    final ex = (p / 4096).floor() / 4095 * 2 - 1;
    final ey = (p % 4096) / 4095 * 2 - 1;
    var x = ex, y = ey;
    final z = 1 - ex.abs() - ey.abs();
    if (z < 0) {
      x = (1 - ey.abs()) * (ex >= 0 ? 1 : -1);
      y = (1 - ex.abs()) * (ey >= 0 ? 1 : -1);
    }
    final l = math.sqrt(x * x + y * y + z * z);
    return (x / l, y / l, z / l);
  }

  /// A tangent as its angle around a [packNormal], in 16 bits: 1 plus the angle
  /// in 32767 steps, and the top bit where the bitangent's [sign] is negative.
  /// 0 is none.
  static int packTangent(
    double packedNormal,
    double x,
    double y,
    double z,
    double sign,
  ) {
    final (a, b) = _tangentAxes(packedNormal);
    final along = x * a.$1 + y * a.$2 + z * a.$3;
    final across = x * b.$1 + y * b.$2 + z * b.$3;
    if (along * along + across * across < 1e-10) return 0;
    final turn = math.atan2(across, along) / (2 * math.pi);
    return (1 + ((turn - turn.floor()) * 32767).round() % 32767) |
        (sign < 0 ? 0x8000 : 0);
  }

  /// The tangent and bitangent sign that [packTangent] packed, or null.
  static (double, double, double, double)? unpackTangent(
    double packedNormal,
    int packed,
  ) {
    if (packed & 0x7FFF == 0) return null;
    final (a, b) = _tangentAxes(packedNormal);
    final angle = ((packed & 0x7FFF) - 1) / 32767 * 2 * math.pi;
    final c = math.cos(angle), s = math.sin(angle);
    return (
      a.$1 * c + b.$1 * s,
      a.$2 * c + b.$2 * s,
      a.$3 * c + b.$3 * s,
      packed & 0x8000 != 0 ? -1 : 1,
    );
  }

  // Two axes across a packed normal, as TangentAt() makes them. No packed
  // normal has a z of 0, so its sign is the same there.
  static ((double, double, double), (double, double, double)) _tangentAxes(
    double packedNormal,
  ) {
    final (x, y, z) = unpackNormal(packedNormal);
    final s = z >= 0 ? 1.0 : -1.0;
    final a = -1 / (s + z), b = x * y * a;
    return ((1 + s * x * x * a, s * b, -s * x), (b, s + y * y * a, -y));
  }

  /// rgb in 0..1 as 8 + 8 + 8 bits (24, exact in a float).
  static double packRgb(double r, double g, double b) {
    int q(double c) => (c.clamp(0.0, 1.0) * 255).round();
    return ((q(r) * 256 + q(g)) * 256 + q(b)).toDouble();
  }

  static (double, double, double) unpackRgb(double p) {
    final i = p.round();
    return ((i >> 16) / 255, ((i >> 8) & 255) / 255, (i & 255) / 255);
  }

  /// The first three rows of the column-major 4x4 matrix at [m][o].
  static void _rows(Float32List m, int o, _Floats out) {
    for (var r = 0; r < 3; r++) {
      out
        ..add(m[o + r])
        ..add(m[o + 4 + r])
        ..add(m[o + 8 + r])
        ..add(m[o + 12 + r]);
    }
  }
}

/// A growable float list.
class _Floats {
  Float32List _d = Float32List(256);
  int length = 0;

  void add(double v) {
    if (length == _d.length) {
      _d = Float32List(_d.length * 2)..setRange(0, length, _d);
    }
    _d[length++] = v;
  }

  void addAll(Float32List v) {
    final at = grow(v.length);
    _d.setRange(at, at + v.length, v);
  }

  /// Makes room for [n] more floats, left unset, and returns where they start.
  int grow(int n) {
    final at = length;
    if (at + n > _d.length) {
      var size = _d.length;
      while (size < at + n) {
        size *= 2;
      }
      _d = Float32List(size)..setRange(0, at, _d);
    }
    length = at + n;
    return at;
  }

  void set(int i, double v) => _d[i] = v;

  Float32List get view => Float32List.sublistView(_d, 0, length);
}

/// Where a mesh lies in the tables. The bricks and the second texture channel
/// follow the [triangleCount] real ones in [triangles].
typedef _MeshPlace = ({
  int vertex,
  int vertices,
  int triangle,
  int triangles,
  int triangleCount,
  int cluster,
  int clusters,
  ClusterTree tree,
  double errorScale,
});

typedef _StreamedPlace = ({
  StreamedClusterMesh mesh,
  int firstPage,
  Float32List clusters,
  Float32List row,
});

/// The rows of a mesh, whose ids count from [vertex] and [triangle].
class _MeshRows {
  _MeshRows(
    this.row,
    this.vertices,
    this.triangles,
    this.clusters,
    this.triangleCount,
    this.tree,
    this.errorScale, {
    required this.vertex,
    required this.triangle,
  });

  final Float32List row;
  final Uint32List vertices, triangles;
  final Float32List clusters;
  final int triangleCount, vertex, triangle;
  final ClusterTree tree;
  final double errorScale;
}

/// A growable list of 32-bit words that starts at [_first].
class _Words {
  Uint32List _d = Uint32List(256);
  int _first = 0;
  int length = 0;

  int operator [](int i) => _d[i - _first];

  void addAll(Uint32List v) {
    final at = length - _first;
    if (at + v.length > _d.length) {
      // Large ones by half, since a doubled table of 300 MB is mostly spare.
      final more = math.max(v.length, at < 1 << 22 ? at : at ~/ 2);
      _d = Uint32List(at + more)..setRange(0, at, _d);
    }
    _d.setRange(at, at + v.length, v);
    length += v.length;
  }

  /// Adds [by] to word [i].
  void shift(int i, int by) => _d[i - _first] += by;

  Uint32List copy(int from, int to) => _d.sublist(from - _first, to - _first);

  /// Empties it, to start again at word [first].
  void clear(int first) => _first = length = first;

  Uint32List get view => Uint32List.sublistView(_d, 0, length - _first);
}
