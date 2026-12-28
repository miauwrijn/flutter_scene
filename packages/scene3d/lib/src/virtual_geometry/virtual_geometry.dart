import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:vector_math/vector_math.dart' as vm;
import 'package:vector_math/vector_math_64.dart' show Aabb3;

import 'package:scene3d/src/geometry/mesh_data.dart' show MeshData;
import 'package:scene3d/src/geometry/mesh_geometry.dart';
import 'package:scene3d/src/virtual_geometry/bake/cluster_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/bake/foliage_bake_job.dart';
import 'package:scene3d/src/virtual_geometry/cluster_geometry.dart';
import 'package:scene3d/src/virtual_geometry/foliage_options.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh_codec.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_ray_tree.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_rays.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry_settings.dart';

/// The cutout of a [VirtualGeometry] whose material uses
/// [AlphaMode.mask](package:flutter_scene/scene.dart).
///
/// The compute rasterizer tests one bit per texel of it, so it needs the
/// image's pixels rather than its texture.
/// {@category Geometry}
class VirtualGeometryMask {
  /// Creates a mask from the alpha of [rgba], four bytes a pixel with the top
  /// row first.
  ///
  /// It is resampled to [size] by [size] bits, a power of two up to 512, each
  /// set where the image's alpha is at least [cutoff].
  VirtualGeometryMask.fromRgba(
    this.rgba, {
    required this.width,
    required this.height,
    this.size = 256,
    this.cutoff = 0.5,
  }) {
    if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
      throw ArgumentError(
        'rgba has ${rgba.length} bytes; expected at least '
        '${width * height * 4} for $width by $height pixels',
      );
    }
    if (size <= 0 || size > 512 || size & (size - 1) != 0) {
      throw ArgumentError.value(size, 'size', 'must be a power of two to 512');
    }
  }

  final Uint8List rgba;
  final int width;
  final int height;

  /// The width and height of the mask in bits.
  final int size;

  /// The alpha a texel needs to be drawn.
  final double cutoff;

  // The share of some triangles that the mask leaves, from points spread over
  // up to a few hundred of them.
  double _coverageOf(Float32List texCoords, List<int> indices) {
    const points = 8, most = 256;
    final triangles = indices.length ~/ 3;
    final step = (triangles / most).ceil();
    var covered = 0, total = 0;
    for (var t = 0; t < triangles; t += step) {
      final a = indices[t * 3] * 2, b = indices[t * 3 + 1] * 2;
      final c = indices[t * 3 + 2] * 2;
      for (var i = 0; i < points; i++) {
        for (var j = 0; j < points - i; j++) {
          final s = (i + 1 / 3) / points, r = (j + 1 / 3) / points;
          int at(int k, int size) {
            final x =
                texCoords[a + k] * (1 - s - r) +
                texCoords[b + k] * s +
                texCoords[c + k] * r;
            return ((x - x.floorToDouble()) * size).floor().clamp(0, size - 1);
          }

          final alpha = rgba[(at(1, height) * width + at(0, width)) * 4 + 3];
          total++;
          if (alpha >= cutoff * 255) covered++;
        }
      }
    }
    return total == 0 ? 1.0 : covered / total;
  }
}

/// A mesh split into small clusters at many levels of detail, of which each
/// view draws only what its pixels can show.
///
/// Millions of triangles then cost about as much as the screen has pixels, and
/// no level of detail has to be made or switched by hand. It is used like any
/// other geometry, with a `PhysicallyBasedMaterial`:
///
/// ```dart
/// final statue = await VirtualGeometry.bake(
///   positions: positions,
///   normals: normals,
///   texCoords: texCoords,
///   indices: indices,
/// );
/// scene.add(Node(mesh: Mesh(statue, material)));
/// ```
///
/// Baking takes seconds for a large mesh. [toBytes] keeps the result and
/// [VirtualGeometry.fromBytes] reads it back. A mesh too large for memory can be
/// split into files with [encodePages] and streamed with [open].
///
/// The geometry's own vertices are a simplified mesh, which is drawn wherever
/// clusters are not. See [VirtualGeometrySettings] for when that is. A material
/// with transmission, blending, parallax, a lightmap, or both an emissive and an
/// occlusion texture also draws it.
/// {@category Geometry}
class VirtualGeometry extends MeshGeometry implements ClusterGeometry {
  VirtualGeometry._({
    required ClusterSubMesh fallback,
    required Aabb3 bounds,
    required this.fallbackError,
    required this.mask,
    required this.sourceTriangleCount,
    required this.clusterCount,
    ClusterMesh? clusterMesh,
    PackedClusterMesh? packed,
    this.assembly,
    PackedClusterMesh? packedPart,
    this.stream,
    bool isFoliage = false,
  }) : _clusterMesh = clusterMesh?.offHeap(),
       _foliageFallback = isFoliage ? fallback : null,
       _packed = packed?.offHeap(),
       _packedPart = packedPart?.offHeap(),
       super.fromArrays(
         positions: fallback.positions,
         normals: fallback.normals,
         texCoords: fallback.uvs,
         texCoords1: fallback.uvs1,
         colors: fallback.colors,
         tangents: fallback.tangents,
         indices: fallback.indices,
         bounds: vm.Aabb3.minMax(
           vm.Vector3(bounds.min.x, bounds.min.y, bounds.min.z),
           vm.Vector3(bounds.max.x, bounds.max.y, bounds.max.z),
         ),
       );

  /// Wraps an already baked [mesh].
  @internal
  factory VirtualGeometry.fromClusterMesh(
    ClusterMesh mesh, {
    double? fallbackError,
    VirtualGeometryMask? mask,
    PackedClusterMesh? packed,
  }) {
    if (fallbackError != null && !(fallbackError >= 0.0)) {
      throw ArgumentError.value(
        fallbackError,
        'fallbackError',
        'must not be negative',
      );
    }
    final error = fallbackError ?? mesh.defaultFallbackError;
    return VirtualGeometry._(
      clusterMesh: mesh,
      packed: packed,
      fallback: mesh.cut(error),
      bounds: mesh.bounds,
      fallbackError: error,
      mask: mask,
      sourceTriangleCount: mesh.sourceTriangleCount,
      clusterCount: mesh.clusters.length,
    );
  }

  /// Opens a mesh that [encodePages] split into files, and loads its finer
  /// pages as views come close enough to need them.
  ///
  /// [load] reads a file by name, from the assets, disk or a server. It is
  /// called for `index` now and for the pages later, several at once. An error in
  /// a page is reported and the page loaded again after a while. See
  /// [VirtualGeometrySettings.streamingMemory] for how much is kept, and
  /// `loadVirtualGeometry` for meshes the build hook split.
  ///
  /// ```dart
  /// final cliff = await VirtualGeometry.open(
  ///   (name) => download('https://example.com/cliff/$name'),
  /// );
  /// ```
  static Future<VirtualGeometry> open(
    Future<Uint8List> Function(String name) load, {
    VirtualGeometryMask? mask,
  }) async {
    final index = VirtualGeometryIndex.decode(
      await load(kVirtualGeometryIndexName),
    );
    final packed = index.mesh.packed, assembly = index.assembly;
    return VirtualGeometry._(
      isFoliage: index.isFoliage,
      stream: VirtualGeometryStream(index, load),
      fallback: index.fallback,
      bounds: index.bounds,
      fallbackError: index.fallbackError,
      mask: mask,
      sourceTriangleCount: assembly == null
          ? packed.sourceTriangles
          : assembly.part.packed.sourceTriangles * assembly.length,
      clusterCount:
          packed.clusterCount +
          (assembly == null
              ? 0
              : assembly.part.packed.clusterCount * assembly.length),
    );
  }

  /// Reads what [toBytes] wrote.
  ///
  /// Throws a [FormatException] when [bytes] are something else. Foliage keeps
  /// the simplified mesh it was baked with, and ignores [fallbackError].
  factory VirtualGeometry.fromBytes(
    Uint8List bytes, {
    double? fallbackError,
    VirtualGeometryMask? mask,
  }) {
    if (FoliageCodec.isFoliage(bytes)) {
      final (:mesh, :assembly, :fallback, fallbackError: error) =
          FoliageCodec.decode(bytes);
      return VirtualGeometry._foliage(
        mesh: mesh,
        assembly: assembly,
        fallback: fallback,
        fallbackError: error,
        mask: mask,
      );
    }
    final meshes = ClusterMeshCodec.decode(bytes);
    if (meshes.length != 1) {
      throw FormatException('Expected one mesh, found ${meshes.length}');
    }
    return VirtualGeometry.fromClusterMesh(
      meshes.single,
      fallbackError: fallbackError,
      mask: mask,
    );
  }

  /// Splits a triangle mesh into clusters, on another isolate where there are
  /// any.
  ///
  /// The arrays are those of [MeshGeometry.fromArrays]. Omitted [normals] are
  /// made from the faces, with creases kept. [colors] are held to 0 to 1.
  ///
  /// [fallbackError] is how far the simplified mesh may lie from the full one,
  /// in local units. It defaults to a thousandth of the diagonal of the bounds.
  /// [mask] cuts the surface out, for a material with an alpha mask.
  /// [displacement] moves the surface by a height map, and needs [normals] and
  /// [texCoords].
  ///
  /// [trianglesPerCluster] is the most triangles in a cluster, up to 128.
  /// [clustersPerGroup] is how many neighbors are simplified together.
  static Future<VirtualGeometry> bake({
    required Float32List positions,
    required List<int> indices,
    Float32List? normals,
    Float32List? texCoords,
    Float32List? texCoords1,
    Float32List? colors,
    Float32List? tangents,
    double? fallbackError,
    VirtualGeometryMask? mask,
    SurfaceDisplacement? displacement,
    int trianglesPerCluster = 128,
    int clustersPerGroup = 8,
  }) async {
    final (mesh, packed) = await compute(
      bakeClusterJob,
      bakeRequest(
        positions: positions,
        indices: indices,
        normals: normals,
        texCoords: texCoords,
        texCoords1: texCoords1,
        colors: colors,
        tangents: tangents,
        displacement: displacement,
        trianglesPerCluster: trianglesPerCluster,
        clustersPerGroup: clustersPerGroup,
      ),
      debugLabel: 'virtual geometry bake',
    );
    return VirtualGeometry.fromClusterMesh(
      mesh,
      packed: packed,
      fallbackError: fallbackError,
      mask: mask,
    );
  }

  /// Checks the arguments of a bake and packs them.
  @internal
  static ClusterBakeRequest bakeRequest({
    required Float32List positions,
    required List<int> indices,
    required Float32List? normals,
    required Float32List? texCoords,
    required Float32List? texCoords1,
    required Float32List? colors,
    required Float32List? tangents,
    required int trianglesPerCluster,
    required int clustersPerGroup,
    Uint32List? influences,
    ClusterMorphs? morphs,
    SurfaceDisplacement? displacement,
  }) {
    _checkArrays(
      positions: positions,
      indices: indices,
      normals: normals,
      texCoords: texCoords,
      texCoords1: texCoords1,
      colors: colors,
      tangents: tangents,
    );
    RangeError.checkValueInInterval(
      trianglesPerCluster,
      1,
      128,
      'trianglesPerCluster',
    );
    RangeError.checkValueInInterval(
      clustersPerGroup,
      2,
      64,
      'clustersPerGroup',
    );
    if (displacement != null && (normals == null || texCoords == null)) {
      throw ArgumentError('displacement needs normals and texCoords');
    }
    return ClusterBakeRequest(
      positions: positions,
      indices: indices is Uint32List ? indices : Uint32List.fromList(indices),
      uvs: texCoords,
      uvs1: texCoords1,
      colors: colors,
      tangents: tangents,
      normals: normals,
      influences: influences,
      morphs: morphs,
      displacement: displacement,
      maxTrianglesPerCluster: trianglesPerCluster,
      maxClustersPerGroup: clustersPerGroup,
    );
  }

  /// Bakes leaves, needles or grass, which are too loose for [bake] to simplify,
  /// on another isolate where there are any.
  ///
  /// From afar the leaves merge and then turn into voxels, so a crown stays as
  /// dense at any distance. See [FoliageOptions] for how. The arrays are those of
  /// [bake], and the material should be double-sided. Bake a trunk with [bake].
  ///
  /// With [placements] the arrays are one twig, which is stored once and stands
  /// at each of them:
  ///
  /// ```dart
  /// final crown = await VirtualGeometry.bakeFoliage(
  ///   positions: twig.positions,
  ///   normals: twig.normals,
  ///   indices: twig.indices,
  ///   placements: [for (final branch in branches) branch.transform],
  /// );
  /// scene.add(Node(mesh: Mesh(crown, leafMaterial)));
  /// ```
  ///
  /// Triangles that share vertices are one leaf, unless [leafOfTriangle] numbers
  /// them. [stemOfTriangle] marks those that are no leaves, which are dropped
  /// from afar. [exposureOfTriangle] says from 0 to 1 how much of each can be
  /// seen from outside, for every placement in turn, so that hidden ones are not
  /// kept from afar.
  ///
  /// [placementShades] multiply the colors of each placement, such as by how
  /// deep it lies in the crown.
  ///
  /// [mask] cuts the leaves out, and [leafCoverage] is the share of their
  /// triangles it leaves, which is measured from [mask] when omitted. A voxel
  /// takes its color from the middle of a leaf's texture.
  ///
  /// The simplified mesh has at most about [fallbackTriangles], as fewer, larger
  /// leaves. It has to hold where clusters are not drawn.
  static Future<VirtualGeometry> bakeFoliage({
    required Float32List positions,
    required List<int> indices,
    Float32List? normals,
    Float32List? texCoords,
    Float32List? colors,
    List<int>? leafOfTriangle,
    List<bool>? stemOfTriangle,
    Float32List? exposureOfTriangle,
    List<vm.Matrix4>? placements,
    List<double>? placementShades,
    VirtualGeometryMask? mask,
    double? leafCoverage,
    int fallbackTriangles = 20000,
    FoliageOptions options = const FoliageOptions(),
  }) async {
    _checkArrays(
      positions: positions,
      indices: indices,
      normals: normals,
      texCoords: texCoords,
      colors: colors,
    );
    options.validate();
    final triangles = indices.length ~/ 3;
    final count = placements?.length ?? 1;
    if (count == 0) {
      throw ArgumentError('placements must not be empty');
    }
    if (leafOfTriangle != null && leafOfTriangle.length != triangles) {
      throw ArgumentError('leafOfTriangle must hold a leaf per triangle');
    }
    for (final leaf in leafOfTriangle ?? const <int>[]) {
      RangeError.checkValueInInterval(leaf, 0, triangles, 'leafOfTriangle');
    }
    if (stemOfTriangle != null && stemOfTriangle.length != triangles) {
      throw ArgumentError('stemOfTriangle must hold a value per triangle');
    }
    if (exposureOfTriangle != null &&
        exposureOfTriangle.length != triangles * count) {
      throw ArgumentError(
        'exposureOfTriangle must hold a value per triangle of each placement',
      );
    }
    if (placementShades != null &&
        (placements == null || placementShades.length != count)) {
      throw ArgumentError('placementShades must hold a value per placement');
    }
    if (mask != null && texCoords == null) {
      throw ArgumentError('a mask needs texCoords');
    }
    if (leafCoverage != null && !(leafCoverage > 0.0 && leafCoverage <= 1.0)) {
      throw ArgumentError.value(
        leafCoverage,
        'leafCoverage',
        'must be above 0 and at most 1',
      );
    }
    RangeError.checkNotNegative(fallbackTriangles, 'fallbackTriangles');
    Float32List? transforms;
    if (placements != null) {
      transforms = Float32List(count * 16);
      for (final (i, placement) in placements.indexed) {
        if (placement.determinant() == 0.0) {
          throw ArgumentError.value(
            placement,
            'placements',
            'must be invertible',
          );
        }
        transforms.setAll(i * 16, placement.storage);
      }
    }
    final baked = await compute(
      bakeFoliageJob,
      FoliageBakeRequest(
        positions: positions,
        indices: indices is Uint32List ? indices : Uint32List.fromList(indices),
        normals: normals,
        uvs: texCoords,
        colors: colors,
        leafOfTriangle: leafOfTriangle == null
            ? null
            : Uint32List.fromList(leafOfTriangle),
        stemOfTriangle: stemOfTriangle == null
            ? null
            : Uint8List.fromList([
                for (final isStem in stemOfTriangle) isStem ? 1 : 0,
              ]),
        exposureOfTriangle: exposureOfTriangle,
        placements: transforms,
        shades: placements == null
            ? null
            : placementShades == null
            ? (Float32List(count)..fillRange(0, count, 1))
            : Float32List.fromList(placementShades),
        options: options,
        leafCoverage:
            leafCoverage ??
            math.max(mask?._coverageOf(texCoords!, indices) ?? 1.0, 1 / 255),
        fallbackTriangles: fallbackTriangles,
      ),
      debugLabel: 'virtual geometry foliage bake',
    );
    return VirtualGeometry._foliage(
      mesh: baked.mesh,
      packed: baked.packed,
      assembly: baked.assembly,
      packedPart: baked.packedPart,
      fallback: baked.fallback,
      fallbackError: baked.fallbackError,
      mask: mask,
    );
  }

  VirtualGeometry._foliage({
    required ClusterMesh mesh,
    required ClusterSubMesh fallback,
    required double fallbackError,
    PackedClusterMesh? packed,
    ClusterAssembly? assembly,
    PackedClusterMesh? packedPart,
    VirtualGeometryMask? mask,
  }) : this._(
         isFoliage: true,
         clusterMesh: mesh,
         packed: packed,
         assembly: assembly,
         packedPart: packedPart,
         fallback: fallback,
         bounds: mesh.bounds,
         fallbackError: fallbackError,
         mask: mask,
         sourceTriangleCount: assembly == null
             ? mesh.sourceTriangleCount
             : assembly.part.sourceTriangleCount * assembly.length,
         clusterCount:
             mesh.clusters.length +
             (assembly == null
                 ? 0
                 : assembly.part.clusters.length * assembly.length),
       );

  static void _checkArrays({
    required Float32List positions,
    required List<int> indices,
    Float32List? normals,
    Float32List? texCoords,
    Float32List? texCoords1,
    Float32List? colors,
    Float32List? tangents,
  }) {
    if (positions.length % 3 != 0) {
      throw ArgumentError(
        'positions has ${positions.length} floats; expected a multiple of '
        'three (one vec3 per vertex)',
      );
    }
    if (indices.isEmpty || indices.length % 3 != 0) {
      throw ArgumentError(
        'indices has ${indices.length} entries; expected three per triangle',
      );
    }
    final vertexCount = positions.length ~/ 3;
    if (normals != null && normals.length != positions.length) {
      throw ArgumentError('normals must hold three floats per vertex');
    }
    if (texCoords != null && texCoords.length != vertexCount * 2) {
      throw ArgumentError('texCoords must hold two floats per vertex');
    }
    if (texCoords1 != null && texCoords1.length != vertexCount * 2) {
      throw ArgumentError('texCoords1 must hold two floats per vertex');
    }
    if (tangents != null && tangents.length != vertexCount * 4) {
      throw ArgumentError('tangents must hold four floats per vertex');
    }
    if (colors != null && colors.length != vertexCount * 4) {
      throw ArgumentError('colors must hold four floats per vertex');
    }
    for (final index in indices) {
      RangeError.checkValueInInterval(index, 0, vertexCount - 1, 'indices');
    }
  }

  final ClusterMesh? _clusterMesh;
  PackedClusterMesh? _packed;
  PackedClusterMesh? _packedPart;

  // The simplified mesh of foliage, which cannot be cut from its clusters.
  final ClusterSubMesh? _foliageFallback;

  /// The part placed many times that [clusterMesh] stands for from afar, or
  /// null.
  @internal
  @override
  final ClusterAssembly? assembly;

  /// The clusters of every level, or null when they are streamed.
  @internal
  ClusterMesh? get clusterMesh => _clusterMesh;

  /// Where the clusters are loaded from, or null when all are in memory.
  @internal
  @override
  final VirtualGeometryStream? stream;

  /// The clusters as the tables take them, for a mesh that is not streamed.
  /// Packing takes long, so it is kept for when the mesh joins a scene again.
  @internal
  @override
  PackedClusterMesh get packed =>
      _packed ??= PackedClusterMesh.pack(_clusterMesh!).offHeap();

  /// As [packed], for the part of an [assembly].
  @internal
  @override
  PackedClusterMesh get packedPart =>
      _packedPart ??= PackedClusterMesh.pack(assembly!.part).offHeap();

  @internal
  @override
  ClusterSkin? get skin => null;

  @internal
  @override
  ClusterMorphs? get morphs => null;

  /// For a streamed mesh, or the part of streamed foliage. [rayMesh] serves the
  /// others.
  @internal
  @override
  ClusterRays? get rays => switch (stream) {
    // The part is close to the leaves even without its finer pages.
    VirtualGeometryStream(:final part?) => _rays ??= ClusterRays.ofStream(part),
    final stream?
        when _foliageFallback == null &&
            (stream.hasFinerPages || stream.mesh.pages.length == 1) =>
      _rays ??= ClusterRays.ofStream(stream),
    _ => null,
  };
  ClusterRays? _rays;

  /// How far the simplified mesh may lie from the full one, in local units.
  /// Infinite for foliage of which it has only some of the leaves.
  final double fallbackError;

  /// The cutout of the surface, or null when it has none.
  @override
  final VirtualGeometryMask? mask;

  /// The triangles at full detail.
  final int sourceTriangleCount;

  /// The clusters of every level together.
  @internal
  @override
  final int clusterCount;

  /// How far the mesh that traced lighting sees may lie from the full one, in
  /// local units, or null for the simplified mesh.
  ///
  /// More makes the lighting faster to trace and set up, and takes less memory.
  /// Less keeps shapes that are smaller than [fallbackError]. Foliage and
  /// streamed meshes are always traced as their simplified mesh, so for those it
  /// throws a [StateError].
  double? get tracedError => _tracedError;
  double? _tracedError;
  set tracedError(double? value) {
    if (value != null) {
      if (!(value >= 0.0)) {
        throw ArgumentError.value(value, 'tracedError', 'must not be negative');
      }
      if (_clusterMesh == null || _foliageFallback != null) {
        throw StateError(
          'Foliage and streamed meshes have no other mesh to trace.',
        );
      }
    }
    _tracedError = value;
  }

  /// A height map that moves the surface in and out while clusters are drawn, or
  /// null.
  ///
  /// Triangles are split on the GPU until they are about
  /// `VirtualGeometrySettings.displacementPixels` wide, up to 128 times along an
  /// edge, in views and in virtual shadow maps. That takes the memory of the map
  /// alone, however often it repeats. Give a terrain triangles that are at most
  /// 128 times as large as the detail that has to show up close.
  ///
  /// Vertices move along their normals, so the surface opens where two normals
  /// meet at an edge, and where the texture coordinates jump unless the map
  /// repeats there. Raycasts, traced lighting, and what draws the simplified
  /// mesh do not see it. Where those matter, bake it with [bake] instead.
  ///
  /// It needs normals and texture coordinates. Foliage cannot have one and
  /// throws a [StateError].
  SurfaceDisplacement? get displacement => _displacement;
  SurfaceDisplacement? _displacement;
  set displacement(SurfaceDisplacement? value) {
    if (identical(value, _displacement)) return;
    if (value != null && _foliageFallback != null) {
      throw StateError('Foliage cannot be displaced.');
    }
    heightMap = value == null
        ? null
        : (map: value, pixelsPerUnit: _pixelsPerUnit(value));
    _displacement = value;
    final still = _stillBounds;
    final grown = vm.Vector3.all(value?.reach ?? 0);
    final bounds = vm.Aabb3.minMax(still.min - grown, still.max + grown);
    setLocalBounds(
      bounds,
      vm.Sphere.centerRadius(
        bounds.center,
        (bounds.max - bounds.min).length / 2,
      ),
    );
  }

  late final vm.Aabb3 _stillBounds = vm.Aabb3.copy(localBounds!);

  @internal
  @override
  ({SurfaceDisplacement map, double pixelsPerUnit})? heightMap;

  // The mean over the surface.
  double _pixelsPerUnit(SurfaceDisplacement map) {
    final mesh = extractMeshData();
    final positions = mesh.positions, uvs = mesh.texCoords;
    final indices = mesh.indices;
    if (uvs == null || mesh.normals == null || indices == null) {
      throw StateError('Needs normals and texture coordinates.');
    }
    var area = 0.0, pixels = 0.0;
    final a = vm.Vector3.zero(), b = vm.Vector3.zero(), c = vm.Vector3.zero();
    for (var i = 0; i + 2 < indices.length; i += 3) {
      final u = indices[i], v = indices[i + 1], w = indices[i + 2];
      a.copyFromArray(positions, u * 3);
      b
        ..copyFromArray(positions, v * 3)
        ..sub(a);
      c
        ..copyFromArray(positions, w * 3)
        ..sub(a);
      area += b.cross(c).length;
      pixels +=
          ((uvs[v * 2] - uvs[u * 2]) * (uvs[w * 2 + 1] - uvs[u * 2 + 1]) -
                  (uvs[v * 2 + 1] - uvs[u * 2 + 1]) * (uvs[w * 2] - uvs[u * 2]))
              .abs();
    }
    if (!(area > 0.0)) return 1;
    return math.sqrt(pixels / area * map.width * map.height) * map.repeat;
  }

  /// The mesh for [tracedError].
  @internal
  MeshData extractTracedMeshData() {
    final error = _tracedError;
    if (error == null) return extractMeshData();
    final mesh = _clusterMesh!.cut(error);
    return MeshData(
      vertexCount: mesh.positions.length ~/ 3,
      positions: mesh.positions,
      normals: mesh.normals,
      texCoords: mesh.uvs,
      indices: mesh.indices,
    );
  }

  /// The mesh a ray is tested against and the tree to find its clusters with,
  /// or null when the finest clusters are not in memory.
  @internal
  (ClusterMesh, ClusterRayTree)? get rayMesh {
    final mesh = assembly?.part ?? _clusterMesh;
    if (mesh == null) return null;
    return (mesh, _rayTree ??= ClusterRayTree.overClusters(mesh));
  }

  ClusterRayTree? _rayTree;

  /// The matrices a part is placed at, a tree over them, and the triangles of
  /// the part, or null without one.
  @internal
  ({Float32List matrices, ClusterRayTree tree, int partTriangles})?
  get rayPlacements {
    if (_rayPlacements case final placements?) return placements;
    final assembly = this.assembly, streamed = stream?.assembly;
    final Float32List matrices;
    final int partTriangles;
    final vm.Aabb3 bounds;
    if (assembly != null) {
      matrices = assembly.placements;
      partTriangles = assembly.part.sourceTriangleCount;
      final Aabb3(:min, :max) = assembly.part.bounds;
      bounds = vm.Aabb3.minMax(
        vm.Vector3(min.x, min.y, min.z),
        vm.Vector3(max.x, max.y, max.z),
      );
    } else if (streamed != null) {
      matrices = streamed.placements;
      partTriangles = streamed.part.packed.sourceTriangles;
      final row = streamed.part.packed.row;
      bounds = vm.Aabb3.centerAndHalfExtents(
        vm.Vector3(row[8], row[9], row[10]),
        vm.Vector3.all(row[11]),
      );
    } else {
      return null;
    }
    return _rayPlacements = (
      matrices: matrices,
      tree: ClusterRayTree.overPlacements(matrices, bounds),
      partTriangles: partTriangles,
    );
  }

  ({Float32List matrices, ClusterRayTree tree, int partTriangles})?
  _rayPlacements;

  /// Whether the finer clusters are loaded as views need them.
  bool get isStreamed => stream != null;

  /// The clusters of every level, for [VirtualGeometry.fromBytes]. The [mask]
  /// is not in it. Throws a [StateError] for a streamed mesh.
  Uint8List toBytes() => _foliageFallback != null
      ? FoliageCodec.encode((
          mesh: _wholeMesh,
          assembly: assembly,
          fallback: _foliageFallback,
          fallbackError: fallbackError,
        ))
      : ClusterMeshCodec.encode([_wholeMesh]);

  /// Splits the mesh into files for [open], on another isolate where there are
  /// any, and returns them by name. Throws a [StateError] for a streamed mesh.
  ///
  /// `index` holds what is always in memory: about 150 bytes for each cluster and
  /// 90 for each placement, the simplified mesh, and the coarsest clusters. The others are pages of
  /// about [pageBytes]. Smaller ones follow the view more closely, and larger ones
  /// make fewer files. The [mask] is not in them.
  Future<Map<String, Uint8List>> encodePages({
    int pageBytes = defaultPageBytes,
  }) {
    RangeError.checkValueInInterval(pageBytes, 4096, 1 << 24, 'pageBytes');
    return compute(
      encodeClusterPagesJob,
      ClusterPagesRequest(
        _wholeMesh,
        pageBytes: pageBytes,
        fallbackError: fallbackError,
        foliageFallback: _foliageFallback,
        assembly: assembly,
      ),
      debugLabel: 'virtual geometry pages',
    );
  }

  /// What [encodePages] aims for by default.
  static const int defaultPageBytes = 128 << 10;

  ClusterMesh get _wholeMesh =>
      _clusterMesh ?? (throw StateError('A streamed mesh is already split.'));
}
