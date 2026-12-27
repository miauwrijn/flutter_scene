import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/bake/cluster_baker.dart';
import 'package:scene3d/src/virtual_geometry/bake/displace_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/skin_influences.dart';
import 'package:scene3d/src/virtual_geometry/format/streamed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene3d/src/virtual_geometry/format/skinned_fallback.dart';
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';
import 'package:vector_math/vector_math_64.dart' show Aabb3;

/// One bake, packaged to cross an isolate boundary.
///
/// Everything in it is a typed array or a number, which is what makes it cheap
/// to send: the geometry is copied once on the way out and the result once on the
/// way back, with no re-encoding in between.
class ClusterBakeRequest {
  const ClusterBakeRequest({
    required this.positions,
    required this.indices,
    this.uvs,
    this.uvs1,
    this.colors,
    this.tangents,
    this.normals,
    this.influences,
    this.morphs,
    this.displacement,
    this.lockOpenEdges = true,
    this.partOfTriangle,
    this.maxTrianglesPerCluster = 128,
    this.maxClustersPerGroup = 8,
    this.componentMerge = 0,
    this.errorBudget = 0.5,
  });

  final Float32List positions;
  final Uint32List indices;
  final Float32List? uvs;
  final Float32List? uvs1;
  final Float32List? colors;
  final Float32List? tangents;
  final Float32List? normals;

  /// The joints of each vertex as [SkinInfluences.pack] returns them, or null.
  final Uint32List? influences;

  /// How morph targets move each vertex, or null. It needs [influences].
  final ClusterMorphs? morphs;

  /// Moves the surface first. It needs [normals] and [uvs].
  final SurfaceDisplacement? displacement;
  final bool lockOpenEdges;
  final Uint32List? partOfTriangle;
  final int maxTrianglesPerCluster;
  final int maxClustersPerGroup;
  final double componentMerge;
  final double errorBudget;
}

/// The entry point of a bake for `compute`, which on the web runs on the
/// calling thread. It packs the result too, which would hold up a frame later.
(ClusterMesh, PackedClusterMesh) bakeClusterJob(ClusterBakeRequest request) {
  final mesh = _bake(request);
  return (mesh, PackedClusterMesh.pack(mesh));
}

/// Bakes a mesh straight to the files of `VirtualGeometry.open`.
Map<String, Uint8List> bakeClusterPages(
  ClusterBakeRequest request, {
  required int pageBytes,
  double? fallbackError,
}) {
  final mesh = _bake(request);
  return encodeClusterPagesJob(
    ClusterPagesRequest(
      mesh,
      pageBytes: pageBytes,
      fallbackError: fallbackError ?? mesh.defaultFallbackError,
    ),
  );
}

ClusterMesh _bake(ClusterBakeRequest request) {
  final mesh = _bakeSurface(_displaced(request));
  final influences = request.influences;
  if (influences == null) return mesh;
  final from = SkinInfluences.nearest(
    mesh.positions,
    mesh.normals,
    sourcePositions: request.positions,
    sourceNormals: request.normals,
  );
  return mesh.withSkin(
    SkinInfluences.gather(influences, from),
    request.morphs?.gather(from),
  );
}

ClusterBakeRequest _displaced(ClusterBakeRequest request) {
  final displacement = request.displacement;
  if (displacement == null) return request;
  final mesh = displaceMesh(
    displacement,
    positions: request.positions,
    indices: request.indices,
    normals: request.normals!,
    uvs: request.uvs!,
    uvs1: request.uvs1,
    colors: request.colors,
    tangents: request.tangents,
  );
  return ClusterBakeRequest(
    positions: mesh.positions,
    indices: mesh.indices,
    normals: mesh.normals,
    uvs: mesh.uvs,
    uvs1: mesh.uvs1,
    colors: mesh.colors,
    tangents: mesh.tangents,
    lockOpenEdges: request.lockOpenEdges,
    maxTrianglesPerCluster: request.maxTrianglesPerCluster,
    maxClustersPerGroup: request.maxClustersPerGroup,
    componentMerge: request.componentMerge,
    errorBudget: request.errorBudget,
  );
}

ClusterMesh _bakeSurface(ClusterBakeRequest request) => bakeClusterMesh(
  request.positions,
  request.indices,
  uvs: request.uvs,
  uvs1: request.uvs1,
  colors: request.colors,
  tangents: request.tangents,
  normals: request.normals,
  lockOpenEdges: request.lockOpenEdges,
  partOfTriangle: request.partOfTriangle,
  maxTrianglesPerCluster: request.maxTrianglesPerCluster,
  maxClustersPerGroup: request.maxClustersPerGroup,
  componentMerge: request.componentMerge,
  errorBudget: request.errorBudget,
).mesh;

/// What [encodeClusterPagesJob] splits into files.
class ClusterPagesRequest {
  const ClusterPagesRequest(
    this.mesh, {
    required this.pageBytes,
    required this.fallbackError,
    this.poseBounds,
    this.foliageFallback,
    this.assembly,
  });

  final ClusterMesh mesh;
  final int pageBytes;
  final double fallbackError;

  /// Around every pose of a character, or null.
  final Aabb3? poseBounds;

  /// The simplified mesh of foliage, or null for a mesh that is cut from its
  /// clusters.
  final ClusterSubMesh? foliageFallback;

  /// What [mesh] stands for from afar, or null.
  final ClusterAssembly? assembly;
}

/// The entry point of `VirtualGeometry.encodePages` for `compute`.
Map<String, Uint8List> encodeClusterPagesJob(ClusterPagesRequest request) {
  final mesh = request.mesh, assembly = request.assembly;
  final far = StreamedClusterMesh.split(
    mesh,
    pageBytes: request.pageBytes,
    partGroups: assembly?.partGroups,
  );
  final part = assembly == null
      ? null
      : StreamedClusterMesh.split(assembly.part, pageBytes: request.pageBytes);
  final fallback = request.foliageFallback ?? mesh.cut(request.fallbackError);
  return {
    kVirtualGeometryIndexName: VirtualGeometryIndex(
      mesh: far.mesh,
      rootPage: far.pages.first,
      fallback: fallback,
      isFoliage: request.foliageFallback != null,
      skin: mesh.influences == null
          ? null
          : SkinnedFallback.of(mesh, fallback, poseBounds: request.poseBounds),
      assembly: assembly == null
          ? null
          : StreamedAssembly(
              part: part!.mesh,
              rootPage: part.pages.first,
              placements: assembly.placements,
              shades: assembly.shades,
              partGroups: assembly.partGroups,
              pageOfPlacement: far.pageOfPlacement,
            ),
      fallbackError: request.fallbackError,
      bounds: mesh.bounds,
    ).encode(),
    for (final (page, geometry) in far.pages.indexed.skip(1))
      '$page': VirtualGeometryIndex.encodePage(geometry),
    if (part != null)
      for (final (page, geometry) in part.pages.indexed.skip(1))
        '$kVirtualGeometryPartPrefix$page': VirtualGeometryIndex.encodePage(
          geometry,
        ),
  };
}
