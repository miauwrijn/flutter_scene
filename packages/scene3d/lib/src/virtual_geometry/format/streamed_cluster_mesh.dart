import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/format/packed_cluster_mesh.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';

/// A page of a [StreamedClusterMesh].
class ClusterPage {
  const ClusterPage({
    required this.vertexCount,
    required this.triangleCount,
    required this.brickCount,
    required this.morphCount,
    required this.parents,
  });

  final int vertexCount;
  final int triangleCount;

  /// The bricks of its voxels, which lie after its triangles in memory.
  final int brickCount;

  /// The entries of its morphs, which come last and take as much room as a
  /// triangle each.
  final int morphCount;

  /// The triangles that would take as much room as it does.
  int get triangleRoom =>
      triangleCount +
      brickCount * VirtualGeometryTables.brickTriangles +
      morphCount;

  /// Whether it stands for placements of a [StreamedAssembly], and has no
  /// geometry and no file.
  bool get isEmpty => vertexCount == 0;

  /// The pages of the clusters this page replaces. It may only be in memory
  /// while they are.
  final List<int> parents;
}

/// A [PackedClusterMesh] whose geometry is split into pages, of which only some
/// need to be in memory.
///
/// Clusters that were simplified together are always in the same page, so
/// neighbors change level together whichever pages are missing. Page 0 has the
/// coarsest clusters and always stays. Pages of coarser levels come first.
class StreamedClusterMesh {
  StreamedClusterMesh({
    required this.packed,
    required this.pages,
    required this.pageOf,
    required this.finerPageOf,
    required this.hasSecondUvs,
    required this.hasInfluences,
  });

  /// Splits [mesh] into pages of about [pageBytes].
  ///
  /// With the [partGroups] of a [ClusterAssembly] whose placements [mesh] stands
  /// for, pages without geometry follow, one for each group of them. Placements
  /// are drawn while theirs is in memory, which takes all of the clusters that
  /// replace them. The result then has the page of each placement, or 0 for one
  /// that is always drawn.
  static ({
    StreamedClusterMesh mesh,
    List<PackedClusterPage> pages,
    Uint32List pageOfPlacement,
  })
  split(ClusterMesh mesh, {required int pageBytes, Float32List? partGroups}) {
    final clusters = mesh.clusters, groups = mesh.groups;
    final trianglesPerPage = math.max(1, pageBytes ~/ _triangleBytes);
    int trianglesOf(int group) {
      var n = 0;
      final first = groups.clusterStart[group];
      for (var i = first; i < first + groups.clusterCount[group]; i++) {
        n += clusters.indexCount[groups.clusters[i]] ~/ 3;
      }
      return n;
    }

    // The coarsest whole levels that fit a page, and what no group replaces.
    final isGrouped = List.filled(clusters.length, false);
    for (final c in groups.clusters) {
      isGrouped[c] = true;
    }
    final root = [
      for (var c = 0; c < clusters.length; c++)
        if (!isGrouped[c]) c,
    ];
    var rootTriangles = 0;
    for (final c in root) {
      rootTriangles += clusters.indexCount[c] ~/ 3;
    }
    final byLevel = List.generate(mesh.levels, (_) => <int>[]);
    for (var g = 0; g < groups.length; g++) {
      byLevel[groups.level[g] - mesh.residentLevel].add(g);
    }
    var level = mesh.levels - 1;
    for (; level >= 0; level--) {
      final added = byLevel[level].fold(0, (sum, g) => sum + trianglesOf(g));
      if (rootTriangles + added > trianglesPerPage) break;
      rootTriangles += added;
      for (final g in byLevel[level]) {
        root.addAll(_membersOf(mesh, g));
      }
    }

    final contents = [root];
    final groupsOf = [<int>[]];
    for (; level >= 0; level--) {
      var room = 0;
      for (final g in _nearOrder(mesh, byLevel[level])) {
        final n = trianglesOf(g);
        if (n > room) {
          contents.add([]);
          groupsOf.add([]);
          room = trianglesPerPage;
        }
        room -= n;
        contents.last.addAll(_membersOf(mesh, g));
        groupsOf.last.add(g);
      }
    }

    final pageOf = Uint32List(clusters.length);
    final finerPageOf = Uint32List(clusters.length);
    for (var page = 1; page < contents.length; page++) {
      for (final c in contents[page]) {
        pageOf[c] = page;
      }
      for (final g in groupsOf[page]) {
        for (final c in _outputsOf(mesh, g)) {
          finerPageOf[c] = page;
        }
      }
    }
    final (packed, pages) = PackedClusterMesh.packPages(mesh, contents);
    final (:pageOfPlacement, :clustersOfGroup) = _placementPages(
      mesh,
      partGroups ?? Float32List(0),
      firstPage: pages.length,
    );
    for (final (i, group) in clustersOfGroup.indexed) {
      for (final c in group) {
        finerPageOf[c] = pages.length + i;
      }
    }
    List<int> pagesOf(Iterable<int> clusters) => {
      for (final c in clusters)
        if (pageOf[c] != 0) pageOf[c],
    }.toList()..sort();
    return (
      mesh: StreamedClusterMesh(
        packed: packed,
        pages: [
          for (final (page, geometry) in pages.indexed)
            ClusterPage(
              vertexCount: geometry.vertices.length ~/ 5,
              triangleCount: geometry.triangles.length ~/ 2,
              brickCount:
                  geometry.bricks.length ~/ VirtualGeometryTables.brickWords,
              morphCount: geometry.morphs.length ~/ ClusterMorphs.entryWords,
              parents: pagesOf(
                groupsOf[page].expand((g) => _outputsOf(mesh, g)),
              ),
            ),
          for (final group in clustersOfGroup)
            ClusterPage(
              vertexCount: 0,
              triangleCount: 0,
              brickCount: 0,
              morphCount: 0,
              parents: pagesOf(group),
            ),
        ],
        pageOf: pageOf,
        finerPageOf: finerPageOf,
        hasSecondUvs: mesh.uvs1 != null,
        hasInfluences: mesh.influences != null,
      ),
      pages: pages,
      pageOfPlacement: pageOfPlacement,
    );
  }

  // The page of each placement from [firstPage] on, and the clusters that replace
  // the placements of each of those pages.
  static ({Uint32List pageOfPlacement, List<List<int>> clustersOfGroup})
  _placementPages(
    ClusterMesh mesh,
    Float32List partGroups, {
    required int firstPage,
  }) {
    final count = partGroups.length ~/ 5;
    final pageOfPlacement = Uint32List(count);
    final clusters = mesh.clusters;
    // Clusters have the sphere and error of what they were simplified from.
    final byGroup = <(double, double, double, double, double), List<int>>{};
    if (count > 0) {
      for (var c = 0; c < clusters.length; c++) {
        if (clusters.level[c] != mesh.residentLevel) continue;
        final s = clusters.lodSphere;
        final key = (
          s[c * 4], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3], //
          clusters.lodError[c],
        );
        (byGroup[key] ??= []).add(c);
      }
    }
    final pages = <List<int>, int>{};
    for (var k = 0; k < count; k++) {
      final g = partGroups, o = k * 5;
      final group = byGroup[(g[o], g[o + 1], g[o + 2], g[o + 3], g[o + 4])];
      if (group == null) continue;
      pageOfPlacement[k] = pages[group] ??= firstPage + pages.length;
    }
    return (
      pageOfPlacement: pageOfPlacement,
      clustersOfGroup: pages.keys.toList(),
    );
  }

  // What a triangle takes with its share of the vertices, of which a mesh has
  // about 0.7 to a triangle once it is in clusters.
  static const int _triangleBytes = 24;

  static Iterable<int> _membersOf(ClusterMesh mesh, int group) {
    final g = mesh.groups, first = g.clusterStart[group];
    return Uint32List.sublistView(
      g.clusters,
      first,
      first + g.clusterCount[group],
    );
  }

  static Iterable<int> _outputsOf(ClusterMesh mesh, int group) {
    final g = mesh.groups, first = g.outputStart[group];
    return Uint32List.sublistView(
      g.outputs,
      first,
      first + g.outputCount[group],
    );
  }

  // [groups] along a curve that keeps neighbors together, since a view needs
  // the ones near each other at once.
  static List<int> _nearOrder(ClusterMesh mesh, List<int> groups) {
    final lo = mesh.bounds.min, size = mesh.bounds.max - mesh.bounds.min;
    final extent = math.max(math.max(size.x, size.y), math.max(size.z, 1e-12));
    final sphere = mesh.groups.sphere;
    int codeOf(int g) {
      var code = 0;
      for (var k = 0; k < 3; k++) {
        final at = ((sphere[g * 4 + k] - lo[k]) / extent * 1023).round().clamp(
          0,
          1023,
        );
        for (var bit = 0; bit < 10; bit++) {
          code |= ((at >> bit) & 1) << (bit * 3 + k);
        }
      }
      return code;
    }

    final codes = {for (final g in groups) g: codeOf(g)};
    return [...groups]..sort((a, b) {
      final order = codes[a]!.compareTo(codes[b]!);
      return order != 0 ? order : a.compareTo(b);
    });
  }

  /// The mesh without vertices or triangles. Those of a cluster count from the
  /// start of its page.
  final PackedClusterMesh packed;

  final List<ClusterPage> pages;

  /// For each cluster the page it is in.
  final Uint32List pageOf;

  /// For each cluster the page of the finer clusters it stands for, or 0 when
  /// there are none or they always stay in memory.
  final Uint32List finerPageOf;

  /// Whether the pages have a second texture channel.
  final bool hasSecondUvs;

  /// Whether joints move the pages.
  final bool hasInfluences;

  /// The clusters that are drawn differently once [page] comes or goes.
  List<int> clustersOf(int page) => _clustersOf[page];

  late final List<List<int>> _clustersOf = () {
    final out = [for (final _ in pages) <int>[]];
    for (var c = 0; c < pageOf.length; c++) {
      out[pageOf[c]].add(c);
      if (finerPageOf[c] != 0) out[finerPageOf[c]].add(c);
    }
    return out;
  }();
}
