/// What a bake did, and in particular whether it stopped early.
class ClusterBakeReport {
  ClusterBakeReport({
    required this.sourceTriangles,
    required this.droppedTriangles,
    required this.trianglesPerLevel,
    required this.clustersPerLevel,
    required this.errorPerLevel,
    required this.stalled,
  });

  /// Triangles handed in, and the degenerates welding threw away.
  final int sourceTriangles;
  final int droppedTriangles;

  final List<int> trianglesPerLevel;
  final List<int> clustersPerLevel;
  final List<double> errorPerLevel;

  /// True when the loop stopped because a level would not shrink, rather than
  /// because it reached the root. The honest signal that the input is soup.
  final bool stalled;

  int get levels => trianglesPerLevel.length;

  /// Triangles at the coarsest level as a share of the source.
  double get coarsestShare =>
      sourceTriangles == 0 ? 0 : trianglesPerLevel.last / sourceTriangles;

  @override
  String toString() {
    final b = StringBuffer(
      'cluster bake: $sourceTriangles tris, $levels levels'
      '${stalled ? ' (stalled)' : ''}, dropped $droppedTriangles\n',
    );
    for (var l = 0; l < levels; l++) {
      b.writeln(
        '  L$l: ${trianglesPerLevel[l]} tris, ${clustersPerLevel[l]} clusters, '
        'error ${errorPerLevel[l].toStringAsFixed(4)}',
      );
    }
    return b.toString();
  }
}
