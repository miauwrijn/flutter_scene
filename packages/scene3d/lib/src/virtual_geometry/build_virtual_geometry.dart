import 'dart:io';
import 'dart:typed_data';

import 'package:hooks/hooks.dart';

import 'package:scene_core/src/generated_assets/generated_assets.dart';

import '../generated_assets/generated_tree.dart';
import '../importer/build_cache.dart';
import '../importer/constants.dart';
import '../importer/gltf.dart';
import 'bake/cluster_bake_job.dart';
import 'bake/foliage_bake_job.dart';
import 'virtual_geometry_input.dart';

export 'foliage_options.dart' show FoliageOptions;
export 'virtual_geometry_input.dart' show VirtualGeometryInput;

const String _extension = '.fsvg';

/// Splits large meshes into pages an app streams with `loadVirtualGeometry`.
///
/// Every level of detail is made here, and the files go into the app's
/// `flutter_scene_generated/` directory. A mesh is baked again only when its
/// source or settings change.
///
/// Call this from a consuming app's `hook/build.dart`:
///
/// ```dart
/// import 'package:hooks/hooks.dart';
/// import 'package:flutter_scene/build_hooks.dart';
///
/// void main(List<String> args) {
///   build(args, (config, output) async {
///     buildVirtualGeometry(
///       buildInput: config,
///       buildOutput: output,
///       meshes: [VirtualGeometryInput(name: 'cliff', source: 'models/cliff.glb')],
///     );
///   });
/// }
/// ```
///
/// Keep the source models out of the directories the pubspec lists as assets, or
/// they ship too.
// TODO(virtual-geometry-data-assets): register the files as data assets when
// asked to, as buildTextures does.
void buildVirtualGeometry({
  required BuildInput buildInput,
  required BuildOutputBuilder buildOutput,
  required List<VirtualGeometryInput> meshes,
}) {
  final names = <String>{};
  for (final mesh in meshes) {
    if (mesh.name.isEmpty || mesh.name.contains('#')) {
      throw ArgumentError.value(
        mesh.name,
        'name',
        'must not be empty or contain #',
      );
    }
    if (!names.add(mesh.name)) {
      throw ArgumentError.value(mesh.name, 'name', 'is used twice');
    }
    RangeError.checkValueInInterval(mesh.pageBytes, 4096, 1 << 24, 'pageBytes');
    RangeError.checkValueInInterval(
      mesh.trianglesPerCluster,
      1,
      128,
      'trianglesPerCluster',
    );
    RangeError.checkValueInInterval(
      mesh.clustersPerGroup,
      2,
      64,
      'clustersPerGroup',
    );
    mesh.foliage?.validate();
    if (!(mesh.leafCoverage > 0.0 && mesh.leafCoverage <= 1.0)) {
      throw ArgumentError.value(
        mesh.leafCoverage,
        'leafCoverage',
        'must be above 0 and at most 1',
      );
    }
    RangeError.checkNotNegative(mesh.fallbackTriangles, 'fallbackTriangles');
  }
  final options = HookOptions.of(buildInput);
  final packageRoot = buildInput.packageRoot;
  final tree = GeneratedAssetTree.open(
    packageRoot,
    buildInput.packageName,
    options: options,
  );
  const family = GeneratedAssetFamily.virtualGeometry;
  if (meshes.isNotEmpty || tree.hasFamily(family)) tree.requireAssetEntry();

  for (final mesh in meshes) {
    final source = File(packageRoot.resolve(mesh.source).toFilePath());
    if (!source.existsSync()) {
      throw Exception(
        'Virtual geometry source not found: ${mesh.source} (resolved to '
        '${source.path})',
      );
    }
    final stamp = [
      'rev=$buildCacheRevision gen=${virtualGeometryGeneratorFingerprint()}',
      'virtual geometry mesh=${mesh.mesh} fallback=${mesh.fallbackError}',
      'page=${mesh.pageBytes} cluster=${mesh.trianglesPerCluster}',
      'group=${mesh.clustersPerGroup}',
      if (mesh.foliage case final foliage?)
        'foliage=${foliage.stamp} coverage=${mesh.leafCoverage} '
            'triangles=${mesh.fallbackTriangles}',
      sourceFingerprint(source, strict: options.strictHashing),
    ].join(' ');
    final prefix = '${mesh.name}#';
    final recorded = tree
        .idsOf(family)
        .where((id) => id.startsWith(prefix))
        .toSet();
    Uri uriOf(String id) =>
        tree.fileUri(family, nameId: id, extension: _extension);
    final isFresh =
        recorded.isNotEmpty &&
        recorded.every((id) => tree.isFresh(family, id, stamp, [uriOf(id)]));
    if (!isFresh) {
      stdout.writeln('flutter_scene: splitting ${mesh.name} into pages');
      final files = _encode(mesh, source.readAsBytesSync());
      for (final MapEntry(key: name, value: bytes) in files.entries) {
        final id = '$prefix$name';
        final uri = uriOf(id);
        writeGeneratedBytes(uri, bytes);
        tree.recordFile(
          family: family,
          id: id,
          uri: uri,
          stamp: stamp,
          source: mesh.source,
        );
        recorded.remove(id);
      }
      for (final id in recorded) {
        tree.drop(family, id);
      }
    }
    buildOutput.dependencies.add(source.uri);
  }

  // What the hook no longer lists would ship otherwise.
  for (final id in tree.idsOf(family).toList()) {
    if (!names.contains(id.substring(0, id.lastIndexOf('#')))) {
      tree.drop(family, id);
    }
  }
  tree
    ..pruneMissingSources()
    ..save();
}

Map<String, Uint8List> _encode(VirtualGeometryInput input, Uint8List bytes) {
  final container = parseGlb(bytes);
  final (:doc, :bufferData) = decodeMeshoptBufferViews(
    parseGltfJson(container.json),
    container.binaryChunk,
  );
  final named = [
    for (final mesh in doc.meshes)
      if (input.mesh == null || mesh.name == input.mesh) mesh,
  ];
  if (named.length != 1) {
    throw Exception(
      '${input.source} has ${named.length} meshes'
      '${input.mesh == null ? '' : ' named "${input.mesh}"'}, and '
      '${input.name} needs one. Its meshes are: '
      '${doc.meshes.map((mesh) => mesh.name ?? '(no name)').join(', ')}',
    );
  }
  final primitives = [
    for (final primitive in named.single.primitives)
      if (primitive.mode == _triangles) primitive,
  ];
  if (primitives.isEmpty) {
    throw Exception('${input.name} has no triangles in ${input.source}');
  }
  bool has(String attribute) =>
      primitives.any((p) => p.attributes.containsKey(attribute));
  final packed = [
    for (final primitive in primitives)
      packGltfPrimitive(
        primitive: primitive,
        accessors: doc.accessors,
        bufferViews: doc.bufferViews,
        bufferData: bufferData,
        includeSkinning: false,
      ),
  ];
  final vertexCount = packed.fold(0, (sum, p) => sum + p.vertexCount);
  // The parts of a vertex as packGltfPrimitive lays it out.
  Float32List gather(int first, int width) {
    const stride = kUnskinnedPerVertexSize ~/ 4;
    final out = Float32List(vertexCount * width);
    var to = 0;
    for (final primitive in packed) {
      final vertices = Float32List.sublistView(primitive.vertexBytes);
      for (var v = 0; v < primitive.vertexCount; v++, to += width) {
        out.setRange(to, to + width, vertices, v * stride + first);
      }
    }
    return out;
  }

  final indices = Uint32List(packed.fold(0, (sum, p) => sum + p.indexCount));
  var at = 0, firstVertex = 0;
  for (final primitive in packed) {
    final List<int> source = primitive.indices32Bit
        ? Uint32List.sublistView(primitive.indexBytes)
        : Uint16List.sublistView(primitive.indexBytes);
    for (var i = 0; i < primitive.indexCount; i++) {
      indices[at++] = source[i] + firstVertex;
    }
    firstVertex += primitive.vertexCount;
  }
  final positions = gather(0, 3), normals = gather(3, 3);
  final uvs = has('TEXCOORD_0') ? gather(6, 2) : null;
  final colors = has('COLOR_0') ? gather(10, 4) : null;
  if (input.foliage case final options?) {
    return bakeFoliagePages(
      FoliageBakeRequest(
        positions: positions,
        normals: normals,
        uvs: uvs,
        colors: colors,
        indices: indices,
        options: options,
        leafCoverage: input.leafCoverage,
        fallbackTriangles: input.fallbackTriangles,
      ),
      pageBytes: input.pageBytes,
    );
  }
  return bakeClusterPages(
    ClusterBakeRequest(
      positions: positions,
      normals: normals,
      uvs: uvs,
      uvs1: has('TEXCOORD_1') ? gather(8, 2) : null,
      colors: colors,
      tangents: has('TANGENT') ? gather(14, 4) : null,
      indices: indices,
      maxTrianglesPerCluster: input.trianglesPerCluster,
      maxClustersPerGroup: input.clustersPerGroup,
    ),
    pageBytes: input.pageBytes,
    fallbackError: input.fallbackError,
  );
}

// The glTF topology of triangle lists.
const int _triangles = 4;
