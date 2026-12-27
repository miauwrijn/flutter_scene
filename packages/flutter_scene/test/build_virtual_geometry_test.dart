import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_scene/build_hooks.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks/hooks.dart';
import 'package:scene3d/src/virtual_geometry/format/virtual_geometry_files.dart';
import 'package:scene_core/src/generated_assets/generated_assets.dart';

BuildInput _buildInput(Uri packageRoot) {
  final builder = BuildInputBuilder()
    ..setupShared(
      packageRoot: packageRoot,
      packageName: 'test_app',
      outputDirectoryShared: packageRoot.resolve('out_shared/'),
      outputFile: packageRoot.resolve('out/output.json'),
    )
    ..config.setupBuild(linkingEnabled: false);
  return builder.build();
}

// A rippled sheet for each of [names], as a glTF binary.
Uint8List _model(List<String> names, {int side = 64}) {
  final positions = Float32List((side + 1) * (side + 1) * 3);
  final uvs = Float32List((side + 1) * (side + 1) * 2);
  var at = 0;
  for (var y = 0; y <= side; y++) {
    for (var x = 0; x <= side; x++, at++) {
      positions[at * 3] = x / side;
      positions[at * 3 + 1] = 0.02 * math.sin(x * 0.9) * math.cos(y * 0.7);
      positions[at * 3 + 2] = y / side;
      uvs[at * 2] = x / side;
      uvs[at * 2 + 1] = y / side;
    }
  }
  final indices = Uint16List.fromList([
    for (var y = 0; y < side; y++)
      for (var x = 0; x < side; x++)
        for (final corner in const [0, 2, 1, 1, 2, 3])
          (y + corner ~/ 2) * (side + 1) + x + corner % 2,
  ]);
  final parts = [
    Uint8List.sublistView(positions),
    Uint8List.sublistView(uvs),
    Uint8List.sublistView(indices),
  ];
  final binary = BytesBuilder();
  parts.forEach(binary.add);
  while (binary.length % 4 != 0) {
    binary.addByte(0);
  }
  var json = jsonEncode({
    'asset': {'version': '2.0'},
    'buffers': [
      {'byteLength': binary.length},
    ],
    'bufferViews': [
      for (var i = 0, offset = 0; i < 3; offset += parts[i++].length)
        {'buffer': 0, 'byteOffset': offset, 'byteLength': parts[i].length},
    ],
    'accessors': [
      {
        'bufferView': 0,
        'componentType': 5126,
        'count': at,
        'type': 'VEC3',
        'min': [0, -0.02, 0],
        'max': [1, 0.02, 1],
      },
      {'bufferView': 1, 'componentType': 5126, 'count': at, 'type': 'VEC2'},
      {
        'bufferView': 2,
        'componentType': 5123,
        'count': indices.length,
        'type': 'SCALAR',
      },
    ],
    'meshes': [
      for (final name in names)
        {
          'name': name,
          'primitives': [
            {
              'attributes': {'POSITION': 0, 'NORMAL': 0, 'TEXCOORD_0': 1},
              'indices': 2,
            },
          ],
        },
    ],
  });
  while (json.length % 4 != 0) {
    json += ' ';
  }
  final body = binary.takeBytes();
  final header = ByteData(20)
    ..setUint32(0, 0x46546C67, Endian.little)
    ..setUint32(4, 2, Endian.little)
    ..setUint32(8, 28 + json.length + body.length, Endian.little)
    ..setUint32(12, json.length, Endian.little)
    ..setUint32(16, 0x4E4F534A, Endian.little);
  final binaryHeader = ByteData(8)
    ..setUint32(0, body.length, Endian.little)
    ..setUint32(4, 0x004E4942, Endian.little);
  return (BytesBuilder()
        ..add(header.buffer.asUint8List())
        ..add(ascii.encode(json))
        ..add(binaryHeader.buffer.asUint8List())
        ..add(body))
      .takeBytes();
}

void main() {
  test('the build hook splits meshes and only bakes them again on change', () {
    final temp = Directory.systemTemp.createTempSync('virtual_geometry_hook');
    addTearDown(() => temp.deleteSync(recursive: true));
    File file(String path) => File.fromUri(temp.uri.resolve(path));
    void model(Uint8List bytes) => file('models/cliff.glb')
      ..createSync(recursive: true)
      ..writeAsBytesSync(bytes);
    file('pubspec.yaml').writeAsStringSync('''
name: test_app
flutter:
  assets:
    - flutter_scene_generated/
    - flutter_scene_generated/metal_ios/
    - flutter_scene_generated/metal_desktop/
    - flutter_scene_generated/opengl_es_vulkan/
    - flutter_scene_generated/opengl_es/
''');
    model(_model(['cliff', 'other']));

    const cliff = VirtualGeometryInput(
      name: 'cliff',
      source: 'models/cliff.glb',
      mesh: 'cliff',
      pageBytes: 16 << 10,
    );
    List<Uri> run(List<VirtualGeometryInput> meshes) {
      final output = BuildOutputBuilder();
      buildVirtualGeometry(
        buildInput: _buildInput(temp.uri),
        buildOutput: output,
        meshes: meshes,
      );
      return output.build().dependencies;
    }

    Map<String, GeneratedAssetEntry> entries() => {
      for (final entry in GeneratedAssetManifest.decode(
        file(
          '$generatedAssetsEntry$generatedManifestFileName',
        ).readAsStringSync(),
      )!.entries)
        entry.id: entry,
    };
    Map<String, DateTime> files() => {
      for (final file in Directory.fromUri(
        temp.uri.resolve(generatedAssetsEntry),
      ).listSync().whereType<File>())
        if (file.path.endsWith('.fsvg')) file.path: file.lastModifiedSync(),
    };

    expect(run([cliff]), hasLength(1));
    final written = files();
    expect(written.length, greaterThan(4));
    expect(entries(), hasLength(written.length));
    final index = VirtualGeometryIndex.decode(
      File(
        written.keys.singleWhere((path) => path.contains('index')),
      ).readAsBytesSync(),
    );
    expect(index.mesh.pages, hasLength(written.length));
    expect(index.mesh.packed.sourceTriangles, 64 * 64 * 2);
    expect(index.fallback.uvs, isNotNull);
    expect(index.fallback.colors, isNull);
    expect(index.bounds.max.x, closeTo(1, 1e-6));

    run([cliff]);
    expect(files(), written);

    // Without a name the file has to have one mesh.
    const unnamed = VirtualGeometryInput(
      name: 'cliff',
      source: 'models/cliff.glb',
      pageBytes: 16 << 10,
    );
    expect(
      () => run([unnamed]),
      throwsA(
        isA<Exception>().having(
          (e) => '$e',
          'message',
          contains('cliff, other'),
        ),
      ),
    );
    model(_model(['cliff'], side: 32));
    run([unnamed]);
    expect(files().length, lessThan(written.length));

    run([
      const VirtualGeometryInput(
        name: 'leaves',
        source: 'models/cliff.glb',
        foliage: FoliageOptions(),
        pageBytes: 16 << 10,
        fallbackTriangles: 500,
      ),
    ]);
    expect(files().keys.every((path) => path.contains('leaves')), isTrue);
    final leaves = VirtualGeometryIndex.decode(
      File(
        files().keys.singleWhere((path) => path.contains('index')),
      ).readAsBytesSync(),
    );
    expect(leaves.isFoliage, isTrue);
    expect(leaves.mesh.packed.sourceTriangles, 32 * 32 * 2);

    expect(() => run([cliff, cliff]), throwsArgumentError);
    run([]);
    expect(entries(), isEmpty);
    expect(files(), isEmpty);
  });
}
