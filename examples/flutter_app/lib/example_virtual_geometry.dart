import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_scene/gpu.dart' as gpu;
import 'package:flutter_scene/scene.dart' hide Material;
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';

/// A field of finely modeled stones, pillars, knots, swaying reeds, and trees, up
/// to billions of triangles, drawn as clusters or as ordinary meshes to compare.
/// In a clearing stand arms that follow their joints and a wall made of one quad.
class ExampleVirtualGeometry extends StatefulWidget {
  const ExampleVirtualGeometry({super.key});

  @override
  State<ExampleVirtualGeometry> createState() => _ExampleVirtualGeometryState();
}

class _ExampleVirtualGeometryState extends State<ExampleVirtualGeometry> {
  static const double _spacing = 2.6;
  static const double _extent = 400;
  static const List<int> _sides = [12, 24, 48, 72, 96];

  final Scene _scene = Scene();
  final List<(VirtualGeometry, PhysicallyBasedMaterial)> _shapes = [];
  // The shapes again, with their finer pages loaded as the view needs them.
  final List<VirtualGeometry> _streamed = [];
  bool _streams = false, _isSplitting = false;
  final PhysicallyBasedMaterial _reedMaterial = _matte(0.35, 0.42, 0.16);
  final PhysicallyBasedMaterial _barkMaterial = _matte(0.32, 0.24, 0.17);
  final PhysicallyBasedMaterial _leafMaterial = _matte(0.3, 0.42, 0.12)
    ..doubleSided = true;
  // A tree's wood and its leaves.
  (VirtualGeometry, VirtualGeometry)? _tree, _streamedTree;
  bool _hasTrees = true;
  // The arms that follow their joints and swell.
  final List<_Arm> _arms = [];
  int _displayTriangles = 0;
  int _sourceTriangles = 0;
  Node? _field;
  RuntimeVirtualTexture? _ground;
  // The looks that blend into the ground, by the look without: of the clusters
  // and of the ordinary mesh.
  final Map<PhysicallyBasedMaterial, (FmatMaterial, FmatMaterial)> _grounded =
      {};
  bool _blends = false;
  int _side = 24;

  // The frames painted since the last measurement.
  int _frames = 0;
  int _pacedBefore = 0;
  final Stopwatch _clock = Stopwatch()..start();
  late final Timer _timer;
  // The frame rate each way of drawing had last, by whether it is clusters.
  final Map<bool, double> _rates = {};
  // The first measurement after a change still has its hitches in it.
  bool _skipsMeasurement = true;

  static SurfaceSway _breeze() => SurfaceSway(
    strength: 0.7,
    startHeight: -0.4,
    height: 2.4,
    direction: vm.Vector2(1, 0.4),
  );

  // The same for the wood and the leaves, which then stay together.
  static SurfaceSway _gust() => SurfaceSway(
    strength: 0.5,
    startHeight: 1,
    height: 6,
    direction: vm.Vector2(1, 0.4),
  );

  void _setWind(bool blows) {
    _reedMaterial.sway = blows ? _breeze() : null;
    _barkMaterial.sway = _leafMaterial.sway = blows ? _gust() : null;
  }

  @override
  void initState() {
    super.initState();
    _setWind(true);
    _scene
      ..antiAliasingMode = AntiAliasingMode.taa
      ..temporalAntiAliasing.objectMotion = true
      ..directionalLight = DirectionalLight(
        direction: vm.Vector3(-0.5, -0.8, 0.4),
        intensity: 3,
        castsShadow: true,
        shadowMaxDistance: 120,
      )
      ..virtualShadowMap = VirtualShadowMap()
      ..virtualGeometry.collectStatistics = true;
    _timer = Timer.periodic(const Duration(seconds: 1), (_) => _measure());
    _bake();
  }

  // The ground rises and falls, but not under the arms, the wall, and the path.
  static double _groundHeight(double x, double z) {
    final away = ((sqrt(x * x + (z - 5) * (z - 5)) - 7) / 10).clamp(0.0, 1.0);
    return away *
        away *
        (3 - 2 * away) *
        (0.9 * sin(x * 0.17) * cos(z * 0.13) + 0.5 * sin(x * 0.31 + z * 0.23));
  }

  // A grid of the ground's heights, as a mesh and as a texture for the materials
  // that blend into it.
  static (MeshGeometry, Texture2D) _groundMesh() {
    const side = 401, step = _extent / (side - 1);
    final positions = <double>[], normals = <double>[];
    final heights = Float32List(side * side), indices = <int>[];
    for (var row = 0; row < side; row++) {
      for (var column = 0; column < side; column++) {
        final x = column * step - _extent / 2, z = row * step - _extent / 2;
        final height = heights[row * side + column] = _groundHeight(x, z);
        final normal = vm.Vector3(
          _groundHeight(x - 0.1, z) - _groundHeight(x + 0.1, z),
          0.2,
          _groundHeight(x, z - 0.1) - _groundHeight(x, z + 0.1),
        )..normalize();
        positions.addAll([x, height, z]);
        normals.addAll(normal.storage);
        if (row == side - 1 || column == side - 1) continue;
        final i = row * side + column, next = i + side;
        indices.addAll([i, next, i + 1, i + 1, next, next + 1]);
      }
    }
    final texture = Texture2D.fromData(
      heights,
      side,
      side,
      format: DataTextureFormat.r32Float,
    );
    final mesh = MeshGeometry.fromArrays(
      positions: Float32List.fromList(positions),
      normals: Float32List.fromList(normals),
      indices: indices,
    );
    return (mesh, texture);
  }

  // The ground, and a look for the shapes that blends into it.
  Future<void> _loadGround() async {
    final library = await gpu.loadShaderLibraryAsync(
      await gpu.resolveShaderBundleKey('example'),
    );
    final material = await loadFmatMaterial('assets/virtual_ground.fmat');
    final ground = _ground = RuntimeVirtualTexture(
      bakeShader: library!['GroundBakeFragment']!,
      // The ground fills the window, so it wants more pages than the default
      // pool holds.
      layout: VirtualTextureLayout(
        extent: _extent,
        poolColumns: 40,
        poolRows: 40,
      ),
      maxAnisotropy: 8,
    );
    const samplers = {'ground_albedo': 0, 'ground_normal': 1};
    ground
      ..setUniformBlockFromFloats('GroundInfo', [1.6, 1, 0, 0])
      ..bind(material.parameters, name: 'ground', samplers: samplers);
    final (mesh, heights) = _groundMesh();
    Future<FmatMaterial> grounded(String asset, vm.Vector4 color) async {
      final material = await loadFmatMaterial(asset);
      material.parameters
        ..setVec3('base_color', vm.Vector3(color.r, color.g, color.b))
        ..setTextureSource('ground_heights', heights)
        ..setVec4(
          'ground_heights_area',
          vm.Vector4(-_extent / 2, -_extent / 2, 1 / _extent, 1 / _extent),
        );
      ground.bind(material.parameters, name: 'ground', samplers: samplers);
      return material;
    }

    for (final (_, material) in _shapes) {
      final color = material.baseColorFactor;
      _grounded[material] = (
        await grounded('assets/grounded_geometry.fmat', color),
        await grounded('assets/grounded_mesh.fmat', color),
      );
    }
    if (!mounted) return;
    _scene.add(Node(mesh: Mesh(mesh, material)));
    _blend(true);
  }

  void _blend(bool value) {
    _blends = value;
    for (final MapEntry(:key, value: (clusters, _)) in _grounded.entries) {
      key.virtualGeometryMaterial = value ? clusters : null;
    }
  }

  Future<void> _bake() async {
    Future<void> add(_Surface surface, PhysicallyBasedMaterial material) async {
      final (:positions, :normals, :indices) = _tessellate(surface, 512, 256);
      _shapes.add((
        await VirtualGeometry.bake(
          positions: positions,
          normals: normals,
          indices: indices,
          // The ordinary meshes to compare with keep every triangle.
          fallbackError: 0,
        ),
        material,
      ));
    }

    await Future.wait([
      add(_stone, _matte(0.6, 0.57, 0.52)),
      add(_pillar, _matte(0.75, 0.7, 0.6)),
      add(_knot, _matte(0.45, 0.25, 0.18)),
      add(_reed, _reedMaterial),
      _growTree(),
      _growArms(),
      _buildWall(),
      _layPath(),
    ]);
    await _loadGround();
    if (mounted) setState(_fill);
  }

  Future<void> _growTree() async {
    final (:wood, :twigs) = _branches();
    final leaves = _twig();
    _tree = (
      await VirtualGeometry.bake(
        positions: wood.positions,
        normals: wood.normals,
        indices: wood.indices,
        fallbackError: 0,
      ),
      await VirtualGeometry.bakeFoliage(
        positions: leaves.positions,
        normals: leaves.normals,
        indices: leaves.indices,
        placements: twigs,
        // Darker toward the middle of the crown.
        placementShades: [
          for (final twig in twigs)
            (twig.getTranslation().distanceTo(vm.Vector3(0, 4.6, 0)) / 2.6)
                .clamp(0.45, 1.0),
        ],
        // The ordinary meshes to compare with keep every leaf.
        fallbackTriangles: 1 << 20,
      ),
    );
  }

  Future<void> _growArms() async {
    final (:positions, :normals, :indices) = _tessellate(_arm, 192, 512);
    final joints = <int>[], weights = <double>[];
    // The one morph target swells the middle.
    final swelling = Float32List(positions.length);
    for (var v = 0; v < positions.length; v += 3) {
      final up = positions[v + 1] / (_Arm.segment * (_Arm.jointCount - 1));
      final swell = 0.12 * exp(-pow((up - 0.45) / 0.18, 2));
      for (var k = 0; k < 3; k++) {
        swelling[v + k] = normals[v + k] * swell;
      }
      final at = (positions[v + 1] / _Arm.segment).clamp(
        0.0,
        _Arm.jointCount - 1.001,
      );
      joints.addAll([at.floor(), at.floor() + 1, 0, 0]);
      weights.addAll([1 - at + at.floor(), at - at.floor(), 0, 0]);
    }
    final geometry = await SkinnedVirtualGeometry.bake(
      positions: positions,
      normals: normals,
      indices: indices,
      joints: joints,
      weights: Float32List.fromList(weights),
      morphTargets: MorphTargetData(
        vertexCount: positions.length ~/ 3,
        targetCount: 1,
        positionDeltas: swelling,
      ),
      bounds: vm.Aabb3.minMax(vm.Vector3(-4, -4, -4), vm.Vector3(4, 4, 4)),
      fallbackError: 0,
    );
    if (!mounted) return;
    final material = _matte(0.5, 0.2, 0.32)..roughnessFactor = 0.45;
    for (var i = 0; i < 4; i++) {
      final arm = _Arm(geometry, material, phase: i * 1.7);
      arm.node.localTransform = vm.Matrix4.translationValues(
        -4.5 + i * 1.6,
        0,
        6,
      );
      _arms.add(arm);
      _scene.add(arm.node);
      _displayTriangles += geometry.sourceTriangleCount;
    }
  }

  Future<void> _buildWall() async {
    const side = 512;
    final heights = Float32List(side * side);
    for (var y = 0; y < side; y++) {
      for (var x = 0; x < side; x++) {
        heights[y * side + x] = _bricks(x / side, y / side);
      }
    }
    // One quad, which the height map splits.
    final wall = await VirtualGeometry.bake(
      positions: Float32List.fromList([
        -1.6,
        0,
        0,
        1.6,
        0,
        0,
        1.6,
        2.6,
        0,
        -1.6,
        2.6,
        0,
      ]),
      normals: Float32List.fromList([0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1]),
      texCoords: Float32List.fromList([0, 1, 1, 1, 1, 0, 0, 0]),
      indices: const [0, 2, 1, 0, 3, 2],
      displacement: SurfaceDisplacement(
        heights,
        width: side,
        height: side,
        scale: 0.12,
        error: 0.001,
      ),
      fallbackError: 0,
    );
    if (!mounted) return;
    _displayTriangles += wall.sourceTriangleCount;
    _scene.add(
      Node(
        mesh: Mesh(wall, _matte(0.55, 0.27, 0.19)..doubleSided = true),
        localTransform: vm.Matrix4.translationValues(3.4, 0, 6.5)
          ..rotateY(0.35),
      ),
    );
  }

  // A few triangles, which a small height map that repeats splits while they are
  // drawn.
  Future<void> _layPath() async {
    const across = 6, along = 24, step = 0.25, side = 256;
    final positions = <double>[], texCoords = <double>[], indices = <int>[];
    for (var z = 0; z <= along; z++) {
      for (var x = 0; x <= across; x++) {
        positions.addAll([(x - across / 2) * step, 0, z * step]);
        texCoords.addAll([x * step, z * step]);
        if (x == across || z == along) continue;
        final i = z * (across + 1) + x, next = i + across + 1;
        indices.addAll([i, next, i + 1, i + 1, next, next + 1]);
      }
    }
    final path = await VirtualGeometry.bake(
      positions: Float32List.fromList(positions),
      normals: Float32List.fromList([
        for (var v = 0; v < positions.length; v += 3) ...[0, 1, 0],
      ]),
      texCoords: Float32List.fromList(texCoords),
      indices: indices,
      fallbackError: 0,
    );
    if (!mounted) return;
    path.displacement = SurfaceDisplacement(
      Float32List.fromList([
        for (var i = 0; i < side * side; i++)
          _cobbles(i % side / side, i ~/ side / side),
      ]),
      width: side,
      height: side,
      scale: 0.07,
      middle: 0,
    );
    _scene.add(
      Node(
        mesh: Mesh(path, _matte(0.42, 0.41, 0.4)),
        localTransform: vm.Matrix4.translationValues(1.35, 0.01, 2.5),
      ),
    );
  }

  // Splits [geometry] into files and opens it from those.
  static Future<VirtualGeometry> _open(VirtualGeometry geometry) async {
    final files = await geometry.encodePages();
    return VirtualGeometry.open((name) async {
      // About what a slow disk or a server takes.
      await Future<void>.delayed(const Duration(milliseconds: 80));
      return files[name]!;
    });
  }

  Future<void> _stream(bool value) async {
    setState(() {
      _streams = value;
      _isSplitting = value;
    });
    if (value) {
      _streamed.clear();
      for (final (geometry, _) in _shapes) {
        _streamed.add(await _open(geometry));
      }
      final (wood, leaves) = _tree!;
      _streamedTree = (await _open(wood), await _open(leaves));
      if (!mounted) return;
    }
    setState(() {
      _isSplitting = false;
      _fill();
    });
  }

  void _fill({bool keepsRates = false}) {
    if (_field case final field?) _scene.remove(field);
    final meshes = [
      for (final (i, (geometry, material)) in _shapes.indexed)
        InstancedMesh(
          geometry: _streams ? _streamed[i] : geometry,
          // The wind moves the ordinary reeds, which that look does not.
          material:
              _blends &&
                  !_scene.virtualGeometry.enabled &&
                  material.sway == null
              ? _grounded[material]!.$2
              : material,
        ),
    ];
    final random = Random(3);
    for (var i = 0; i < _side * _side; i++) {
      final x = (i % _side - _side / 2) * _spacing, z = (i ~/ _side) * _spacing;
      // Room for the arms and the wall.
      if (x.abs() < 6 && z < 9) continue;
      final size = 0.5 + random.nextDouble() * 0.5;
      meshes[random.nextInt(meshes.length)].addInstance(
        vm.Matrix4.translationValues(x, _groundHeight(x, z) + size * 0.9, z)
          ..rotateY(random.nextDouble() * 2 * pi)
          ..scaleByDouble(size, size, size, 1),
      );
    }
    if (_hasTrees) {
      final (wood, leaves) = _streams ? _streamedTree! : _tree!;
      final trees = [
        InstancedMesh(geometry: wood, material: _barkMaterial),
        InstancedMesh(geometry: leaves, material: _leafMaterial),
      ];
      for (var i = 0; i < _side * _side ~/ 16; i++) {
        final size = 0.7 + random.nextDouble() * 0.6;
        final x = (random.nextDouble() - 0.5) * _side * _spacing;
        final z = (0.15 + random.nextDouble() * 0.85) * _side * _spacing;
        final place = vm.Matrix4.translationValues(x, _groundHeight(x, z), z)
          ..rotateY(random.nextDouble() * 2 * pi)
          ..scaleByDouble(size, size, size, 1);
        for (final mesh in trees) {
          mesh.addInstance(place);
        }
      }
      meshes.addAll(trees);
    }
    _sourceTriangles = [
      for (final mesh in meshes)
        (mesh.geometry as VirtualGeometry).sourceTriangleCount *
            mesh.instanceCount,
    ].fold(_displayTriangles, (sum, count) => sum + count);
    final field = _field = Node();
    for (final mesh in meshes) {
      field.addComponent(InstancedMeshComponent(mesh));
    }
    _scene.add(field);
    if (!keepsRates) _rates.clear();
    _restart();
  }

  void _restart() => _skipsMeasurement = true;

  // The scene shows its last picture again while the GPU is behind, so those
  // frames do not count.
  void _measure() {
    final paced = _scene.pacedFrameCount;
    final drawn = _frames - (paced - _pacedBefore);
    final seconds = _clock.elapsedMicroseconds / 1e6;
    _pacedBefore = paced;
    _frames = 0;
    _clock.reset();
    if (_field == null) return;
    setState(() {
      if (!_skipsMeasurement) {
        _rates[_scene.virtualGeometry.enabled] = drawn / seconds;
      }
      _skipsMeasurement = false;
    });
  }

  static PhysicallyBasedMaterial _matte(
    double red,
    double green,
    double blue,
  ) => PhysicallyBasedMaterial()
    ..baseColorFactor = vm.Vector4(red, green, blue, 1)
    ..metallicFactor = 0
    ..roughnessFactor = 0.9;

  @override
  void dispose() {
    _timer.cancel();
    _ground?.dispose();
    _scene.dispose();
    super.dispose();
  }

  static String _count(int triangles) => triangles >= 1000000000
      ? '${(triangles / 1e9).toStringAsFixed(2)} B'
      : '${(triangles / 1e6).toStringAsFixed(1)} M';

  String _rate(bool clusters) => switch (_rates[clusters]) {
    final rate? =>
      '${rate.toStringAsFixed(0)} fps, '
          '${(1000 / max(rate, 0.1)).toStringAsFixed(1)} ms',
    null => 'not measured',
  };

  @override
  Widget build(BuildContext context) {
    final settings = _scene.virtualGeometry;
    return Stack(
      children: [
        SceneView(
          _scene,
          cameraBuilder: (elapsed) {
            _frames++;
            for (final arm in _arms) {
              arm.pose(elapsed.inMicroseconds / 1e6);
            }
            final along = sin(elapsed.inMicroseconds / 1e6 * 0.15);
            return PerspectiveCamera(
              position: vm.Vector3(along * 8, 4 + along * 2, -6 + along * 4),
              target: vm.Vector3(0, 0.4, 14),
            );
          },
        ),
        if (_field == null) const Center(child: CircularProgressIndicator()),
        // White text, since the panel lies dark over the scene.
        Theme(
          data: ThemeData.from(
            colorScheme: const ColorScheme.dark(onSurfaceVariant: Colors.white),
          ),
          child: ExampleOverlay.bottomLeftPanel(
            child: ExamplePanelCard(
              icon: Icons.grain,
              title: 'Virtual geometry',
              width: 360,
              maxBodyHeight: 520,
              body: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  SwitchListTile(
                    title: const Text('Virtual geometry'),
                    subtitle: Text(
                      settings.enabled
                          ? 'Clusters, rasterized by compute shaders'
                          : 'Ordinary meshes with every triangle',
                    ),
                    value: settings.enabled,
                    onChanged: (value) => setState(() {
                      settings.enabled = value;
                      if (_field != null) _fill(keepsRates: true);
                    }),
                  ),
                  ListTile(
                    dense: true,
                    title: const Text('Virtual geometry'),
                    trailing: Text(_rate(true)),
                  ),
                  ListTile(
                    dense: true,
                    title: const Text('Ordinary meshes'),
                    trailing: Text(_rate(false)),
                  ),
                  ListTile(
                    dense: true,
                    title: const Text('Triangles drawn'),
                    trailing: Text(
                      settings.enabled
                          ? '${_count(settings.statistics.triangles)} of '
                                '${_count(_sourceTriangles)}'
                          : 'all in view, of ${_count(_sourceTriangles)}',
                    ),
                  ),
                  const Divider(),
                  ListTile(
                    title: const Text('Objects'),
                    trailing: DropdownButton<int>(
                      value: _side,
                      onChanged: _field == null || _isSplitting
                          ? null
                          : (value) => setState(() {
                              _side = value!;
                              _fill();
                            }),
                      items: [
                        for (final side in _sides)
                          DropdownMenuItem(
                            value: side,
                            child: Text('${side * side}'),
                          ),
                      ],
                    ),
                  ),
                  SwitchListTile(
                    title: const Text('Trees'),
                    subtitle: const Text('Voxels from afar'),
                    value: _hasTrees,
                    onChanged: _field == null || _isSplitting
                        ? null
                        : (value) => setState(() {
                            _hasTrees = value;
                            _fill();
                          }),
                  ),
                  SwitchListTile(
                    title: const Text('Stream from pages'),
                    subtitle: Text(
                      _isSplitting
                          ? 'Splitting the shapes'
                          : _streams
                          ? '${settings.statistics.streamedPages} pages, '
                                '${settings.statistics.streamedBytes >> 20} MB, '
                                '${settings.statistics.pendingPages} to come'
                          : 'Everything is in memory',
                    ),
                    value: _streams,
                    onChanged: _field == null || _isSplitting ? null : _stream,
                  ),
                  SwitchListTile(
                    title: const Text('Blend into the ground'),
                    value: _blends,
                    onChanged: _grounded.isEmpty
                        ? null
                        : (value) => setState(() {
                            _blend(value);
                            _fill();
                          }),
                  ),
                  SwitchListTile(
                    title: const Text('Wind'),
                    value: _reedMaterial.sway != null,
                    onChanged: (value) => setState(() => _setWind(value)),
                  ),
                  SwitchListTile(
                    title: const Text('Temporal anti-aliasing'),
                    subtitle: const Text('Steady leaves in motion'),
                    value: _scene.antiAliasingMode == AntiAliasingMode.taa,
                    onChanged: (value) => setState(
                      () => _scene.antiAliasingMode = value
                          ? AntiAliasingMode.taa
                          : AntiAliasingMode.none,
                    ),
                  ),
                  SwitchListTile(
                    title: const Text('Occlusion culling'),
                    value: settings.occlusionCulling,
                    onChanged: (value) =>
                        setState(() => settings.occlusionCulling = value),
                  ),
                  ListTile(
                    title: const Text('Debug view'),
                    trailing: DropdownButton(
                      value: settings.debugView,
                      onChanged: (value) =>
                          setState(() => settings.debugView = value!),
                      items: [
                        for (final view in VirtualGeometryDebugView.values)
                          DropdownMenuItem(value: view, child: Text(view.name)),
                      ],
                    ),
                  ),
                  ListTile(
                    title: Text(
                      'Pixel error ${settings.pixelError.toStringAsFixed(2)}',
                    ),
                    subtitle: Slider(
                      min: 0.25,
                      max: 16,
                      value: settings.pixelError,
                      onChanged: (value) =>
                          setState(() => settings.pixelError = value),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }
}

/// An arm whose joints curl it one after the other.
class _Arm {
  _Arm(
    SkinnedVirtualGeometry geometry,
    PhysicallyBasedMaterial material, {
    required this.phase,
  }) {
    final skin = Skin();
    var parent = node;
    for (var i = 0; i < jointCount; i++) {
      final joint = Node(name: 'joint $i');
      parent.add(joint);
      _joints.add(parent = joint);
      skin.joints.add(joint);
      skin.inverseBindMatrices.add(
        vm.Matrix4.translationValues(0, -i * segment, 0),
      );
    }
    node
      ..mesh = Mesh(geometry, material)
      ..skin = skin;
  }

  static const int jointCount = 9;
  static const double segment = 0.4;

  final double phase;
  final Node node = Node();
  final List<Node> _joints = [];

  void pose(double seconds) {
    node.setMorphWeight(0, 0.5 + 0.5 * sin(seconds * 2 + phase));
    for (final (i, joint) in _joints.indexed) {
      final wave = seconds * 1.3 + phase - i * 0.6;
      joint.localTransform =
          vm.Matrix4.translationValues(0, i == 0 ? 0 : segment, 0)
            ..rotateZ(0.05 * i * sin(wave))
            ..rotateX(0.04 * i * cos(wave * 0.8));
    }
  }
}

/// The height of cobbles that repeat over 0 to 1, from 0 to 1.
double _cobbles(double u, double v) {
  final y = v * 6, row = y.floor() % 6;
  final x = u * 4 + (row.isOdd ? 0.5 : 0), column = x.floor() % 4;
  final id = row * 5.3 + column * 2.7;
  final dx = (x - x.floor() - 0.5) * 2, dy = (y - y.floor() - 0.5) * 2;
  final round = 1 - pow(dx.abs(), 5) - pow(dy.abs(), 4);
  final rough = 0.03 * sin(u * 2 * pi * 23 + id) * sin(v * 2 * pi * 29);
  return round <= 0 ? 0 : sqrt(round) * (0.8 + 0.12 * sin(id) + rough);
}

/// The height of a wall of bricks, from 0 to 1.
double _bricks(double u, double v) {
  final row = (v * 14).floor();
  final x = u * 6 + (row.isOdd ? 0.5 : 0), y = v * 14;
  final edge = min(
    0.5 - (x - x.floor() - 0.5).abs(),
    (0.5 - (y - y.floor() - 0.5).abs()) * 0.45,
  );
  final brick = ((edge - 0.02) / 0.04).clamp(0.0, 1.0);
  final id = (x.floor() % 6) * 7.3 + row * 3.1;
  final rough = 0.05 * sin(u * 310 + id) * sin(v * 270 + id * 2);
  return brick * brick * (3 - 2 * brick) * (0.75 + 0.15 * sin(id * 5) + rough);
}

/// A point of a closed surface, for [u] around it and [v] from its top down.
typedef _Surface = vm.Vector3 Function(double u, double v);

double _roughness(vm.Vector3 d) {
  var height = 0.0;
  for (var octave = 1; octave <= 6; octave++) {
    final f = 1.7 * pow(1.9, octave);
    height +=
        0.16 /
        pow(1.8, octave) *
        (sin(d.x * f + octave) + sin(d.y * f * 1.1) * cos(d.z * f));
  }
  return height;
}

vm.Vector3 _stone(double u, double v) {
  final a = u * 2 * pi, b = v * pi;
  final d = vm.Vector3(sin(b) * cos(a), cos(b), -sin(b) * sin(a));
  return d..scale(1 + _roughness(d));
}

vm.Vector3 _pillar(double u, double v) {
  final a = u * 2 * pi;
  // Rounded off at both ends, and closed there.
  final end = pow(1 - pow((2 * v - 1).abs(), 24), 0.5);
  final y = (1 - 2 * v) * 1.6;
  final radius =
      (0.42 + 0.035 * cos(a * 20) + 0.1 * pow((2 * v - 1).abs(), 6)) *
      (1 + 0.03 * sin(y * 40) * sin(a * 6 + y * 3)) *
      end;
  return vm.Vector3(radius * cos(a), y + 0.7, -radius * sin(a));
}

vm.Vector3 _arm(double u, double v) {
  final a = u * 2 * pi;
  final end = pow(1 - pow((2 * v - 1).abs(), 24), 0.5);
  final up = 1 - v;
  // Two rows of suckers along one side.
  final sucker = pow(max(0, cos(a - 0.4)), 24) + pow(max(0, cos(a + 0.4)), 24);
  final radius =
      (0.26 * (1 - 0.8 * up)) *
      (1 + 0.02 * sin(up * 160) + 0.12 * sucker * sin(up * 90).abs()) *
      end;
  return vm.Vector3(
    radius * cos(a),
    up * (_Arm.jointCount - 1) * _Arm.segment,
    -radius * sin(a),
  );
}

vm.Vector3 _reed(double u, double v) {
  final a = u * 2 * pi;
  final end = pow(1 - pow((2 * v - 1).abs(), 24), 0.5);
  final up = 1 - v;
  // A thin stem with a plume at the top.
  final plume = exp(-pow((up - 0.85) / 0.09, 2));
  final radius =
      (0.05 - 0.02 * up + plume * (0.11 + 0.02 * sin(up * 300 + a * 5))) * end;
  return vm.Vector3(
    radius * cos(a) + 0.35 * up * up,
    up * 3.6 - 0.9,
    -radius * sin(a),
  );
}

vm.Vector3 _knot(double u, double v) {
  final t = u * 2 * pi;
  vm.Vector3 center(double t) => vm.Vector3(
    (2 + cos(3 * t)) * cos(2 * t),
    (2 + cos(3 * t)) * sin(2 * t),
    sin(3 * t),
  )..scale(0.36);
  final along = (center(t + 1e-3) - center(t - 1e-3))..normalize();
  final side = along.cross(vm.Vector3(0, 0, 1))..normalize();
  final up = side.cross(along);
  // Backward, so that its outside faces out.
  final a = -v * 2 * pi;
  final radius = 0.17 + 0.014 * sin(t * 90 + a * 4) + 0.01 * sin(a * 9);
  return center(t) + side * (cos(a) * radius) + up * (sin(a) * radius);
}

typedef _Triangles = ({
  Float32List positions,
  Float32List normals,
  Uint32List indices,
});

/// The wood of a tree, and where its twigs stand with their y axis along the
/// branch.
({_Triangles wood, List<vm.Matrix4> twigs}) _branches() {
  const around = 24, along = 16;
  final random = Random(7);
  final positions = <double>[], normals = <double>[];
  final indices = <int>[];
  final twigs = <vm.Matrix4>[];

  void grow(vm.Vector3 from, vm.Vector3 to, double radius, int depth) {
    final direction = (to - from).normalized();
    final side = direction.cross(
      direction.y.abs() < 0.9 ? vm.Vector3(0, 1, 0) : vm.Vector3(1, 0, 0),
    )..normalize();
    final up = side.cross(direction);
    final bend = vm.Vector3(0, (to - from).length * 0.12, 0);
    vm.Vector3 at(double t) =>
        from + (to - from) * t + bend * (depth == 0 ? 0 : 4 * t * (1 - t));
    final first = positions.length ~/ 3;
    for (var j = 0; j <= along; j++) {
      final center = at(j / along);
      for (var i = 0; i <= around; i++) {
        final a = i / around * 2 * pi;
        final out = side * cos(a) + up * sin(a);
        final bark = 1 + 0.07 * sin(a * 7 + j * 0.8);
        final p = center + out * (radius * (1 - 0.55 * j / along) * bark);
        positions.addAll(p.storage);
        normals.addAll(out.storage);
      }
    }
    for (var j = 0; j < along; j++) {
      for (var i = 0; i < around; i++) {
        final a = first + j * (around + 1) + i, b = a + around + 1;
        indices.addAll([a, b, a + 1, a + 1, b, b + 1]);
      }
    }
    if (depth == 3) {
      for (var i = 1; i <= 3; i++) {
        final turn = random.nextDouble() * 2 * pi;
        final out = side * cos(turn) + up * sin(turn);
        final y = (direction + out * 0.7).normalized();
        final x = y.cross(out)..normalize();
        twigs.add(
          vm.Matrix4.columns(
            vm.Vector4(x.x, x.y, x.z, 0),
            vm.Vector4(y.x, y.y, y.z, 0),
            vm.Vector4(0, 0, 0, 0)..xyz = x.cross(y),
            vm.Vector4(0, 0, 0, 1)..xyz = at(i / 3),
          ),
        );
      }
      return;
    }
    final length = (to - from).length * (depth == 0 ? 0.62 : 0.66);
    for (var i = 0; i < 6; i++) {
      final t = 0.45 + 0.55 * i / 5;
      final turn = i * 2.4 + random.nextDouble();
      final out = side * cos(turn) + up * sin(turn);
      final spread = 0.9 + random.nextDouble() * 0.5;
      final start = at(t);
      grow(
        start,
        start + (direction + out * spread).normalized() * length,
        radius * (1 - 0.55 * t) * 0.6,
        depth + 1,
      );
    }
  }

  grow(vm.Vector3(0, -0.1, 0), vm.Vector3(0, 3.4, 0), 0.2, 0);
  return (
    wood: (
      positions: Float32List.fromList(positions),
      normals: Float32List.fromList(normals),
      indices: Uint32List.fromList(indices),
    ),
    twigs: twigs,
  );
}

/// A twig of cupped leaves along its y axis.
_Triangles _twig() {
  const leaves = 14, steps = 4;
  final random = Random(5);
  final positions = <double>[], normals = <double>[];
  final indices = <int>[];
  for (var leaf = 0; leaf < leaves; leaf++) {
    final turn = leaf * 2.4;
    final out = vm.Vector3(
      cos(turn),
      0.5 + random.nextDouble() * 0.5,
      sin(turn),
    )..normalize();
    final side = out.cross(vm.Vector3(0, 1, 0))..normalize();
    final normal = side.cross(out);
    final base = vm.Vector3(0, leaf / leaves * 0.42, 0) + out * 0.02;
    final first = positions.length ~/ 3;
    for (var j = 0; j <= steps; j++) {
      final t = j / steps, width = 0.045 * sin(pi * (0.08 + 0.92 * t));
      for (var i = -1; i <= 1; i++) {
        final p =
            base +
            out * (0.15 * t) +
            side * (width * i) +
            normal * (0.02 * i.abs() - 0.04 * t * t);
        positions.addAll(p.storage);
        normals.addAll((normal + side * (-0.4 * i)).normalized().storage);
      }
    }
    for (var j = 0; j < steps; j++) {
      for (var i = 0; i < 2; i++) {
        final a = first + j * 3 + i, b = a + 3;
        indices.addAll([a, a + 1, b, a + 1, b + 1, b]);
      }
    }
  }
  return (
    positions: Float32List.fromList(positions),
    normals: Float32List.fromList(normals),
    indices: Uint32List.fromList(indices),
  );
}

/// Splits [surface] into [around] by [down] quads.
_Triangles _tessellate(_Surface surface, int around, int down) {
  final positions = Float32List((around + 1) * (down + 1) * 3);
  final normals = Float32List(positions.length);
  const step = 0.0005;
  for (var j = 0, k = 0; j <= down; j++) {
    for (var i = 0; i <= around; i++, k += 3) {
      final u = i / around, v = (j / down).clamp(step * 2, 1 - step * 2);
      surface(u, j / down).copyIntoArray(positions, k);
      ((surface(u, v + step) - surface(u, v - step)).cross(
        surface(u + step, v) - surface(u - step, v),
      )..normalize()).copyIntoArray(normals, k);
    }
  }
  final indices = Uint32List(around * down * 6);
  for (var j = 0, k = 0; j < down; j++) {
    for (var i = 0; i < around; i++, k += 6) {
      final a = j * (around + 1) + i, b = a + around + 1;
      indices.setAll(k, [a, b, a + 1, a + 1, b, b + 1]);
    }
  }
  return (positions: positions, normals: normals, indices: indices);
}
