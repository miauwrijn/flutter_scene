// Runtime virtual texture: 400 m of ground whose look is computed once per
// texel that is on screen instead of once per pixel per frame.
//
//   1. shaders/example_ground_bake.frag computes the ground at one position:
//      grass, a path and its stones, from several noise fields.
//   2. The GPU writes down which pages of the ground the visible pixels want,
//      and RuntimeVirtualTexture runs the shader for the ones it does not have.
//   3. assets/virtual_ground.fmat only reads the result back.
//
// The stepping stones are decals drawn into the pages, so they cost nothing per
// frame. The boulders read a second virtual texture by their own texture
// coordinates.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart' hide Material;
import 'package:flutter_scene/gpu.dart' as gpu;
import 'package:flutter_scene/scene.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';
import 'example_settings.dart';

class ExampleVirtualTexture extends StatefulWidget {
  const ExampleVirtualTexture({super.key});

  @override
  State<ExampleVirtualTexture> createState() => _ExampleVirtualTextureState();
}

class _ExampleVirtualTextureState extends State<ExampleVirtualTexture> {
  static const _extent = 400.0;

  final Scene scene = Scene();
  RuntimeVirtualTexture? _ground;
  RuntimeVirtualTexture? _rock;
  final List<FmatMaterial> _materials = [];
  Object? _loadError;

  double _pathWidth = 1.6;
  double _stones = 1.0;
  double _height = 1.7;
  int _view = 0;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final library = await gpu.loadShaderLibraryAsync(
        await gpu.resolveShaderBundleKey('example'),
      );
      final material = await loadFmatMaterial('assets/virtual_ground.fmat');
      final rockMaterial = await loadFmatMaterial('assets/virtual_rock.fmat');
      if (!mounted) return;
      final ground = RuntimeVirtualTexture(
        bakeShader: library!['GroundBakeFragment']!,
        layout: VirtualTextureLayout(extent: _extent),
      );
      ground.bind(
        material.parameters,
        name: 'ground',
        samplers: {'ground_albedo': 0, 'ground_normal': 1},
      );
      _addStones(ground);
      final rock = RuntimeVirtualTexture(
        bakeShader: library['RockBakeFragment']!,
        layout: VirtualTextureLayout(
          extent: 1,
          finestTexelSize: 1 / 4096,
          poolColumns: 12,
          poolRows: 12,
        ),
        center: vm.Vector2(0.5, 0.5),
        layers: const [VirtualTextureLayer()],
      );
      rock.bind(
        rockMaterial.parameters,
        name: 'rock',
        samplers: {'rock_albedo': 0},
      );
      _materials.addAll([material, rockMaterial]);
      _ground = ground;
      _rock = rock;
      _paint();
      scene
        ..directionalLight = DirectionalLight(
          direction: vm.Vector3(-0.6, -0.55, -0.4).normalized(),
          intensity: 3.0,
        )
        ..add(
          Node(
            mesh: Mesh(PlaneGeometry(width: _extent, depth: _extent), material),
          ),
        );
      final boulder = Mesh(SphereGeometry(), rockMaterial);
      for (var i = 0; i < 40; i++) {
        final x = -150.0 + i * 7.5;
        final side = i.isEven ? 4.5 : -5.0;
        scene.add(
          Node(
            mesh: boulder,
            localTransform:
                vm.Matrix4.translationValues(x, 0.3, _path(x) + side)
                  ..rotateY(i * 1.7)
                  ..scaleByDouble(1.6, 1.1, 1.3, 1),
          ),
        );
      }
      setState(() {});
    } catch (error, stackTrace) {
      debugPrint('Virtual Texture could not load: $error\n$stackTrace');
      if (mounted) setState(() => _loadError = error);
    }
  }

  /// The middle of the path, as example_ground_bake.frag draws it.
  static double _path(double x) =>
      5 * math.sin(x * 0.08) + 1.5 * math.sin(x * 0.23);

  /// Lays round stones down the path as decals.
  static void _addStones(RuntimeVirtualTexture ground) {
    const size = 64;
    Texture2D paint(List<double> Function(double x, double y) color) {
      final bytes = Uint8List(size * size * 4);
      for (var i = 0; i < size * size; i++) {
        final x = (i % size + 0.5) / size * 2 - 1;
        final y = (i ~/ size + 0.5) / size * 2 - 1;
        final alpha = ((0.95 - math.sqrt(x * x + y * y)) * 12).clamp(0.0, 1.0);
        final [r, g, b] = color(x, y);
        for (final (channel, value) in [r, g, b, alpha].indexed) {
          bytes[i * 4 + channel] = (value * 255).round().clamp(0, 255);
        }
      }
      return Texture2D.fromPixels(bytes, size, size);
    }

    final random = math.Random(3);
    final color = paint((x, y) {
      final shade = 0.62 + 0.08 * random.nextDouble();
      return [shade, shade * 0.98, shade * 0.93];
    });
    // The normal's x and z, then the roughness, as the bake shader stores them.
    final normal = paint((x, y) {
      final rim = math.pow(math.sqrt(x * x + y * y), 8) * 0.35;
      return [0.5 + x * rim, 0.5 + y * rim, 0.7];
    });
    for (var x = -150.0; x < 150; x += 0.8) {
      ground.add(
        VirtualTextureDraw.decal(
          center: vm.Vector2(x, _path(x) + random.nextDouble() * 0.3 - 0.15),
          size: vm.Vector2.all(0.5 + random.nextDouble() * 0.15),
          layerTextures: [color, normal],
        ),
      );
    }
  }

  /// Hands the bake its settings and marks everything baked with the old ones.
  void _paint() {
    _ground
      ?..setUniformBlockFromFloats('GroundInfo', [_pathWidth, _stones, 0, 0])
      ..invalidate();
  }

  @override
  void dispose() {
    scene.removeAll();
    scene.dispose();
    _ground?.dispose();
    _rock?.dispose();
    super.dispose();
  }

  PerspectiveCamera _camera(Duration elapsed) {
    // Walks along the path the bake shader draws, looking ahead and down.
    final x = -150 + (elapsed.inMicroseconds / 1e6 * 1.6) % 300;
    vm.Vector3 at(double x, double y) => vm.Vector3(x, y, _path(x));
    return PerspectiveCamera(
      position: at(x, _height),
      target: at(x + 8, _height * 0.2),
      fovFar: 1000,
    );
  }

  @override
  Widget build(BuildContext context) {
    final loadError = _loadError;
    if (loadError != null) {
      return ExampleLoadFailureCard(
        title: 'Virtual Texture could not load',
        detail: '$loadError',
      );
    }
    if (_ground == null) {
      return const Center(child: CircularProgressIndicator());
    }
    return Stack(
      children: [
        Positioned.fill(
          child: SceneView(
            scene,
            cameraBuilder: _camera,
            onTick: (elapsed, deltaSeconds) => exampleSettings.applyTo(scene),
          ),
        ),
        ExampleOverlay.bottomLeftPanel(
          child: ExamplePanelCard(
            icon: Icons.grass,
            title: 'Virtual texture',
            body: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                SegmentedButton<int>(
                  showSelectedIcon: false,
                  style: SegmentedButton.styleFrom(
                    foregroundColor: Colors.white,
                    selectedForegroundColor: Colors.black,
                  ),
                  segments: const [
                    ButtonSegment(value: 0, label: Text('Ground')),
                    ButtonSegment(value: 1, label: Text('Levels')),
                    ButtonSegment(value: 2, label: Text('Missing')),
                  ],
                  selected: {_view},
                  onSelectionChanged: (value) => setState(() {
                    _view = value.first;
                    for (final material in _materials) {
                      material.parameters.setFloat('view', _view.toDouble());
                    }
                  }),
                ),
                _slider('Path', _pathWidth, 0.4, 4, (v) {
                  _pathWidth = v;
                  _paint();
                }),
                _slider('Stones', _stones, 0, 1, (v) {
                  _stones = v;
                  _paint();
                }),
                _slider('Height', _height, 0.4, 60, (v) => _height = v),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _slider(
    String label,
    double value,
    double min,
    double max,
    ValueChanged<double> onChanged,
  ) => Row(
    children: [
      SizedBox(
        width: 60,
        child: Text(label, style: const TextStyle(color: Colors.white)),
      ),
      Expanded(
        child: Slider(
          value: value,
          min: min,
          max: max,
          onChanged: (v) => setState(() => onChanged(v)),
        ),
      ),
    ],
  );
}
