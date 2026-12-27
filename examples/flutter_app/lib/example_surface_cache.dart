import 'dart:math';

import 'package:flutter/material.dart' hide Material;
import 'package:flutter/scheduler.dart';
import 'package:flutter_scene/scene.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';

enum _Mode {
  none('None'),
  field('Field'),
  cache('Surface cache');

  const _Mode(this.label);

  final String label;
}

/// Two rooms with a doorway between them, one lit by the sun through a window
/// and one by a lamp and a glowing panel. The camera walks from one to the
/// other, so the indirect light of a room it enters has to appear fast and
/// stay still. Switches between no global illumination, the irradiance field,
/// and the surface cache, with the frame rate of each.
class ExampleSurfaceCache extends StatefulWidget {
  const ExampleSurfaceCache({super.key});

  @override
  State<ExampleSurfaceCache> createState() => _ExampleSurfaceCacheState();
}

class _ExampleSurfaceCacheState extends State<ExampleSurfaceCache> {
  final Scene _scene = Scene();
  final PointLight _lamp = PointLight(
    color: vm.Vector3(1, 0.8, 0.55),
    intensity: 5,
    castsShadow: true,
  );
  late final Node _ball;
  var _mode = _Mode.cache;
  var _isWalking = true;
  var _isLampOn = true;
  var _walked = 0.0;
  Duration _lastElapsed = Duration.zero;

  final Stopwatch _clock = Stopwatch()..start();
  int _frames = 0;
  final ValueNotifier<double> _fps = ValueNotifier(0);

  @override
  void initState() {
    super.initState();
    _build();
    _apply();
    SchedulerBinding.instance.addTimingsCallback(_countFrames);
  }

  @override
  void dispose() {
    SchedulerBinding.instance.removeTimingsCallback(_countFrames);
    _fps.dispose();
    _scene.dispose();
    super.dispose();
  }

  void _countFrames(List<FrameTiming> timings) {
    _frames += timings.length;
    if (_clock.elapsedMilliseconds < 1000) return;
    _fps.value = _frames * 1000 / _clock.elapsedMilliseconds;
    _frames = 0;
    _clock.reset();
  }

  void _apply() {
    _scene.globalIllumination
      ..enabled = _mode != _Mode.none
      ..technique = _mode == _Mode.cache
          ? GlobalIlluminationTechnique.surfaceCache
          : GlobalIlluminationTechnique.irradianceField
      ..feed = IrradianceFeed.rayTraced.isSupported
          ? IrradianceFeed.rayTraced
          : IrradianceFeed.screenSpace;
  }

  void _build() {
    _scene.directionalLight = DirectionalLight(
      direction: vm.Vector3(0.75, -0.55, 0.3),
      intensity: 6,
      castsShadow: true,
      shadowMaxDistance: 30,
    );
    PhysicallyBasedMaterial matte(double red, double green, double blue) =>
        PhysicallyBasedMaterial()
          ..baseColorFactor = vm.Vector4(red, green, blue, 1)
          ..metallicFactor = 0
          ..roughnessFactor = 0.9;
    final white = matte(0.8, 0.79, 0.76);
    final red = matte(0.7, 0.12, 0.08);
    final blue = matte(0.1, 0.2, 0.6);
    final wood = matte(0.45, 0.28, 0.15);
    // A box from one corner to the other.
    void box(vm.Vector3 low, vm.Vector3 high, Material material) => _scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(high - low), material),
        localTransform: vm.Matrix4.translation((low + high) * 0.5),
      ),
    );

    // Floor, ceiling, and outer walls.
    box(vm.Vector3(-8.3, -0.3, -4.3), vm.Vector3(8.3, 0, 4.3), wood);
    box(vm.Vector3(-8.3, 3, -4.3), vm.Vector3(8.3, 3.3, 4.3), white);
    box(vm.Vector3(-8.3, 0, -4.3), vm.Vector3(8.3, 3, -4), white);
    box(vm.Vector3(-8.3, 0, 4), vm.Vector3(8.3, 3, 4.3), white);
    box(vm.Vector3(8, 0, -4), vm.Vector3(8.3, 3, 4), blue);
    // The wall with the window.
    box(vm.Vector3(-8.3, 0, -4), vm.Vector3(-8, 0.8, 4), white);
    box(vm.Vector3(-8.3, 2.5, -4), vm.Vector3(-8, 3, 4), white);
    box(vm.Vector3(-8.3, 0.8, -4), vm.Vector3(-8, 2.5, -2), white);
    box(vm.Vector3(-8.3, 0.8, 1), vm.Vector3(-8, 2.5, 4), white);
    // The wall with the doorway.
    box(vm.Vector3(-0.1, 0, -4), vm.Vector3(0.1, 3, 1), red);
    box(vm.Vector3(-0.1, 0, 2.2), vm.Vector3(0.1, 3, 4), red);
    box(vm.Vector3(-0.1, 2.1, 1), vm.Vector3(0.1, 3, 2.2), red);
    // Furniture.
    box(vm.Vector3(-6, 0, -3.8), vm.Vector3(-3.5, 0.8, -2.8), blue);
    box(vm.Vector3(-5.2, 0, -1.2), vm.Vector3(-3.8, 0.45, -0.2), wood);
    box(vm.Vector3(3, 0, -3.9), vm.Vector3(5.2, 0.5, -1.8), red);
    box(vm.Vector3(6.4, 0, -3.8), vm.Vector3(7.6, 1.9, -3.1), wood);
    box(vm.Vector3(2, 0, -0.4), vm.Vector3(2.1, 1.6, 0.8), white);
    box(
      vm.Vector3(7.9, 1.4, 0.5),
      vm.Vector3(8, 2, 1.6),
      matte(0.1, 0.1, 0.1)
        ..emissiveFactor = vm.Vector4(1, 0.75, 0.4, 1)
        ..emissiveStrength = 6,
    );
    _scene.add(
      Node(localTransform: vm.Matrix4.translationValues(1.4, 1.2, 0.2))
        ..addComponent(PointLightComponent(_lamp)),
    );
    _ball = Node(mesh: Mesh(SphereGeometry(radius: 0.35), white));
    _scene.add(_ball);
  }

  // A loop through both rooms and the doorway.
  Camera _walk(double seconds) {
    final turn = seconds * 0.25;
    vm.Vector3 at(double t) =>
        vm.Vector3(sin(t) * 4.5, 1.65, 1.6 - 1.4 * pow(sin(t), 2));
    final position = at(turn);
    final ahead = at(turn + 0.35);
    return PerspectiveCamera(
      position: position,
      target: vm.Vector3(ahead.x, 1.35, ahead.z - 0.8),
      fovRadiansY: 1.1,
    );
  }

  @override
  Widget build(BuildContext context) {
    final cache = _scene.globalIllumination.surfaceCache;
    final isSupported = GlobalIlluminationTechnique.surfaceCache.isSupported;
    return Stack(
      children: [
        SceneView(
          _scene,
          cameraBuilder: (elapsed) {
            final seconds = elapsed.inMicroseconds / 1e6;
            if (_isWalking) {
              _walked += (elapsed - _lastElapsed).inMicroseconds / 1e6;
            }
            _lastElapsed = elapsed;
            _ball.localTransform = vm.Matrix4.translationValues(
              -4 + sin(seconds) * 1.5,
              1.1,
              1.2,
            );
            return _walk(_walked);
          },
        ),
        ExampleOverlay.bottomLeftPanel(
          child: Theme(
            // The panel is dark whatever the app's theme.
            data: ThemeData.dark(),
            child: ExamplePanelCard(
              icon: Icons.lightbulb,
              title: 'Global illumination',
              width: 360,
              body: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  SegmentedButton<_Mode>(
                    segments: [
                      for (final mode in _Mode.values)
                        ButtonSegment(value: mode, label: Text(mode.label)),
                    ],
                    selected: {_mode},
                    showSelectedIcon: false,
                    onSelectionChanged: (selection) => setState(() {
                      _mode = selection.single;
                      _apply();
                    }),
                  ),
                  ListTile(
                    title: ValueListenableBuilder(
                      valueListenable: _fps,
                      builder: (context, fps, _) =>
                          Text('${fps.toStringAsFixed(0)} fps'),
                    ),
                    subtitle: _mode == _Mode.cache && !isSupported
                        ? const Text('No compute here, so the field is used.')
                        : null,
                  ),
                  SwitchListTile(
                    title: const Text('Walk'),
                    value: _isWalking,
                    onChanged: (value) => setState(() => _isWalking = value),
                  ),
                  SwitchListTile(
                    title: const Text('Lamp'),
                    value: _isLampOn,
                    onChanged: (value) => setState(() {
                      _isLampOn = value;
                      _lamp.intensity = value ? 5 : 0;
                    }),
                  ),
                  if (_mode == _Mode.cache && isSupported) ...[
                    ListTile(
                      title: const Text('Debug view'),
                      trailing: DropdownButton(
                        value: cache.debugView,
                        onChanged: (value) =>
                            setState(() => cache.debugView = value!),
                        items: [
                          for (final view in SurfaceCacheDebugView.values)
                            DropdownMenuItem(
                              value: view,
                              child: Text(view.name),
                            ),
                        ],
                      ),
                    ),
                    ListTile(
                      title: Text('${cache.raysPerPatch} rays per patch'),
                      subtitle: Slider(
                        min: 0,
                        max: 5,
                        divisions: 5,
                        value: log(cache.raysPerPatch) / ln2,
                        onChanged: (value) => setState(
                          () => cache.raysPerPatch = 1 << value.round(),
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }
}
