import 'dart:math';

import 'package:flutter/material.dart';
import 'package:flutter_scene/scene.dart' hide Material;
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';

/// A long street of blocks and thin fences under the sun, a spot light, a point
/// light and a glowing panel, whose shadows are a virtual shadow map or the
/// usual cascades and tiles. Thin shadows near the camera and the outlines of
/// far ones show the difference, and only the virtual shadow map has the
/// panel's.
class ExampleVirtualShadows extends StatefulWidget {
  const ExampleVirtualShadows({super.key});

  @override
  State<ExampleVirtualShadows> createState() => _ExampleVirtualShadowsState();
}

class _ExampleVirtualShadowsState extends State<ExampleVirtualShadows> {
  final Scene _scene = Scene();
  final DirectionalLight _sun = DirectionalLight(
    direction: vm.Vector3(-0.6, -0.7, 0.35),
    intensity: 3.5,
    castsShadow: true,
    shadowMaxDistance: 150,
    shadowSoftness: 0.02,
  );
  final SpotLightComponent _spot = SpotLightComponent(
    SpotLight(
      color: vm.Vector3(1, 0.8, 0.5),
      intensity: 120,
      direction: vm.Vector3(0.3, -1, -0.4),
      castsShadow: true,
    ),
  );
  final PointLightComponent _point = PointLightComponent(
    PointLight(
      color: vm.Vector3(0.5, 0.7, 1),
      intensity: 40,
      castsShadow: true,
    ),
  );
  final RectAreaLightComponent _panel = RectAreaLightComponent(
    RectAreaLight(
      color: vm.Vector3(1, 0.5, 0.6),
      intensity: 12,
      width: 1.6,
      height: 0.8,
      range: 12,
      castsShadow: true,
    ),
  );
  late final Node _ball;
  bool _isBallMoving = true;

  @override
  void initState() {
    super.initState();
    _scene
      ..directionalLight = _sun
      ..virtualShadowMap = VirtualShadowMap();
    _scene.add(
      Node(localTransform: vm.Matrix4.translationValues(-2.4, 3.5, 6))
        ..addComponent(_spot),
    );
    _scene.add(
      Node(localTransform: vm.Matrix4.translationValues(2, 1.6, 9))
        ..addComponent(_point),
    );
    _scene.add(
      Node(
        localTransform: vm.Matrix4.translationValues(0, 2.6, -0.5)
          ..rotateX(-pi / 2),
      )..addComponent(_panel),
    );
    PhysicallyBasedMaterial matte(double red, double green, double blue) =>
        PhysicallyBasedMaterial()
          ..baseColorFactor = vm.Vector4(red, green, blue, 1)
          ..metallicFactor = 0
          ..roughnessFactor = 0.9;
    void addBox(
      vm.Vector3 size,
      vm.Vector3 center,
      PhysicallyBasedMaterial material,
    ) => _scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(size), material),
        localTransform: vm.Matrix4.translation(center),
      ),
    );

    addBox(
      vm.Vector3(400, 0.2, 400),
      vm.Vector3(0, -0.1, 0),
      matte(0.55, 0.55, 0.5),
    );
    final wood = matte(0.5, 0.32, 0.18);
    final stone = matte(0.45, 0.47, 0.52);
    final random = Random(7);
    for (var row = 0; row < 20; row++) {
      final z = row * 7.0;
      for (final side in const [-1.0, 1.0]) {
        final height = 2 + random.nextDouble() * 5;
        addBox(
          vm.Vector3(3, height, 3),
          vm.Vector3(side * 6, height / 2, z),
          stone,
        );
        for (var post = 0; post < 14; post++) {
          addBox(
            vm.Vector3(0.05, 1.1, 0.05),
            vm.Vector3(side * 3, 0.55, z + 1.7 + post * 0.28),
            wood,
          );
        }
        addBox(
          vm.Vector3(0.03, 0.08, 3.8),
          vm.Vector3(side * 3, 0.95, z + 3.5),
          wood,
        );
      }
    }
    _ball = Node(
      mesh: Mesh(SphereGeometry(radius: 0.5), matte(0.8, 0.3, 0.2)),
      localTransform: vm.Matrix4.translationValues(0, 1.2, 2),
    );
    _scene.add(_ball);
  }

  @override
  void dispose() {
    _scene.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final virtual = _scene.virtualShadowMap;
    return Stack(
      children: [
        SceneView(
          _scene,
          cameraBuilder: (elapsed) {
            final seconds = elapsed.inMicroseconds / 1e6;
            if (_isBallMoving) {
              _ball.localTransform = vm.Matrix4.translationValues(
                sin(seconds * 1.5) * 1.8,
                1.2,
                2,
              );
            }
            final sway = sin(seconds * 0.2);
            return PerspectiveCamera(
              position: vm.Vector3(sway * 1.8, 2, -6 + sway * 2),
              target: vm.Vector3(sway * 0.5, 0.8, 4),
            );
          },
        ),
        ExampleOverlay.bottomLeftPanel(
          child: ExamplePanelCard(
            icon: Icons.wb_sunny,
            title: 'Virtual shadow map',
            width: 340,
            body: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                SwitchListTile(
                  title: const Text('Virtual shadow map'),
                  value: virtual != null,
                  onChanged: (value) => setState(
                    () => _scene.virtualShadowMap = value
                        ? VirtualShadowMap()
                        : null,
                  ),
                ),
                SwitchListTile(
                  title: const Text('Move the ball'),
                  value: _isBallMoving,
                  onChanged: (value) => setState(() => _isBallMoving = value),
                ),
                SwitchListTile(
                  title: const Text('Soft edges (PCSS)'),
                  value: _sun.shadowFilter == DirectionalShadowFilter.pcss,
                  onChanged: (value) => setState(() {
                    _sun.shadowFilter = value
                        ? DirectionalShadowFilter.pcss
                        : DirectionalShadowFilter.rotatedPoisson;
                    _sun.shadowSoftness = value ? 0.2 : 0.02;
                  }),
                ),
                if (virtual != null) ...[
                  ListTile(
                    title: const Text('Debug view'),
                    trailing: DropdownButton(
                      value: virtual.debugView,
                      onChanged: (value) =>
                          setState(() => virtual.debugView = value!),
                      items: [
                        for (final view in VirtualShadowDebugView.values)
                          DropdownMenuItem(value: view, child: Text(view.name)),
                      ],
                    ),
                  ),
                  ListTile(
                    title: const Text('Light shown'),
                    trailing: DropdownButton<Component?>(
                      value: virtual.debugLight,
                      onChanged: (value) =>
                          setState(() => virtual.debugLight = value),
                      items: [
                        const DropdownMenuItem(child: Text('Sun')),
                        DropdownMenuItem(
                          value: _spot,
                          child: const Text('Spot'),
                        ),
                        DropdownMenuItem(
                          value: _point,
                          child: const Text('Point'),
                        ),
                        DropdownMenuItem(
                          value: _panel,
                          child: const Text('Panel'),
                        ),
                      ],
                    ),
                  ),
                  ListTile(
                    title: Text(
                      'Detail bias ${virtual.lodBias.toStringAsFixed(1)}',
                    ),
                    subtitle: Slider(
                      min: -1,
                      max: 4,
                      value: virtual.lodBias,
                      onChanged: (value) =>
                          setState(() => virtual.lodBias = value),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }
}
