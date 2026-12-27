// Measured light profiles: a lamp's intensity by angle, read from the IES files
// luminaire makers publish. The five lamps are the same point light at the same
// intensity; only the profile differs.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart' hide Material;
import 'package:flutter_scene/scene.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';
import 'example_settings.dart';

/// The profile an IES file (LM-63) holds: its candela by angle from straight
/// down (the first sample) to straight up (the last), averaged around the lamp
/// and scaled to a peak of 1.
Float32List readIesProfile(String source, {int samples = 181}) {
  final tilt = RegExp(r'^TILT=NONE\s*$', multiLine: true).firstMatch(source);
  if (tilt == null) {
    throw const FormatException('Not an IES file with TILT=NONE');
  }
  final values = [
    for (final word
        in source.substring(tilt.end).trim().split(RegExp(r'[\s,]+')))
      double.parse(word),
  ];
  // Thirteen values describe the lamp; the third and fourth count the angles.
  final verticals = values[3].toInt(), horizontals = values[4].toInt();
  final angles = values.sublist(13, 13 + verticals);
  final candela = values.sublist(13 + verticals + horizontals);
  final average = [
    for (var v = 0; v < verticals; v++)
      [
            for (var h = 0; h < horizontals; h++) candela[h * verticals + v],
          ].reduce((a, b) => a + b) /
          horizontals,
  ];
  final peak = average.reduce(math.max);

  double at(double angle) {
    if (angle < angles.first || angle > angles.last) return 0;
    final after = angles.indexWhere((a) => a >= angle);
    if (after == 0) return average.first;
    final from = angles[after - 1], to = angles[after];
    final t = (angle - from) / (to - from);
    return average[after - 1] + (average[after] - average[after - 1]) * t;
  }

  return Float32List.fromList([
    for (var i = 0; i < samples; i++) at(180 * i / (samples - 1)) / peak,
  ]);
}

class ExampleLightProfiles extends StatefulWidget {
  const ExampleLightProfiles({super.key});

  @override
  State<ExampleLightProfiles> createState() => _ExampleLightProfilesState();
}

class _ExampleLightProfilesState extends State<ExampleLightProfiles> {
  static const _spacing = 2.2;

  final Scene scene = Scene();
  final List<({String name, Float32List profile, PointLight light, Node node})>
  _lamps = [];

  bool _profiles = true;
  double _intensity = 5;
  double _tilt = 0;
  double _distance = 0.3;

  @override
  void initState() {
    super.initState();
    _build();
    _update();
  }

  void _build() {
    final plaster = PhysicallyBasedMaterial()
      ..baseColorFactor = vm.Vector4(0.72, 0.68, 0.62, 1)
      ..metallicFactor = 0
      ..roughnessFactor = 0.9
      ..vertexColorWeight = 0;
    final wood = PhysicallyBasedMaterial()
      ..baseColorFactor = vm.Vector4(0.24, 0.14, 0.08, 1)
      ..metallicFactor = 0
      ..roughnessFactor = 0.35
      ..vertexColorWeight = 0;
    final bulb = UnlitMaterial()..baseColorFactor = vm.Vector4(4, 3.4, 2.6, 1);
    void place(
      vm.Vector3 size,
      PhysicallyBasedMaterial material,
      vm.Vector3 at,
    ) => scene.add(
      Node(
        mesh: Mesh(CuboidGeometry(size), material),
        localTransform: vm.Matrix4.translation(at),
      ),
    );
    place(vm.Vector3(16, 4.4, 0.2), plaster, vm.Vector3(0, 2.2, -0.1));
    place(vm.Vector3(16, 0.2, 9), wood, vm.Vector3(0, -0.1, 4.5));

    for (final (i, MapEntry(key: name, value: file))
        in _files.entries.indexed) {
      final light = PointLight(color: vm.Vector3(1, 0.83, 0.62), range: 14);
      final node = Node(
        mesh: Mesh(SphereGeometry(radius: 0.05), bulb),
        localTransform: vm.Matrix4.translationValues(
          (i - (_files.length - 1) / 2) * _spacing,
          2.7,
          _distance,
        ),
      )..addComponent(PointLightComponent(light));
      scene.add(node);
      _lamps.add((
        name: name,
        profile: readIesProfile(file),
        light: light,
        node: node,
      ));
    }
  }

  void _update() {
    for (final (:light, :node, :profile, name: _) in _lamps) {
      light
        ..intensity = _intensity
        ..photometry = _profiles ? profile : null
        // From straight down towards the room.
        ..photometryAxis = vm.Vector3(0, -math.cos(_tilt), math.sin(_tilt));
      final at = node.localTransform.getTranslation();
      node.localTransform = vm.Matrix4.translationValues(at.x, at.y, _distance);
    }
  }

  @override
  void dispose() {
    scene.removeAll();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Stack(
    children: [
      Positioned.fill(
        child: SceneView(
          scene,
          cameraBuilder: (elapsed) {
            final sway = math.sin(elapsed.inMicroseconds / 1e6 * 0.2);
            return PerspectiveCamera(
              position: vm.Vector3(2.5 * sway, 2, 8.5),
              target: vm.Vector3(0.6 * sway, 1.7, 0),
            );
          },
          onTick: (elapsed, deltaSeconds) => exampleSettings.applyTo(scene),
        ),
      ),
      ExampleOverlay.bottomLeftPanel(
        child: ExamplePanelCard(
          icon: Icons.light,
          title: 'Light profiles',
          width: 340,
          body: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  for (final lamp in _lamps)
                    Expanded(
                      child: Column(
                        children: [
                          AspectRatio(
                            aspectRatio: 1,
                            child: CustomPaint(
                              painter: _ProfilePainter(
                                _profiles ? lamp.profile : null,
                              ),
                            ),
                          ),
                          Text(
                            lamp.name,
                            textAlign: TextAlign.center,
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 10,
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text(
                  'Profiles',
                  style: TextStyle(color: Colors.white),
                ),
                value: _profiles,
                onChanged: (on) => _set(() => _profiles = on),
              ),
              _slider('Intensity', _intensity, 0, 20, (v) => _intensity = v),
              _slider('Tilt', _tilt, 0, math.pi / 2, (v) => _tilt = v),
              _slider('Distance', _distance, 0.1, 1.5, (v) => _distance = v),
            ],
          ),
        ),
      ),
    ],
  );

  void _set(VoidCallback change) => setState(() {
    change();
    _update();
  });

  Widget _slider(
    String label,
    double value,
    double min,
    double max,
    ValueChanged<double> onChanged,
  ) => Row(
    children: [
      SizedBox(
        width: 64,
        child: Text(label, style: const TextStyle(color: Colors.white)),
      ),
      Expanded(
        child: Slider(
          value: value,
          min: min,
          max: max,
          onChanged: (v) => _set(() => onChanged(v)),
        ),
      ),
    ],
  );
}

/// The polar curve printed on a luminaire's data sheet: the further from the
/// middle, the brighter in that direction. A null profile is a circle.
class _ProfilePainter extends CustomPainter {
  const _ProfilePainter(this.profile);

  final Float32List? profile;

  @override
  void paint(Canvas canvas, Size size) {
    final center = size.center(Offset.zero);
    final radius = size.shortestSide * 0.42;
    final grid = Paint()
      ..color = Colors.white24
      ..style = PaintingStyle.stroke;
    canvas
      ..drawCircle(center, radius, grid)
      ..drawCircle(center, radius / 2, grid);

    final samples = profile ?? Float32List.fromList([1, 1]);
    const steps = 180;
    final path = Path();
    for (var i = 0; i <= steps * 2; i++) {
      final angle = math.pi * i / steps;
      final fromAxis = (i <= steps ? i : steps * 2 - i) / steps;
      final sample = samples[(fromAxis * (samples.length - 1)).round()];
      final point =
          center + Offset(math.sin(angle), math.cos(angle)) * (radius * sample);
      if (i == 0) {
        path.moveTo(point.dx, point.dy);
      } else {
        path.lineTo(point.dx, point.dy);
      }
    }
    canvas
      ..drawPath(path, Paint()..color = const Color(0x55FFC76B))
      ..drawPath(
        path,
        Paint()
          ..color = const Color(0xFFFFC76B)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
  }

  @override
  bool shouldRepaint(_ProfilePainter old) => old.profile != profile;
}

const _files = {
  'Narrow spot': '''
IESNA:LM-63-2002
[TEST] Example data
[LUMINAIRE] Narrow spot
TILT=NONE
1 -1 1 19 1 1 2 0 0 0
1 1 10
0 5 10 15 20 25 30 35 40 45
50 55 60 65 70 75 80 85 90
0
2460 2200 1574 904 424 175 77 46 36 30
25 20 15 11 7 4 2 0 0
''',
  'Wide flood': '''
IESNA:LM-63-2002
[TEST] Example data
[LUMINAIRE] Wide flood
TILT=NONE
1 -1 1 19 1 1 2 0 0 0
1 1 10
0 5 10 15 20 25 30 35 40 45
50 55 60 65 70 75 80 85 90
0
900 895 880 854 820 777 725 667 603 535
464 391 318 247 180 119 65 23 0
''',
  'Batwing': '''
IESNA:LM-63-2002
[TEST] Example data
[LUMINAIRE] Batwing
TILT=NONE
1 -1 1 19 1 1 2 0 0 0
1 1 10
0 5 10 15 20 25 30 35 40 45
50 55 60 65 70 75 80 85 90
0
260 260 263 286 376 605 1000 1420 1599 1391
942 519 261 145 96 68 45 23 0
''',
  'Up and down': '''
IESNA:LM-63-2002
[TEST] Example data
[LUMINAIRE] Up and down
TILT=NONE
1 -1 1 37 1 1 2 0 0 0
1 1 10
0 5 10 15 20 25 30 35 40 45
50 55 60 65 70 75 80 85 90 95
100 105 110 115 120 125 130 135 140 145
150 155 160 165 170 175 180
0
1320 1276 1153 972 763 556 376 236 138 77
44 29 23 21 20 20 20 20 20 20
20 20 20 21 23 29 44 77 138 236
376 556 763 972 1153 1276 1320
''',
  'Ringed': '''
IESNA:LM-63-2002
[TEST] Example data
[LUMINAIRE] Ringed
TILT=NONE
1 -1 1 19 1 1 2 0 0 0
1 1 10
0 5 10 15 20 25 30 35 40 45
50 55 60 65 70 75 80 85 90
0
1500 1006 380 634 1171 972 370 255 526 522
228 71 107 112 47 8 3 1 0
''',
};
