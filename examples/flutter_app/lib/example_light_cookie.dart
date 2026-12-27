// A directional light cookie: a texture projected along the sun that scales its
// light. Drifting clouds, light through a canopy and a lattice are the same
// courtyard under three small textures.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart' hide Material;
import 'package:flutter_scene/scene.dart';
import 'package:vector_math/vector_math.dart' as vm;

import 'example_overlay.dart';
import 'example_panel.dart';
import 'example_settings.dart';

/// A cookie, with the size and drift that suit it.
enum _Pattern {
  clouds('Clouds', size: 70, wind: 4),
  canopy('Canopy', size: 9, wind: 0.25),
  lattice('Lattice', size: 1.6, wind: 0);

  const _Pattern(this.label, {required this.size, required this.wind});

  final String label;

  /// Metres one tile of the texture covers.
  final double size;

  /// Metres a second it moves.
  final double wind;
}

class ExampleLightCookie extends StatefulWidget {
  const ExampleLightCookie({super.key});

  @override
  State<ExampleLightCookie> createState() => _ExampleLightCookieState();
}

class _ExampleLightCookieState extends State<ExampleLightCookie> {
  final Scene scene = Scene();
  late final Map<_Pattern, Texture2D> _cookies = {
    _Pattern.clouds: _paint(_cloudCover()),
    _Pattern.canopy: _paint(_leafGaps()),
    _Pattern.lattice: _paint(_bars),
  };

  _Pattern _pattern = _Pattern.clouds;
  bool _enabled = true;
  double _strength = 0.9;
  late double _size = _pattern.size;
  late double _wind = _pattern.wind;
  final vm.Vector2 _offset = vm.Vector2.zero();

  @override
  void initState() {
    super.initState();
    _build();
  }

  void _build() {
    PhysicallyBasedMaterial matte(double r, double g, double b) =>
        PhysicallyBasedMaterial()
          ..baseColorFactor = vm.Vector4(r, g, b, 1)
          ..metallicFactor = 0
          ..roughnessFactor = 0.85
          ..vertexColorWeight = 0;
    void place(
      Geometry geometry,
      PhysicallyBasedMaterial material,
      double x,
      double y,
      double z,
    ) => scene.add(
      Node(
        mesh: Mesh(geometry, material),
        localTransform: vm.Matrix4.translationValues(x, y, z),
      ),
    );

    final stone = matte(0.72, 0.66, 0.56);
    place(
      PlaneGeometry(width: 160, depth: 160),
      matte(0.34, 0.42, 0.22),
      0,
      0,
      0,
    );
    place(CuboidGeometry(vm.Vector3(16, 0.3, 16)), stone, 0, 0, 0);
    place(CuboidGeometry(vm.Vector3(16, 4.5, 0.5)), stone, 0, 2.25, -8);

    final column = CuboidGeometry(vm.Vector3(0.6, 4, 0.6));
    final beam = CuboidGeometry(vm.Vector3(0.7, 0.5, 14));
    for (final x in const [-6.5, 6.5]) {
      for (var z = -5.0; z <= 7; z += 4) {
        place(column, stone, x, 2.15, z);
      }
      place(beam, stone, x, 4.4, 1);
    }
    place(SphereGeometry(radius: 1.1), matte(0.8, 0.3, 0.2), -1.8, 1.25, 0.5);
    place(
      CuboidGeometry(vm.Vector3(1.6, 1.6, 1.6)),
      matte(0.25, 0.45, 0.7),
      1.8,
      0.95,
      -1.5,
    );
  }

  static const _texels = 256;

  /// A texture of [light], which gives the light let through at a coordinate
  /// from 0 to 1.
  static Texture2D _paint(double Function(double u, double v) light) {
    final bytes = Uint8List(_texels * _texels * 4);
    for (var i = 0; i < _texels * _texels; i++) {
      final value = light(
        (i % _texels + 0.5) / _texels,
        (i ~/ _texels + 0.5) / _texels,
      );
      final byte = (value.clamp(0.0, 1.0) * 255).round();
      bytes
        ..[i * 4] = byte
        ..[i * 4 + 1] = byte
        ..[i * 4 + 2] = byte
        ..[i * 4 + 3] = 255;
    }
    return Texture2D.fromPixels(
      bytes,
      _texels,
      _texels,
      content: TextureContent.data,
    );
  }

  /// Four octaves of noise that repeats, cut to patches with soft edges.
  static double Function(double, double) _cloudCover() {
    final random = math.Random(5);
    final grid = List.generate(32 * 32, (_) => random.nextDouble());
    double noise(double u, double v, int cells) {
      final x = u * cells, y = v * cells;
      final x0 = x.floor(), y0 = y.floor();
      double smooth(double t) => t * t * (3 - 2 * t);
      final fx = smooth(x - x0), fy = smooth(y - y0);
      double at(int i, int j) => grid[(j % cells) * 32 + i % cells];
      final top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
      final bottom =
          at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
      return top + (bottom - top) * fy;
    }

    return (u, v) {
      final density =
          noise(u, v, 4) * 0.5 +
          noise(u, v, 8) * 0.27 +
          noise(u, v, 16) * 0.15 +
          noise(u, v, 32) * 0.08;
      return 1 - ((density - 0.44) / 0.14).clamp(0.0, 1.0);
    };
  }

  /// Round spots of light, as the gaps between leaves throw.
  static double Function(double, double) _leafGaps() {
    final random = math.Random(9);
    final gaps = [
      for (var i = 0; i < 90; i++)
        (
          x: random.nextDouble(),
          y: random.nextDouble(),
          radius: 0.02 + 0.045 * random.nextDouble(),
          light: 0.5 + 0.5 * random.nextDouble(),
        ),
    ];
    // The way round the edge, so that the texture tiles.
    double wrapped(double d) => d - d.roundToDouble();
    return (u, v) {
      var light = 0.06;
      for (final gap in gaps) {
        final dx = wrapped(u - gap.x), dy = wrapped(v - gap.y);
        final edge = 1 - math.sqrt(dx * dx + dy * dy) / gap.radius;
        light = math.max(light, gap.light * (edge * 2.5).clamp(0.0, 1.0));
      }
      return light;
    };
  }

  static double _bars(double u, double v) {
    double bar(double t) =>
        (((0.5 - (t - 0.5).abs()) - 0.08) / 0.02).clamp(0.0, 1.0);
    return bar(u) * bar(v);
  }

  void _tick(Duration elapsed, double deltaSeconds) {
    exampleSettings.applyTo(scene);
    _offset.x += _wind * deltaSeconds;
    scene.directionalLight
      ?..cookie = _enabled ? _cookies[_pattern]!.sampledTexture : null
      ..cookieSize = vm.Vector2.all(_size)
      ..cookieOffset = _offset
      ..cookieStrength = _strength;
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
            final angle =
                0.5 + 0.35 * math.sin(elapsed.inMicroseconds / 1e6 * 0.15);
            return PerspectiveCamera(
              position: vm.Vector3(
                19 * math.sin(angle),
                9,
                19 * math.cos(angle),
              ),
              target: vm.Vector3(0, 1.2, 0),
            );
          },
          onTick: _tick,
        ),
      ),
      ExampleOverlay.bottomLeftPanel(
        child: ExamplePanelCard(
          icon: Icons.filter_drama,
          title: 'Light cookie',
          width: 340,
          body: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text(
                  'Cookie',
                  style: TextStyle(color: Colors.white),
                ),
                value: _enabled,
                onChanged: (on) => setState(() => _enabled = on),
              ),
              SegmentedButton<_Pattern>(
                showSelectedIcon: false,
                style: SegmentedButton.styleFrom(
                  foregroundColor: Colors.white,
                  selectedForegroundColor: Colors.black,
                ),
                segments: [
                  for (final pattern in _Pattern.values)
                    ButtonSegment(value: pattern, label: Text(pattern.label)),
                ],
                selected: {_pattern},
                onSelectionChanged: (value) => setState(() {
                  _pattern = value.first;
                  _size = _pattern.size;
                  _wind = _pattern.wind;
                }),
              ),
              _slider('Strength', _strength, 0, 1, (v) => _strength = v),
              _slider('Size', _size, 0.5, 120, (v) => _size = v),
              _slider('Wind', _wind, 0, 15, (v) => _wind = v),
            ],
          ),
        ),
      ),
    ],
  );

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
          onChanged: (v) => setState(() => onChanged(v)),
        ),
      ),
    ],
  );
}
