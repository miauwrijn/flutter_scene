// The prepass's surfaces (RenderInput.surfaces) are three color targets in one
// pass, which Impeller's GLES backend aborts on, so they are produced only
// where the backend draws several. The normals they imply come either way.
@TestOn('vm')
library;

import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
// ignore: implementation_imports
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

import 'support/gpu_available.dart';

class _SurfacesProbe extends CustomRenderPass {
  bool ran = false;
  bool albedo = false;
  bool normal = false;
  bool geometricNormals = false;

  @override
  String get name => 'surfaces_probe';

  @override
  RenderStage get stage => RenderStage.afterDepthPrepass;

  @override
  Set<RenderInput> get inputs => const {RenderInput.surfaces};

  @override
  void execute(RenderPassContext context) {
    ran = true;
    albedo = context.sceneSurfaceAlbedo != null;
    normal = context.sceneSurfaceNormal != null;
    // The normals ride the linear depth's other channels.
    geometricNormals =
        context.sceneDepthLinear?.format == gpu.PixelFormat.r32g32b32a32Float;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final noGpu = gpuAvailable()
      ? null
      : 'Requires a GPU device: --enable-impeller --enable-flutter-gpu.';

  test('surfaces are produced only where several targets are', () async {
    await Scene.initializeStaticResources();
    final probe = _SurfacesProbe();
    final scene = Scene()
      ..prepassSurfaceColors = (
        albedo: (_) => Vector4.all(1),
        normal: (_) => Vector4.all(1),
      )
      ..add(
        Node(
          mesh: Mesh(CuboidGeometry(Vector3.all(1)), PhysicallyBasedMaterial()),
        )..position = Vector3(0, 0, -3),
      )
      ..addRenderPass(probe);
    scene.render(
      PerspectiveCamera(
        position: Vector3.zero(),
        target: Vector3(0, 0, -1),
        up: Vector3(0, 1, 0),
      ),
      ui.Canvas(ui.PictureRecorder()),
      viewport: const ui.Rect.fromLTWH(0, 0, 32, 32),
      pixelRatio: 1.0,
    );
    scene.dispose();
    final several = gpu.gpuHost.capabilities.multipleColorAttachments;
    printOnFailure('multipleColorAttachments: $several');
    expect(probe.ran, isTrue);
    expect(probe.albedo, several);
    expect(probe.normal, several);
    expect(probe.geometricNormals, isTrue);
  }, skip: noGpu);
}
