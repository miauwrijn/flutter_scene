import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:vector_math/vector_math.dart';

/// A view of a [VirtualGeometryTables]: what one frame's pipeline is run for.
class VirtualGeometryView {
  VirtualGeometryView({
    required this.viewProjection,
    required this.eyeX,
    required this.eyeY,
    required this.eyeZ,
    required this.width,
    required this.height,
    required this.projectionScale,
    this.pixelError = 1,
    this.nearClamp = 0.01,
    this.near = 0.1,
    this.softwarePixels = 8,
    this.edgeSlack = 0.7,
  }) : assert(viewProjection.length == 16);

  /// The inverse of a column-major 4x4 matrix.
  static Float64List inverseOf(Float64List m) => _inverse(m);

  /// The inverse of the view-projection [m] as seen from its own eye at ([ex],
  /// [ey], [ez]). The point it gives for a pixel is relative to the eye.
  ///
  /// Subtracting the eye from a world position instead would lose the direction
  /// to rounding when the eye is far from the origin.
  static Float64List eyeRelativeInverse(
    Float64List m,
    double ex,
    double ey,
    double ez,
  ) {
    final r = Float64List.fromList(m);
    final perspective = m[3].abs() + m[7].abs() + m[11].abs() > 1e-9;
    if (perspective) {
      final along = m[2] * m[3] + m[6] * m[7] + m[10] * m[11];
      final unit = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
      r
        ..[12] = 0
        ..[13] = 0
        // Depth growing away from the eye, or reversed.
        ..[14] = along > 0.5 * unit ? -1 : 1
        ..[15] = 0;
    } else {
      for (var k = 0; k < 4; k++) {
        r[12 + k] = m[k] * ex + m[4 + k] * ey + m[8 + k] * ez + m[12 + k];
      }
    }
    return _inverse(r);
  }

  static Float64List _inverse(Float64List m) {
    final inv = Float64List(16);
    inv[0] =
        m[5] * m[10] * m[15] -
        m[5] * m[11] * m[14] -
        m[9] * m[6] * m[15] +
        m[9] * m[7] * m[14] +
        m[13] * m[6] * m[11] -
        m[13] * m[7] * m[10];
    inv[4] =
        -m[4] * m[10] * m[15] +
        m[4] * m[11] * m[14] +
        m[8] * m[6] * m[15] -
        m[8] * m[7] * m[14] -
        m[12] * m[6] * m[11] +
        m[12] * m[7] * m[10];
    inv[8] =
        m[4] * m[9] * m[15] -
        m[4] * m[11] * m[13] -
        m[8] * m[5] * m[15] +
        m[8] * m[7] * m[13] +
        m[12] * m[5] * m[11] -
        m[12] * m[7] * m[9];
    inv[12] =
        -m[4] * m[9] * m[14] +
        m[4] * m[10] * m[13] +
        m[8] * m[5] * m[14] -
        m[8] * m[6] * m[13] -
        m[12] * m[5] * m[10] +
        m[12] * m[6] * m[9];
    inv[1] =
        -m[1] * m[10] * m[15] +
        m[1] * m[11] * m[14] +
        m[9] * m[2] * m[15] -
        m[9] * m[3] * m[14] -
        m[13] * m[2] * m[11] +
        m[13] * m[3] * m[10];
    inv[5] =
        m[0] * m[10] * m[15] -
        m[0] * m[11] * m[14] -
        m[8] * m[2] * m[15] +
        m[8] * m[3] * m[14] +
        m[12] * m[2] * m[11] -
        m[12] * m[3] * m[10];
    inv[9] =
        -m[0] * m[9] * m[15] +
        m[0] * m[11] * m[13] +
        m[8] * m[1] * m[15] -
        m[8] * m[3] * m[13] -
        m[12] * m[1] * m[11] +
        m[12] * m[3] * m[9];
    inv[13] =
        m[0] * m[9] * m[14] -
        m[0] * m[10] * m[13] -
        m[8] * m[1] * m[14] +
        m[8] * m[2] * m[13] +
        m[12] * m[1] * m[10] -
        m[12] * m[2] * m[9];
    inv[2] =
        m[1] * m[6] * m[15] -
        m[1] * m[7] * m[14] -
        m[5] * m[2] * m[15] +
        m[5] * m[3] * m[14] +
        m[13] * m[2] * m[7] -
        m[13] * m[3] * m[6];
    inv[6] =
        -m[0] * m[6] * m[15] +
        m[0] * m[7] * m[14] +
        m[4] * m[2] * m[15] -
        m[4] * m[3] * m[14] -
        m[12] * m[2] * m[7] +
        m[12] * m[3] * m[6];
    inv[10] =
        m[0] * m[5] * m[15] -
        m[0] * m[7] * m[13] -
        m[4] * m[1] * m[15] +
        m[4] * m[3] * m[13] +
        m[12] * m[1] * m[7] -
        m[12] * m[3] * m[5];
    inv[14] =
        -m[0] * m[5] * m[14] +
        m[0] * m[6] * m[13] +
        m[4] * m[1] * m[14] -
        m[4] * m[2] * m[13] -
        m[12] * m[1] * m[6] +
        m[12] * m[2] * m[5];
    inv[3] =
        -m[1] * m[6] * m[11] +
        m[1] * m[7] * m[10] +
        m[5] * m[2] * m[11] -
        m[5] * m[3] * m[10] -
        m[9] * m[2] * m[7] +
        m[9] * m[3] * m[6];
    inv[7] =
        m[0] * m[6] * m[11] -
        m[0] * m[7] * m[10] -
        m[4] * m[2] * m[11] +
        m[4] * m[3] * m[10] +
        m[8] * m[2] * m[7] -
        m[8] * m[3] * m[6];
    inv[11] =
        -m[0] * m[5] * m[11] +
        m[0] * m[7] * m[9] +
        m[4] * m[1] * m[11] -
        m[4] * m[3] * m[9] -
        m[8] * m[1] * m[7] +
        m[8] * m[3] * m[5];
    inv[15] =
        m[0] * m[5] * m[10] -
        m[0] * m[6] * m[9] -
        m[4] * m[1] * m[10] +
        m[4] * m[2] * m[9] +
        m[8] * m[1] * m[6] -
        m[8] * m[2] * m[5];
    final det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    for (var i = 0; i < 16; i++) {
      inv[i] /= det;
    }
    return inv;
  }

  /// World to clip space, column-major.
  final Float64List viewProjection;
  final double eyeX, eyeY, eyeZ;

  /// The target, pixels.
  final int width, height;

  /// Pixels per unit at a distance of one (`height / (2 tan(fovY / 2))`).
  final double projectionScale;

  /// The projected error a cluster may have, in pixels.
  final double pixelError;

  /// The distance an error's projection is clamped to (as ClusterCutSelector).
  final double nearClamp;

  /// A cluster reaching nearer than this is the hardware's (clipping).
  final double near;

  /// A cluster whose triangles are at most this many pixels across (its
  /// bounds' span over sqrt triangles) is rastered in software; a larger one
  /// goes to the hardware whole.
  final double softwarePixels;

  /// How far past a triangle, pixels, the visibility counts it as holding a
  /// pixel where it is nearest (the hardware draws with TAA's jitter).
  final double edgeSlack;

  /// The six frustum planes (inward, `nx, ny, nz, d`) of [viewProjection].
  /// (Or the box's [culledBy] gave.)
  late final Float64List planes = _planesOf(viewProjection);

  static Float64List _planesOf(Float64List m) {
    double r(int row, int col) => m[col * 4 + row];
    final out = Float64List(24);
    var p = 0;
    for (final (a, s) in [
      (0, 1.0),
      (0, -1.0),
      (1, 1.0),
      (1, -1.0),
      (2, 1.0),
      (2, -1.0),
    ]) {
      for (var c = 0; c < 4; c++) {
        out[p * 4 + c] = r(3, c) + s * r(a, c);
      }
      final l = math.sqrt(
        out[p * 4] * out[p * 4] +
            out[p * 4 + 1] * out[p * 4 + 1] +
            out[p * 4 + 2] * out[p * 4 + 2],
      );
      // An infinite far plane has no direction and holds everything.
      if (l < 1e-12) {
        out
          ..fillRange(p * 4, p * 4 + 3, 0)
          ..[p * 4 + 3] = 1;
        p++;
        continue;
      }
      for (var c = 0; c < 4; c++) {
        out[p * 4 + c] /= l;
      }
      p++;
    }
    return out;
  }
}

/// One cluster the cut chose, for one drawable (an instance, or a part
/// placement of an assembly instance).
class VirtualGeometryDraw {
  const VirtualGeometryDraw({
    required this.instance,
    required this.placement,
    required this.mesh,
    required this.cluster,
    required this.software,
  });

  final int instance;

  /// The assembly's placement, or -1 for a mesh.
  final int placement;
  final int mesh;

  /// The scene's cluster id (global).
  final int cluster;

  /// Rastered in software (small) or drawn whole by the hardware.
  final bool software;
}

/// A triangle the frame draws: its drawable and its global triangle id.
typedef VirtualGeometryVisible = ({int instance, int placement, int triangle});

/// What a frame's pipeline produced.
class VirtualGeometryFrame {
  /// The instances and placements that survived the cull, with the mesh
  /// each draws (the GPU's drawables).
  final List<({int instance, int placement, int mesh})> drawables = [];
  final List<VirtualGeometryDraw> draws = [];
  final List<VirtualGeometryVisible> visible = [];

  /// Per pixel, the software raster's nearest view distance (infinity: none).
  late Float32List depth;

  /// How many of its parts each assembly instance in view drew. Its far mesh
  /// draws the rest.
  final Map<int, int> assemblyParts = {};

  int instancesCulled = 0, placementsCulled = 0, clustersCulled = 0;
  int softwareTriangles = 0, hardwareTriangles = 0;
}

/// The pipeline on the CPU, step for step what the compute shaders do: instance
/// culling, the choice of clusters, the split by triangle size, and the two
/// occlusion passes. Tests check the GPU's results against it.
///
/// It reads only the packed tables of [VirtualGeometryTables].
class VirtualGeometryReference {
  VirtualGeometryReference(this.scene);

  final VirtualGeometryTables scene;

  /// Whether placements and clusters are found through their trees rather than
  /// by testing all of them. The result is the same.
  bool hierarchy = true;

  /// The items under the tree at [root], transformed by [m], that need testing.
  /// A node that is off screen, or whose largest error is within the allowed
  /// one, is not opened, since every item under it would fail too.
  List<int> _descend(VirtualGeometryView view, Float64List m, int root) {
    final nodes = scene.nodes, items = scene.items;
    final scale = scaleOf(m);
    final out = <int>[];
    final stack = [root];
    while (stack.isNotEmpty) {
      final n = stack.removeLast();
      lastNodes++;
      final o = n * VirtualGeometryTables.nodeTexels * 4;
      final (x, y, z, r) = sphere(m, nodes, o);
      if (_outside(view, x, y, z, r)) continue;
      final error = nodes[o + 8];
      if (error < VirtualGeometryTables.infiniteError) {
        final (ex, ey, ez, er) = sphere(m, nodes, o + 4);
        if (projected(view, error * scale, ex, ey, ez, er) <= view.pixelError) {
          continue;
        }
      }
      final first = nodes[o + 9].round(), count = nodes[o + 10].round();
      if (nodes[o + 11] > 0.5) {
        for (var i = first; i < first + count; i++) {
          out.add(items[i].round());
        }
      } else {
        for (var c = first + count - 1; c >= first; c--) {
          stack.add(c);
        }
      }
    }
    return out;
  }

  /// The nodes the last [run] opened.
  int lastNodes = 0;

  VirtualGeometryFrame run(VirtualGeometryView view, {bool raster = true}) {
    lastNodes = 0;
    final frame = VirtualGeometryFrame();
    final s = scene;
    final inst = s.instances, asm = s.assemblies, pl = s.placements;
    for (var i = 0; i < s.instanceCount; i++) {
      final o = i * VirtualGeometryTables.instanceTexels * 4;
      final m = Float64List(12);
      for (var k = 0; k < 12; k++) {
        m[k] = inst[o + k];
      }
      final kind = inst[o + 12].round();
      if (kind == VirtualGeometryTables.kindDead) continue;
      final id = inst[o + 13].round();
      // A ground card past its own reach (virtualGeometry_instances.comp).
      final reach = inst[o + 19];
      if (reach > 0) {
        final dx = m[3] - view.eyeX, dy = m[7] - view.eyeY;
        final dz = m[11] - view.eyeZ;
        if (dx * dx + dy * dy + dz * dz > reach * reach) continue;
      }
      if (kind == VirtualGeometryTables.kindMesh) {
        if (!_visible(view, m, id)) {
          frame.instancesCulled++;
          continue;
        }
        _cut(view, frame, i, -1, id, m);
        continue;
      }
      // An assembly draws clusters of its far mesh, and each part whose group
      // is too coarse for the screen. When the far mesh's finest level is fine
      // enough at the instance's nearest point, no part can be needed.
      final a = id * VirtualGeometryTables.assemblyTexels * 4;
      final part = asm[a].round(), far = asm[a + 1].round();
      final first = asm[a + 2].round(), n = asm[a + 3].round();
      if (!_visible(view, m, far)) {
        frame.instancesCulled++;
        continue;
      }
      _cut(view, frame, i, -1, far, m);
      var drawn = 0;
      if (!useFar(view, m, far)) {
        final scale = scaleOf(m);
        final root = asm[a + 5].round();
        final order = hierarchy
            ? _descend(view, m, root)
            : [for (var k = 0; k < n; k++) first + k];
        for (final g in order) {
          final k = g - first;
          final p = (first + k) * VirtualGeometryTables.placementTexels * 4;
          final local = Float64List(12);
          for (var j = 0; j < 12; j++) {
            local[j] = pl[p + j];
          }
          final world = compose(m, local);
          if (!_visible(view, world, part)) {
            frame.placementsCulled++;
            continue;
          }
          final (gx, gy, gz, gr) = sphere(m, pl, p + 16);
          if (projected(view, pl[p + 20] * scale, gx, gy, gz, gr) <=
              view.pixelError) {
            continue; // its group's merged leaves stand for it
          }
          drawn++;
          _cut(view, frame, i, first + k, part, world);
        }
      }
      frame.assemblyParts[i] = drawn;
    }
    if (raster) _raster(view, frame);
    return frame;
  }

  /// Whether an assembly instance at [m] needs none of its parts.
  bool useFar(VirtualGeometryView view, Float64List m, int far) {
    final o = far * VirtualGeometryTables.meshTexels * 4;
    final finest = scene.meshes[o + 5];
    final (cx, cy, cz, r) = sphere(m, scene.meshes, o + 8);
    final pixels = projected(view, finest * scaleOf(m), cx, cy, cz, r);
    return pixels <= view.pixelError;
  }

  /// The cluster cut of [mesh] at [m]: the bake's crack-free rule, then the
  /// frustum on the cluster's own bounds, then its raster class.
  void _cut(
    VirtualGeometryView view,
    VirtualGeometryFrame frame,
    int instance,
    int placement,
    int mesh,
    Float64List m,
  ) {
    frame.drawables.add((instance: instance, placement: placement, mesh: mesh));
    final mo = mesh * VirtualGeometryTables.meshTexels * 4;
    final first = scene.meshes[mo].round();
    final count = scene.meshes[mo + 1].round();
    final scale = scaleOf(m);
    final c = scene.clusters;
    final order = hierarchy
        ? _descend(view, m, scene.meshes[mo + 7].round())
        : [for (var k = first; k < first + count; k++) k];
    for (final k in order) {
      final o = k * VirtualGeometryTables.clusterTexels * 4;
      final lodError = c[o + 12], parentError = c[o + 13];
      // The parent first: it fails for most clusters.
      if (parentError < VirtualGeometryTables.infiniteError) {
        final (px, py, pz, pr) = sphere(m, c, o + 8);
        if (projected(view, parentError * scale, px, py, pz, pr) <=
            view.pixelError) {
          continue;
        }
      }
      if (lodError > 0) {
        final (lx, ly, lz, lr) = sphere(m, c, o + 4);
        if (projected(view, lodError * scale, lx, ly, lz, lr) >
            view.pixelError) {
          continue;
        }
      }
      final (bx, by, bz, br) = sphere(m, c, o);
      if (_outside(view, bx, by, bz, br)) {
        frame.clustersCulled++;
        continue;
      }
      // Facing wholly away.
      if (VirtualGeometryTables.backfacing(
        c.sublist(o + 16, o + 20),
        m,
        bx,
        by,
        bz,
        br,
        view.eyeX,
        view.eyeY,
        view.eyeZ,
      )) {
        frame.clustersCulled++;
        continue;
      }
      frame.draws.add(
        VirtualGeometryDraw(
          instance: instance,
          placement: placement,
          mesh: mesh,
          cluster: k,
          software: isSoftware(view, bx, by, bz, br, c[o + 15]),
        ),
      );
    }
  }

  /// Whether a cluster with world bounds (x, y, z, radius) is drawn one whole
  /// triangle at a time: it lies past the near plane, and its triangles span at
  /// most [VirtualGeometryView.softwarePixels].
  static bool isSoftware(
    VirtualGeometryView v,
    double x,
    double y,
    double z,
    double r,
    double triangles,
  ) {
    final dx = x - v.eyeX, dy = y - v.eyeY, dz = z - v.eyeZ;
    final d = math.sqrt(dx * dx + dy * dy + dz * dz);
    if (d - r < v.near * 2) return false;
    final span = 2 * r * v.projectionScale / (d - r);
    return span / math.sqrt(math.max(triangles, 1)) <= v.softwarePixels;
  }

  /// A software triangle whose box spans more pixels than this is not
  /// rastered: it occludes nothing in the depth pass and counts as visible
  /// in the win pass (the hardware draws it).
  static double largeBox(VirtualGeometryView v) {
    final edge = 2 * v.softwarePixels.clamp(16.0, 32.0);
    return edge * edge;
  }

  /// The pixels an [error] at the sphere (x, y, z, r) covers, from its near
  /// side (ClusterCutSelector's rule).
  static double projected(
    VirtualGeometryView v,
    double error,
    double x,
    double y,
    double z,
    double r,
  ) {
    if (error <= 0) return 0;
    final dx = x - v.eyeX, dy = y - v.eyeY, dz = z - v.eyeZ;
    final d = math.sqrt(dx * dx + dy * dy + dz * dz) - r;
    return error * v.projectionScale / math.max(d, v.nearClamp);
  }

  bool _visible(VirtualGeometryView view, Float64List m, int mesh) {
    final (x, y, z, r) = sphere(
      m,
      scene.meshes,
      mesh * VirtualGeometryTables.meshTexels * 4 + 8,
    );
    return !_outside(view, x, y, z, r);
  }

  static bool _outside(
    VirtualGeometryView v,
    double x,
    double y,
    double z,
    double r,
  ) {
    final p = v.planes;
    for (var k = 0; k < 6; k++) {
      if (p[k * 4] * x + p[k * 4 + 1] * y + p[k * 4 + 2] * z + p[k * 4 + 3] <
          -r) {
        return true;
      }
    }
    return false;
  }

  /// The sphere (x, y, z, radius) at [t][o] through the 3x4 matrix [m].
  static (double, double, double, double) sphere(
    Float64List m,
    Float32List t,
    int o,
  ) {
    final x = t[o], y = t[o + 1], z = t[o + 2];
    return (
      m[0] * x + m[1] * y + m[2] * z + m[3],
      m[4] * x + m[5] * y + m[6] * z + m[7],
      m[8] * x + m[9] * y + m[10] * z + m[11],
      t[o + 3] * scaleOf(m),
    );
  }

  /// The largest scale of a 3x4 matrix.
  static double scaleOf(Float64List m) {
    var s = 0.0;
    for (var c = 0; c < 3; c++) {
      final l = m[c] * m[c] + m[4 + c] * m[4 + c] + m[8 + c] * m[8 + c];
      s = math.max(s, l);
    }
    return math.sqrt(s);
  }

  /// [a] after [b], both as 3x4 rows.
  static Float64List compose(Float64List a, Float64List b) {
    final out = Float64List(12);
    for (var r = 0; r < 3; r++) {
      for (var c = 0; c < 4; c++) {
        var v = c == 3 ? a[r * 4 + 3] : 0.0;
        for (var k = 0; k < 3; k++) {
          v += a[r * 4 + k] * b[k * 4 + c];
        }
        out[r * 4 + c] = v;
      }
    }
    return out;
  }

  // --- The software visibility ---------------------------------------------

  void _raster(VirtualGeometryView view, VirtualGeometryFrame frame) {
    final w = view.width, h = view.height;
    final depth = Float32List(w * h)..fillRange(0, w * h, double.infinity);
    frame.depth = depth;
    final tris = <(VirtualGeometryDraw, Float64List)>[];
    for (final d in frame.draws) {
      final m = _matrixOf(d);
      final o = d.cluster * VirtualGeometryTables.clusterTexels * 4;
      final first = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]);
      final n = scene.clusters[o + 15].round();
      if (!d.software) {
        frame.hardwareTriangles += n;
        for (var t = first; t < first + n; t++) {
          frame.visible.add((
            instance: d.instance,
            placement: d.placement,
            triangle: t,
          ));
        }
        continue;
      }
      frame.softwareTriangles += n;
      tris.add((d, m));
    }
    // Pass 1: the nearest view distance per pixel.
    for (final (d, m) in tris) {
      final o = d.cluster * VirtualGeometryTables.clusterTexels * 4;
      final first = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]);
      final n = scene.clusters[o + 15].round();
      for (var t = first; t < first + n; t++) {
        rasterTriangle(view, d.mesh, m, t, depth, win: false);
      }
    }
    // Pass 2: each triangle nearest at a pixel (within the slack).
    for (final (d, m) in tris) {
      final o = d.cluster * VirtualGeometryTables.clusterTexels * 4;
      final first = VirtualGeometryTables.unpackIndex(scene.clusters[o + 14]);
      final n = scene.clusters[o + 15].round();
      for (var t = first; t < first + n; t++) {
        if (rasterTriangle(view, d.mesh, m, t, depth, win: true)) {
          frame.visible.add((
            instance: d.instance,
            placement: d.placement,
            triangle: t,
          ));
        }
      }
    }
  }

  Float64List _matrixOf(VirtualGeometryDraw d) {
    final o = d.instance * VirtualGeometryTables.instanceTexels * 4;
    final m = Float64List(12);
    for (var k = 0; k < 12; k++) {
      m[k] = scene.instances[o + k];
    }
    if (d.placement < 0) return m;
    final p = d.placement * VirtualGeometryTables.placementTexels * 4;
    final local = Float64List(12);
    for (var k = 0; k < 12; k++) {
      local[k] = scene.placements[p + k];
    }
    return compose(m, local);
  }

  /// Triangle [t] of [mesh] at [m], rastered at pixel centers into [depth]
  /// (`win: false`: nearest wins) or tested against it (`win: true`: whether
  /// it is nearest, within [VirtualGeometryView.edgeSlack] pixels and a sliver of
  /// depth, at some pixel or beside a pixel no triangle holds).
  bool rasterTriangle(
    VirtualGeometryView view,
    int mesh,
    Float64List m,
    int t,
    Float32List depth, {
    required bool win,
  }) {
    final material =
        scene.materials[scene
            .meshes[mesh * VirtualGeometryTables.meshTexels * 4 + 4]
            .round()];
    final voxel = scene.isVoxel(t);
    final vp = view.viewProjection;
    final sx = Float64List(3), sy = Float64List(3), iw = Float64List(3);
    final u = Float64List(3), v = Float64List(3);
    final world = Float64List(9);
    for (var k = 0; k < 3; k++) {
      final c = scene.cornerOf(mesh, t, k);
      final px = c.x, py = c.y, pz = c.z;
      u[k] = c.u;
      v[k] = c.v;
      var wx = m[0] * px + m[1] * py + m[2] * pz + m[3];
      var wy = m[4] * px + m[5] * py + m[6] * pz + m[7];
      var wz = m[8] * px + m[9] * py + m[10] * pz + m[11];
      if (voxel) {
        (wx, wy, wz) = voxelCorner(
          view,
          wx,
          wy,
          wz,
          scene.voxelCornerOf(t, k),
          scene.voxelHalfSizeOf(mesh, t) * scaleOf(m),
        );
      }
      world
        ..[k * 3] = wx
        ..[k * 3 + 1] = wy
        ..[k * 3 + 2] = wz;
      final cx = vp[0] * wx + vp[4] * wy + vp[8] * wz + vp[12];
      final cy = vp[1] * wx + vp[5] * wy + vp[9] * wz + vp[13];
      final cw = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
      if (cw < view.near) return false; // the hardware's
      sx[k] = (cx / cw * 0.5 + 0.5) * view.width;
      sy[k] = (0.5 - cy / cw * 0.5) * view.height;
      iw[k] = 1 / cw;
    }
    if (!voxel && !material.doubleSided && _showsBack(view, world, m)) {
      return false;
    }
    final reach = win ? view.edgeSlack : 0.0;
    final x0 = math.max(0, (_min3(sx) - 0.5 - reach).ceil());
    final x1 = math.min(view.width - 1, (_max3(sx) - 0.5 + reach).floor());
    final y0 = math.max(0, (_min3(sy) - 0.5 - reach).ceil());
    final y1 = math.min(view.height - 1, (_max3(sy) - 0.5 + reach).floor());
    if (x1 < x0 || y1 < y0) return false;
    if ((x1 - x0 + 1) * (y1 - y0 + 1) > largeBox(view)) return win;
    final area =
        (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
    if (area.abs() < 1e-12) return false;
    final inv = 1 / area;
    double len(int a, int b) {
      final dx = sx[a] - sx[b], dy = sy[a] - sy[b];
      return math.sqrt(dx * dx + dy * dy);
    }

    final slack0 = reach * len(2, 1) * inv.abs();
    final slack1 = reach * len(0, 2) * inv.abs();
    final slack2 = reach * len(1, 0) * inv.abs();
    for (var y = y0; y <= y1; y++) {
      for (var x = x0; x <= x1; x++) {
        final px = x + 0.5, py = y + 0.5;
        var w0 =
            ((sx[1] - px) * (sy[2] - py) - (sy[1] - py) * (sx[2] - px)) * inv;
        var w1 =
            ((sx[2] - px) * (sy[0] - py) - (sy[2] - py) * (sx[0] - px)) * inv;
        var w2 = 1 - w0 - w1;
        if (w0 < -slack0 || w1 < -slack1 || w2 < -slack2) continue;
        if (win) {
          w0 = math.max(w0, 0);
          w1 = math.max(w1, 0);
          w2 = math.max(w2, 0);
          final s = math.max(w0 + w1 + w2, 1e-6);
          w0 /= s;
          w1 /= s;
          w2 /= s;
        }
        // Perspective-correct.
        var p0 = w0 * iw[0], p1 = w1 * iw[1], p2 = w2 * iw[2];
        final dist = 1 / (p0 + p1 + p2);
        p0 *= dist;
        p1 *= dist;
        p2 *= dist;
        if (!voxel && material.mask >= 0) {
          final pu = p0 * u[0] + p1 * u[1] + p2 * u[2];
          final pv = p0 * v[0] + p1 * v[1] + p2 * v[2];
          if (!scene.maskAt(material.mask, pu, pv)) continue;
        }
        final at = y * view.width + x;
        // As the GPU: the distance as a float32.
        final d32 = (Float32List(1)..[0] = dist)[0];
        if (!win) {
          if (d32 < depth[at]) depth[at] = d32;
        } else {
          final held = depth[at];
          if (held.isInfinite || d32 <= held * 1.0001 + 0.001) return true;
        }
      }
    }
    return false;
  }

  /// Whether the eye sees the back of a triangle with [corners] in the world,
  /// drawn at [m].
  static bool _showsBack(
    VirtualGeometryView view,
    Float64List corners,
    Float64List m,
  ) {
    Vector3 row(List<double> of, int at) =>
        Vector3(of[at], of[at + 1], of[at + 2]);
    final a = row(corners, 0);
    final normal = (row(corners, 3) - a).cross(row(corners, 6) - a);
    final isMirrored = row(m, 0).cross(row(m, 4)).dot(row(m, 8)) < 0;
    final toward = a - Vector3(view.eyeX, view.eyeY, view.eyeZ);
    return (normal.dot(toward) > 0) != isMirrored;
  }

  /// The corner of a voxel's square, which faces the eye and covers its cube,
  /// at least a pixel wide.
  static (double, double, double) voxelCorner(
    VirtualGeometryView view,
    double x,
    double y,
    double z,
    int corner,
    double h,
  ) {
    final cx = corner == 1 || corner == 2 ? 1.0 : -1.0;
    final cy = corner >= 2 ? 1.0 : -1.0;
    var ex = view.eyeX - x, ey = view.eyeY - y, ez = view.eyeZ - z;
    final dist = math.sqrt(ex * ex + ey * ey + ez * ez);
    ex /= dist;
    ey /= dist;
    ez /= dist;
    // The square's right and up directions.
    var rx = -ey, ry = ex, rz = 0.0;
    var rl = math.sqrt(rx * rx + ry * ry);
    if (rl < 1e-3) {
      rx = 1;
      ry = 0;
      rl = 1;
    }
    rx /= rl;
    ry /= rl;
    final ux = ey * rz - ez * ry,
        uy = ez * rx - ex * rz,
        uz = ex * ry - ey * rx;
    final half = math.max(h, 0.6 * dist / view.projectionScale) * 1.75;
    return (
      x + (cx * rx + cy * ux) * half,
      y + (cx * ry + cy * uy) * half,
      z + (cx * rz + cy * uz) * half,
    );
  }

  static double _min3(Float64List a) => math.min(a[0], math.min(a[1], a[2]));
  static double _max3(Float64List a) => math.max(a[0], math.max(a[1], a[2]));
}
