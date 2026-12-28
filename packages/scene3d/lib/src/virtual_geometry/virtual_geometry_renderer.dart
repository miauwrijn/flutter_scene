import 'dart:math' as math;
import 'dart:typed_data';

import 'package:scene_core/src/base/foundation.dart';
import 'package:scene_core/src/base/geometry.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart';

import 'package:scene3d/src/camera.dart';
import 'package:scene3d/src/render/debug_view.dart';
import 'package:scene3d/src/geometry/mesh_geometry.dart';
import 'package:scene3d/src/light.dart' show ShadowCastingMode;
import 'package:scene3d/src/fmat/material_registry.dart' show newInstanceOf;
import 'package:scene3d/src/material/fmat_material.dart';
import 'package:scene3d/src/material/physical_material_variant.dart';
import 'package:scene3d/src/material/surface_sway.dart';
import 'package:scene3d/src/material/physically_based_material.dart';
import 'package:scene3d/src/render/engine_compute_shaders.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/projection_params.dart';
import 'package:scene3d/src/render/render_graph.dart';
import 'package:scene3d/src/render/render_scene.dart';
import 'package:scene3d/src/render/viewport_camera.dart';
import 'package:scene3d/src/skin.dart';
import 'package:scene3d/src/virtual_geometry/cluster_geometry.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_assembly.dart';
import 'package:scene3d/src/virtual_geometry/format/cluster_morphs.dart';
import 'package:scene3d/src/virtual_geometry/runtime/cluster_skin.dart';
import 'package:scene3d/src/virtual_geometry/runtime/detail_budget.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_gpu.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_reference.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_kernels.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_streaming.dart';
import 'package:scene3d/src/virtual_geometry/runtime/virtual_geometry_tables.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry_motion_pass.dart';
import 'package:scene3d/src/virtual_geometry/surface_displacement.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry_settings.dart';
import 'package:scene3d/src/virtual_geometry/virtual_geometry_shadows.dart';

/// Draws a [RenderScene]'s [VirtualGeometry] from clusters.
///
/// Compute passes work out the surface each pixel shows, and an item for every
/// material then shades its pixels with the scene's own passes. The meshes
/// themselves are kept out of the picture in between, view by view, so that a
/// view without clusters still draws them.
class VirtualGeometryRenderer {
  /// [onNews] is called when another frame would show more of a streamed mesh.
  VirtualGeometryRenderer(this._scene, {required void Function() onNews})
    : _onNews = onNews;

  /// The frames a view may go undrawn before its buffers are released.
  static const int _viewLifetime = 120;

  // Set when the kernels threw, which a next frame would only repeat.
  static bool _failed = false;

  final RenderScene _scene;
  final void Function() _onNews;
  VirtualGeometryTables _tables = VirtualGeometryTables();
  VirtualGeometryBuffers? _buffers;
  VirtualGeometryStreaming? _streaming;
  VirtualGeometryKernels? _streamKernels;
  int _uploadedEpoch = 0;
  VirtualGeometryShadows? _shadows;
  final Map<(ClusterGeometry, _MaterialKey), _Shape> _shapes = {};
  final Map<VirtualGeometryMask, int> _masks = Map.identity();
  final Map<({SurfaceDisplacement map, double pixelsPerUnit}), int>
  _heightMaps = {};
  final Map<_MaterialKey, _Material> _materials = {};
  final Map<int, _View> _views = {};
  // What is in the table by its item, and how often it was filled.
  final Map<RenderItem, _Placed> _byItem = Map.identity();
  int _placing = 0;
  final List<_Placed> _placed = [];
  int _layers = 0;
  // The most clusters the scene could draw at once.
  int _clusterCount = 0;
  int _frame = 0;
  double? _seconds;
  bool _ready = false;

  /// Matches the tables to the scene. Called once a frame, before its lights
  /// are assigned to items.
  void beginFrame(VirtualGeometrySettings settings) {
    _frame++;
    _tables.instanceFrame = _frame;
    _ready = false;
    final isOn = settings.enabled && !_failed;
    // Mostly nothing changed, and then no list is made of it.
    final isSame = isOn && _isAsPlaced();
    final found = isOn && !isSame ? _collect() : const <_Found>[];
    if ((isSame ? _placed.isEmpty : found.isEmpty) || !gpu.supportsCompute) {
      if (_buffers != null || _views.isNotEmpty) dispose();
      return;
    }
    requestPhysicalMaterialResources();
    if (EngineComputeShaders.virtualGeometry.request() == null ||
        !physicalMaterialResourcesReady) {
      return;
    }
    _views.removeWhere((_, view) {
      if (_frame - view.lastFrame <= _viewLifetime) return false;
      view.dispose(_scene);
      return true;
    });
    final hasNewReach = _updateSway();
    final isChanged = hasNewReach || !isSame;
    final isTidied = _wantsTidy;
    if (isChanged || isTidied) {
      _place(
        isSame ? _collect() : found,
        keepsRows: !hasNewReach,
        isTidied: isTidied,
      );
      _measureMaterials();
    } else if (_buffers!.hasMotion) {
      _buffers!.hasMotion = false;
    }
    _stream(settings);
    _buffers!
      ..previousSeconds = _seconds ?? SurfaceSway.sceneSeconds
      ..seconds = _seconds = SurfaceSway.sceneSeconds;
    for (final view in _views.values) {
      view.updateItems(_scene, _materials);
    }
    _updateShadows(settings);
    final statistics = settings.statistics;
    for (final MapEntry(key: index, value: view) in _views.entries) {
      if (!settings.lowersDetailToFit) view.detail.reset();
      final isCollected = settings.collectStatistics && index == 0;
      if (!isCollected && !settings.lowersDetailToFit) continue;
      view.readCounters(
        settings,
        isCollected ? _tables.instancedTriangles : null,
        drawableCount: _tables.drawableCount,
        clusterCount: _clusterCount,
        onNews: _onNews,
      );
    }
    if (settings.collectStatistics) _shadows?.readStatistics(statistics);
    _ready = true;
  }

  // Rows written in place end up in any order, and the GPU reads a table in the
  // order of the scene faster. Writing all of them holds the frame up, so it
  // waits until nothing has come or gone for some seconds: a view that moves
  // brings something every half second.
  static const int _calmFrames = 240, _mostLooseFrames = 7200;
  int _lastPlaced = 0;
  int? _looseSince;

  bool get _wantsTidy => switch (_looseSince) {
    final since? =>
      _frame - _lastPlaced >= _calmFrames || _frame - since >= _mostLooseFrames,
    null => false,
  };

  // Moves pages of streamed meshes in and out for this frame.
  void _stream(VirtualGeometrySettings settings) {
    final streaming = _streaming;
    if (streaming != null) {
      _onStreamingError = settings.onStreamingError;
      streaming
        ..memoryBytes = settings.streamingMemory
        ..maxConcurrentLoads = settings.maxConcurrentLoads
        ..maxUploadBytes = settings.maxStreamingUpload
        ..retryDelay = settings.streamingRetryDelay
        ..keepsPages = settings.raycastsStreamedPages
        ..update();
      _shadows?.refine(
        streaming.takeRefined(),
        isMore: streaming.pendingPages > 0,
      );
      settings.statistics
        ..streamedPages = streaming.residentPages
        ..streamedBytes = streaming.residentBytes
        ..pendingPages = streaming.pendingPages;
      if (_tables.geometryEpoch != _uploadedEpoch) {
        _uploadedEpoch = _tables.geometryEpoch;
        _buffers!.upload(_tables);
      }
    }
    _buffers!.stream(
      _streamKernels ??= VirtualGeometryKernels(
        EngineComputeShaders.virtualGeometry.request()!,
      ),
      uniformTransients,
      streaming,
    );
  }

  void Function(Object error, StackTrace stack)? _onStreamingError;

  void _reportLoadError(Object error, StackTrace stack) {
    if (_onStreamingError case final report?) return report(error, stack);
    reportEngineError(
      error,
      stack,
      context:
          'while loading a page of a virtual geometry. It stays coarser until '
          'the page is loaded again',
    );
  }

  /// Whether the scene shows clusters this frame rather than meshes.
  bool get isReady => _ready;

  /// Whether a view shows clusters this frame rather than meshes.
  bool drawsIn(int viewIndex, ProjectionParams projection, int layerMask) =>
      _ready &&
      viewIndex >= 0 &&
      !projection.orthographic &&
      // Every instance is drawn or none, so a view that hides some draws
      // meshes.
      _layers & layerMask == _layers;

  /// The pass that draws the clusters of a view, followed by [endPass] once its
  /// scene pass is done, or null when the view draws the meshes instead.
  RenderGraphPass? beginPass({
    required int viewIndex,
    required VirtualGeometrySettings settings,
    required Camera camera,
    required ProjectionParams projection,
    required Size2D dimensions,
    required Matrix4 viewProjection,
    required int layerMask,
    Matrix4? previousViewProjection,
    bool isAveraged = false,
  }) {
    if (!drawsIn(viewIndex, projection, layerMask)) return null;
    final width = dimensions.width.toInt(), height = dimensions.height.toInt();
    if (width <= 0 || height <= 0) return null;
    final view = _views[viewIndex] ??= _View(
      EngineComputeShaders.virtualGeometry.request()!,
      _buffers!,
    );
    view.lastFrame = _frame;
    // Items added now have no lights yet, so they wait for the next frame.
    if (!view.matchItems(_scene, _materials, width, height)) return null;
    return _BeginPass(
      this,
      view,
      settings: settings,
      eye: camera.position,
      projection: projection,
      rasterNear: depthRasterOf(camera).near ?? projection.near,
      viewProjection: viewProjection,
      previousViewProjection: previousViewProjection,
      width: width,
      height: height,
      isAveraged: isAveraged,
    );
  }

  /// The pass that adds the motion of the clusters to the velocity of a view,
  /// once the other surfaces have written theirs.
  RenderGraphPass motionPass(int viewIndex) => VirtualGeometryMotionPass(
    EngineComputeShaders.virtualGeometry.request()!,
    _views[viewIndex]!.gpuPasses,
  );

  /// Gives the picture back to the meshes.
  RenderGraphPass endPass() => _EndPass(this);

  void dispose() {
    for (final view in _views.values) {
      view.dispose(_scene);
    }
    _views.clear();
    _dropShadows();
    _buffers?.dispose();
    _buffers = null;
    _streaming?.dispose();
    _streaming = null;
    _streamKernels?.dispose();
    _streamKernels = null;
    _tables = VirtualGeometryTables();
    _shapes.clear();
    _masks.clear();
    _heightMaps.clear();
    _materials.clear();
    _placed.clear();
    _byItem.clear();
    _ready = false;
  }

  List<_Found> _collect() {
    final found = <_Found>[];
    for (final item in _scene.items) {
      if (!_isDrawn(item)) continue;
      found.add((
        item: item,
        geometry: item.geometry as ClusterGeometry,
        material: item.material as PhysicallyBasedMaterial,
      ));
    }
    return found;
  }

  // Whether the clusters draw [item].
  static bool _isDrawn(RenderItem item) {
    final geometry = item.geometry;
    if (geometry is! ClusterGeometry) return false;
    final material = item.material;
    return item.visible &&
        item.primitiveVisible &&
        item.shadowCastingMode != ShadowCastingMode.shadowsOnly &&
        item.lod == null &&
        _canPose(item, geometry) &&
        item.instanceAttributeFloats == 0 &&
        material is PhysicallyBasedMaterial &&
        material.supportsVirtualGeometry &&
        (material.alphaMode == AlphaMode.mask) == (geometry.mask != null);
  }

  // Whether the clusters can take the pose of an item, if it has one.
  static bool _canPose(RenderItem item, ClusterGeometry geometry) =>
      item.jointsTexture == null
      ? item.morphWeights == null
      : (geometry.skin != null &&
            item.skin != null &&
            item.instanceTransforms == null);

  // Takes over the sway of the materials in the tables. True when one reaches
  // another distance, which the rows of its instances hold.
  bool _updateSway() {
    var changed = false, hasNewReach = false;
    for (final MapEntry(:key, :value) in _materials.entries) {
      final sway = _packedSway(key.material);
      final now = _tables.materials[value.index];
      if (listEquals(sway, now.sway)) continue;
      changed = true;
      if (sway?.first != now.sway?.first) hasNewReach = true;
      _tables.materials[value.index] = VirtualGeometryMaterial(
        mask: now.mask,
        doubleSided: now.doubleSided,
        sway: sway,
        heightMap: now.heightMap,
      );
    }
    if (changed) _buffers?.uploadMaterials(_tables);
    return hasNewReach;
  }

  static Float32List? _packedSway(PhysicallyBasedMaterial material) {
    final sway = material.sway;
    if (sway == null || sway.reach <= 0.0) return null;
    final out = Float32List(SurfaceSway.packedFloats);
    sway.pack(out, 0);
    return out;
  }

  // Whether the scene still is what the tables were made of.
  bool _isAsPlaced() {
    if (_buffers == null) return false;
    final items = _scene.items;
    var next = 0;
    for (var i = 0; i < items.length; i++) {
      final item = items[i];
      if (!_isDrawn(item)) continue;
      if (next == _placed.length || !_placed[next++].matches(item)) {
        return false;
      }
    }
    return next == _placed.length;
  }

  // Fills the instance table. Items that did not change keep their rows, unless
  // [keepsRows] is false.
  // [isTidied] writes the whole table again, in the order of [found].
  void _place(
    List<_Found> found, {
    required bool keepsRows,
    bool isTidied = false,
  }) {
    var added = false;
    final placing = ++_placing;
    final joints = <double>[];
    final moved = <MovedInstances>[];
    _placed.clear();
    _layers = 0;
    _clusterCount = 0;
    // Removed rows are skipped one by one, so too many of them start it over.
    final startsOver =
        isTidied ||
        (_tables.deadInstances > 4096 &&
            _tables.deadInstances * 2 > _tables.instanceCount);
    if (startsOver) _tables.clearInstances();
    _lastPlaced = _frame;
    _looseSince = startsOver ? null : _looseSince ?? _frame;
    for (final entry in found) {
      final item = entry.item;
      final last = _byItem[item];
      if (keepsRows &&
          last != null &&
          last.pose == null &&
          last.matches(item)) {
        last
          ..placing = placing
          ..shape.placing = placing
          ..material.placing = placing;
        _putRows(last, startsOver ? null : last);
        _layers |= item.layers;
        _clusterCount +=
            entry.geometry.clusterCount *
            (item.instanceTransforms?.length ?? 1);
        _placed.add(last);
        continue;
      }
      final key = _MaterialKey(entry);
      final material = _materials[key] ??= _Material(
        key,
        _tables.addMaterial(
          VirtualGeometryMaterial(
            mask: _maskOf(entry.geometry.mask),
            doubleSided: entry.material.doubleSided,
            sway: _packedSway(entry.material),
            heightMap: _heightMapOf(entry.geometry),
          ),
        ),
      );
      material.placing = placing;
      final shape = _shapes.putIfAbsent((entry.geometry, key), () {
        added = true;
        if (entry.geometry.stream case final stream?) {
          return _addStream(stream, material.index);
        }
        if (entry.geometry.assembly case final assembly?) {
          return _addAssembly(entry.geometry, assembly, material.index);
        }
        return _Shape(
          _tables.addPackedMesh(
            entry.geometry.packed,
            material: material.index,
          ),
        );
      });
      final pose = item.jointsTexture == null
          ? null
          : _Pose(
              item.skin!,
              entry.geometry.skin!,
              last?.pose,
              morphs: entry.geometry.morphs,
              weights: item.morphWeights,
            );
      shape.placing = placing;
      final rows = pose == null
          ? _pack(item, shape)
          : _packPosed(
              item,
              shape,
              pose,
              joints.length ~/ _Pose.floats + pose.morphSlots,
            );
      pose?.addTo(joints);
      final placed = _Placed(entry, key, material, shape, rows, pose)
        ..placing = placing;
      _byItem[item] = placed;
      _putRows(placed, startsOver ? null : last);
      if (last != null && last.rows.length == rows.length) {
        if ((pose?.isMoving ?? false) || !listEquals(last.rows, rows)) {
          moved.add((first: placed.first, rows: last.rows));
        }
      }
      _layers |= item.layers;
      _clusterCount +=
          entry.geometry.clusterCount * (item.instanceTransforms?.length ?? 1);
      _placed.add(placed);
    }
    if (_byItem.length != _placed.length) {
      _byItem.removeWhere((_, placed) {
        if (placed.placing == placing) return false;
        if (!startsOver) _freeRows(placed);
        return true;
      });
    }
    final unused = [
      for (final MapEntry(:key, :value) in _shapes.entries)
        if (value.placing != placing) key,
    ];
    for (final key in unused) {
      final shape = _shapes.remove(key)!;
      _tables.removeMesh(shape.mesh);
      if (shape.assembly case final assembly?) {
        _tables
          ..removeAssembly(assembly)
          ..removeMesh(shape.part!);
      }
      if (key.$1.stream case final stream?) {
        _streaming!.remove(stream);
        if (stream.part case final part?) _streaming!.remove(part);
      }
      added = true;
    }
    _materials.removeWhere((_, material) => material.placing != placing);
    if (_tables.wantsCompact) _tables.compact();
    final buffers = _buffers;
    if (buffers == null || added) {
      _uploadedEpoch = _tables.geometryEpoch;
      (_buffers ??= VirtualGeometryBuffers()).upload(_tables, moved);
    } else {
      buffers.uploadInstances(_tables, moved);
    }
    _buffers!
      ..instancedClusters = _clusterCount
      ..setJoints(Float32List.fromList(joints));
    if (_shadows case final shadows?) _placeShadows(shadows);
  }

  // Puts the rows of [placed] in the table, over those of [last] when they are
  // as many, or leaves them when they are the same.
  void _putRows(_Placed placed, _Placed? last) {
    if (identical(placed, last)) return;
    if (last != null && last.rows.length == placed.rows.length) {
      placed.size = _tables.sizeOf(placed.rows);
      _tables.rewriteInstanceBlock(
        placed.first = last.first,
        placed.rows,
        size: placed.size,
        lastSize: last.size,
      );
      return;
    }
    placed.size = _tables.sizeOf(placed.rows);
    placed.first = _tables.placeInstanceBlock(placed.rows, size: placed.size);
    if (last != null) _freeRows(last);
  }

  void _freeRows(_Placed placed) => _tables.freeInstanceBlock(
    placed.first,
    placed.rowCount,
    size: placed.size,
  );

  void _placeShadows(VirtualGeometryShadows shadows) => shadows.place([
    for (final placed in _placed)
      (item: placed.item, first: placed.first, count: placed.rowCount),
  ], rows: _tables.instanceCount);

  _Shape _addStream(VirtualGeometryStream stream, int material) {
    final streaming = _streaming ??= VirtualGeometryStreaming(
      _tables,
      onLoadError: _reportLoadError,
      onNews: _onNews,
    );
    final firstPage = streaming.add(stream);
    final mesh = _tables.addStreamedMesh(
      stream.mesh,
      firstPage: firstPage,
      material: material,
    );
    final assembly = stream.assembly;
    if (assembly == null) return _Shape(mesh);
    final part = _tables.addStreamedMesh(
      assembly.part,
      firstPage: streaming.add(stream.part!),
      material: material,
    );
    return _Shape(
      mesh,
      part: part,
      assembly: _tables.addAssembly(
        part: part,
        placements: assembly.placements,
        far: mesh,
        placementShades: assembly.shades,
        partGroups: assembly.partGroups,
        firstPage: firstPage,
        pageOfPlacement: assembly.pageOfPlacement,
      ),
    );
  }

  _Shape _addAssembly(
    ClusterGeometry geometry,
    ClusterAssembly assembly,
    int material,
  ) {
    final part = _tables.addPackedMesh(geometry.packedPart, material: material);
    final far = _tables.addPackedMesh(
      geometry.packed,
      material: material,
      finestIsLeaf: false,
    );
    return _Shape(
      far,
      part: part,
      assembly: _tables.addAssembly(
        part: part,
        placements: assembly.placements,
        far: far,
        placementShades: assembly.shades,
        partGroups: assembly.partGroups,
      ),
    );
  }

  int _maskOf(VirtualGeometryMask? mask) => mask == null
      ? -1
      : _masks[mask] ??= _tables.addMask(
          mask.rgba,
          mask.width,
          mask.height,
          side: mask.size,
          cutoff: mask.cutoff,
        );

  int _heightMapOf(ClusterGeometry geometry) => switch (geometry.heightMap) {
    null => -1,
    final heightMap => _heightMaps[heightMap] ??= _tables.addHeightMap(
      heightMap.map,
      heightMap.pixelsPerUnit,
    ),
  };

  // How far the material and the height map of an item may move its surface.
  static double _reachOf(RenderItem item, Matrix4 transform) {
    final heightMap = (item.geometry as ClusterGeometry).heightMap;
    final reach = item.material.surfaceReach;
    return heightMap == null
        ? reach
        : reach + heightMap.map.reach * transform.getMaxScaleOnAxis();
  }

  static Float32List _pack(RenderItem item, _Shape shape) {
    final id = shape.assembly ?? shape.mesh;
    final ofAssembly = shape.assembly != null;
    const floats = VirtualGeometryTables.instanceTexels * 4;
    final transforms = item.instanceTransforms;
    if (transforms == null) {
      final out = Float32List(floats);
      VirtualGeometryTables.packInstance(
        out,
        0,
        item.worldTransform.storage,
        id,
        ofAssembly: ofAssembly,
        reach: _reachOf(item, item.worldTransform),
      );
      return out;
    }
    final count = transforms.length;
    final out = Float32List(count * floats);
    final colors = item.instanceColors;
    // Read from lists made here: those of the instances are views, and reading
    // a list of an unknown kind makes an object of each number.
    final w = Float32List(16)..setAll(0, item.worldTransform.storage);
    final m = Float32List(16), color = Float32List(4);
    final distances = Float32List(count);
    if (item.instanceDrawDistances case final given?) {
      distances.setAll(0, given.take(count));
    }
    final kind =
        (ofAssembly
                ? VirtualGeometryTables.kindAssembly
                : VirtualGeometryTables.kindMesh)
            .toDouble();
    final reach = item.material.surfaceReach;
    final heightMap = (item.geometry as ClusterGeometry).heightMap;
    color.fillRange(0, 4, 1);
    for (var i = 0; i < count; i++) {
      m.setRange(0, 16, transforms[i].storage);
      if (colors != null) color.setRange(0, 4, colors[i].storage);
      final o = i * floats;
      for (var r = 0; r < 3; r++) {
        final x = w[r], y = w[4 + r], z = w[8 + r], t = w[12 + r];
        for (var c = 0; c < 4; c++) {
          final k = c * 4;
          out[o + r * 4 + c] =
              x * m[k] + y * m[k + 1] + z * m[k + 2] + t * m[k + 3];
        }
      }
      out[o + 12] = kind;
      out[o + 13] = id.toDouble();
      out[o + 14] = heightMap == null
          ? reach
          : reach +
                heightMap.map.reach *
                    (item.worldTransform * transforms[i] as Matrix4)
                        .getMaxScaleOnAxis();
      out[o + 16] = color[0];
      out[o + 17] = color[1];
      out[o + 18] = color[2];
      out[o + 19] = distances[i];
    }
    return out;
  }

  // A posed item follows its main joint, with a reach that allows for the rest.
  static Float32List _packPosed(
    RenderItem item,
    _Shape shape,
    _Pose pose,
    int firstJoint,
  ) {
    final out = Float32List(VirtualGeometryTables.instanceTexels * 4);
    VirtualGeometryTables.packInstance(
      out,
      0,
      pose.matrices,
      shape.mesh,
      at: pose.mainJoint * 16,
      reach: pose.reach + item.material.surfaceReach,
      firstJoint: firstJoint,
    );
    return out;
  }

  void _updateShadows(VirtualGeometrySettings settings) {
    if (!settings.castsShadows) {
      _dropShadows();
      return;
    }
    var shadows = _shadows;
    if (shadows == null) {
      shadows = _shadows = VirtualGeometryShadows(
        EngineComputeShaders.virtualGeometry.request()!,
        _buffers!,
        onError: _fail,
        onNews: _onNews,
      );
      _placeShadows(shadows);
      _scene.virtualShadowPageCasters.add(shadows);
    }
    shadows.configure(settings);
  }

  void _dropShadows() {
    _scene.virtualShadowPageCasters.remove(_shadows);
    _shadows?.dispose();
    _shadows = null;
  }

  // The bounds of every material's meshes, which its lights are found with.
  void _measureMaterials() {
    for (final material in _materials.values) {
      material.bounds = null;
    }
    for (final placed in _placed) {
      final bounds = placed.pose?.bounds ?? placed.item.worldBounds;
      if (bounds == null) continue;
      final material = placed.material;
      final current = material.bounds;
      if (current == null) {
        material.bounds = Aabb3.copy(bounds);
      } else {
        current.hull(bounds);
      }
    }
  }

  void _fail(Object error, StackTrace stack) {
    _failed = true;
    _ready = false;
    reportEngineError(
      error,
      stack,
      context:
          'while drawing virtual geometry. Its simplified meshes are drawn '
          'instead',
    );
  }

  void _suppressMeshes(bool value) {
    for (final placed in _placed) {
      placed.item.colorSuppressed = value;
    }
  }
}

typedef _Found = ({
  RenderItem item,
  ClusterGeometry geometry,
  PhysicallyBasedMaterial material,
});

/// The items that can share one material draw.
@immutable
class _MaterialKey {
  _MaterialKey(_Found found)
    : material = found.material,
      shading = found.material.virtualGeometryMaterial,
      mask = found.geometry.mask,
      heightMap = found.geometry.heightMap,
      doubleSided = found.material.doubleSided,
      lightChannelMask = found.item.lightChannelMask,
      receivesShadows = found.item.receivesShadows,
      debugView = found.item.debugView;

  final PhysicallyBasedMaterial material;
  final FmatMaterial? shading;
  final VirtualGeometryMask? mask;
  final ({SurfaceDisplacement map, double pixelsPerUnit})? heightMap;
  final bool doubleSided;
  final int lightChannelMask;
  final bool receivesShadows;
  final DebugView? debugView;

  /// Whether [item] with [geometry] has this key, without making one.
  bool matches(RenderItem item, ClusterGeometry geometry) =>
      identical(item.material, material) &&
      identical(material.virtualGeometryMaterial, shading) &&
      identical(geometry.mask, mask) &&
      geometry.heightMap == heightMap &&
      material.doubleSided == doubleSided &&
      item.lightChannelMask == lightChannelMask &&
      item.receivesShadows == receivesShadows &&
      item.debugView == debugView;

  @override
  bool operator ==(Object other) =>
      other is _MaterialKey &&
      identical(other.material, material) &&
      identical(other.shading, shading) &&
      identical(other.mask, mask) &&
      other.heightMap == heightMap &&
      other.doubleSided == doubleSided &&
      other.lightChannelMask == lightChannelMask &&
      other.receivesShadows == receivesShadows &&
      other.debugView == debugView;

  @override
  int get hashCode => _hash;

  // Asked twice for each item that is placed, and there are thousands.
  late final int _hash = Object.hash(
    identityHashCode(material),
    identityHashCode(shading),
    identityHashCode(mask),
    heightMap,
    doubleSided,
    lightChannelMask,
    receivesShadows,
    debugView,
  );
}

class _Material {
  _Material(this.key, this.index);

  final _MaterialKey key;

  /// The material's index in the tables.
  final int index;
  Aabb3? bounds;

  /// The last time the table was filled with it.
  int placing = 0;
}

/// Where a geometry is in the tables. With an [assembly], [mesh] stands for all
/// of it from afar.
class _Shape {
  _Shape(this.mesh, {this.part, this.assembly});

  final int mesh;
  final int? part;
  final int? assembly;

  /// The last time the table was filled with it.
  int placing = 0;
}

/// An item as it was put in the tables.
class _Placed {
  _Placed(
    _Found found,
    this.key,
    this.material,
    this.shape,
    this.rows,
    this.pose,
  ) : item = found.item,
      _geometry = found.geometry,
      _transformRevision = found.item.transformRevision,
      _instances = found.item.instanceTransforms,
      _instanceCount = found.item.instanceTransforms?.length ?? 0,
      _instanceRevision = found.item.instanceRevision,
      _boundsVersion = found.geometry.localBoundsVersion,
      _layers = found.item.layers,
      _transform = Matrix4.copy(found.item.worldTransform);

  final RenderItem item;
  final ClusterGeometry _geometry;
  final _MaterialKey key;
  final _Material material;
  final _Shape shape;

  /// The last time the table was filled with it.
  int placing = 0;

  /// Its rows in the instance table, and the first one's id.
  final Float32List rows;
  int first = 0;
  int get rowCount => rows.length ~/ (VirtualGeometryTables.instanceTexels * 4);

  /// What its rows add to the counts of the tables.
  ({int drawables, int triangles}) size = (drawables: 0, triangles: 0);

  /// Where its joints were, or null without any.
  final _Pose? pose;
  final List<Matrix4>? _instances;
  final int _instanceCount;
  final int _instanceRevision;
  final int _boundsVersion;
  final int _layers;
  final Matrix4 _transform;
  int _transformRevision;

  // Written again is not moved.
  bool _stands(RenderItem other) {
    if (other.transformRevision == _transformRevision) return true;
    if (other.worldTransform != _transform) return false;
    _transformRevision = other.transformRevision;
    return true;
  }

  bool matches(RenderItem other) {
    if (!identical(other, item) || !identical(other.geometry, _geometry)) {
      return false;
    }
    final geometry = _geometry;
    return identical(other.instanceTransforms, _instances) &&
        (_instances?.length ?? 0) == _instanceCount &&
        other.instanceRevision == _instanceRevision &&
        other.layers == _layers &&
        _stands(other) &&
        geometry.localBoundsVersion == _boundsVersion &&
        key.matches(other, geometry) &&
        (other.jointsTexture == null) == (pose == null) &&
        (pose == null || pose!.isStill(other.skin!, other.morphWeights));
  }
}

/// The joints of an item in one frame and the one before.
class _Pose {
  _Pose(
    Skin skin,
    this._shape,
    _Pose? last, {
    ClusterMorphs? morphs,
    Float32List? weights,
  }) : matrices = _matricesOf(skin, _shape),
       _morphs = weights == null ? null : morphs,
       _weights = weights == null || morphs == null
           ? _noWeights
           : Float32List.fromList(weights) {
    final before = last?.matrices;
    _previous = before != null && before.length == matrices.length
        ? before
        : matrices;
    final weightsBefore = last?._weights;
    _previousWeights = weightsBefore?.length == _weights.length
        ? weightsBefore!
        : _weights;
    isMoving =
        !listEquals(_previous, matrices) ||
        !listEquals(_previousWeights, _weights);
    final posed = _shape.measure(matrices);
    final morphed = _morphs == null
        ? 0.0
        : _morphs.reachOf(_weights) * ClusterSkin.scaleOf(matrices);
    reach = posed.reach + morphed;
    bounds = morphed == 0
        ? posed.bounds
        : Aabb3.minMax(
            posed.bounds.min - Vector3.all(morphed),
            posed.bounds.max + Vector3.all(morphed),
          );
  }

  static final Float32List _noWeights = Float32List(0);

  final ClusterSkin _shape;
  final ClusterMorphs? _morphs;
  final Float32List _weights;
  late final Float32List _previousWeights;

  /// The places of joints that the weights of the morph targets take, which lie
  /// before them.
  int get morphSlots =>
      (_weights.length * _weightFloats + floats - 1) ~/ floats;

  // How far a step of a target's position deltas goes, now and in the last
  // frame, how far one of its normal deltas goes, and nothing.
  static const int _weightFloats = 4;

  /// The floats a joint takes in the table.
  static const int floats = 24;

  /// A column-major matrix from rest to the world for each joint.
  final Float32List matrices;
  int get mainJoint => _shape.mainJoint;
  late final Float32List _previous;

  /// Whether any joint moved since the last frame.
  late final bool isMoving;

  late final double reach;
  late final Aabb3 bounds;

  // Joints that the skin does not have stay at rest.
  static Float32List _matricesOf(Skin skin, ClusterSkin shape) =>
      shape.matricesFrom(skin.currentJointMatrices, skin.joints.length);

  /// Whether [skin] and [weights] are in this pose, and were in the frame
  /// before.
  bool isStill(Skin skin, Float32List? weights) =>
      !isMoving &&
      (_morphs == null || listEquals(weights, _weights)) &&
      listEquals(_matricesOf(skin, _shape), matrices);

  /// Appends the weights, last target first, and the rows of each joint, now and
  /// in the last frame.
  void addTo(List<double> out) {
    final targets = _weights.length;
    for (var i = targets * _weightFloats; i < morphSlots * floats; i++) {
      out.add(0);
    }
    for (var t = targets - 1; t >= 0; t--) {
      final scales = _morphs!.scales;
      out
        ..add(_weights[t] * scales[t * 2])
        ..add(_previousWeights[t] * scales[t * 2])
        ..add(_weights[t] * scales[t * 2 + 1])
        ..add(0);
    }
    for (var o = 0; o < matrices.length; o += 16) {
      for (final from in [matrices, _previous]) {
        for (var r = 0; r < 3; r++) {
          out
            ..add(from[o + r])
            ..add(from[o + 4 + r])
            ..add(from[o + 8 + r])
            ..add(from[o + 12 + r]);
        }
      }
    }
  }
}

/// What one view keeps between frames.
class _View {
  _View(gpu.ShaderLibrary library, VirtualGeometryBuffers buffers)
    : gpuPasses = VirtualGeometryGpu(library, buffers);

  final VirtualGeometryGpu gpuPasses;
  final DetailBudget detail = DetailBudget();
  final Map<_MaterialKey, _MaterialItem> items = {};
  int lastFrame = 0;
  int _tilesX = 0, _tilesY = 0;
  MeshGeometry? _grid;
  bool _drawn = false;
  bool _reading = false;

  /// Gives the view an item for each of [materials]. False when one is new.
  bool matchItems(
    RenderScene scene,
    Map<_MaterialKey, _Material> materials,
    int width,
    int height,
  ) {
    const tile = VirtualGeometryGpu.tileSize;
    final tilesX = (width + tile - 1) ~/ tile;
    final tilesY = (height + tile - 1) ~/ tile;
    if (_grid == null || tilesX != _tilesX || tilesY != _tilesY) {
      _removeItems(scene);
      _grid = _tileGrid(tilesX, tilesY);
      _tilesX = tilesX;
      _tilesY = tilesY;
    }
    return _follow(scene, materials);
  }

  bool _follow(RenderScene scene, Map<_MaterialKey, _Material> materials) {
    items.removeWhere((key, item) {
      if (materials[key]?.index == item.index) return false;
      scene.remove(item.renderItem);
      return true;
    });
    var complete = true;
    for (final MapEntry(:key, :value) in materials.entries) {
      if (items.containsKey(key)) continue;
      final item = items[key] = _MaterialItem(key, value.index, _grid!);
      item.setBounds(scene, value.bounds);
      scene.add(item.renderItem);
      complete = false;
    }
    return complete;
  }

  /// Brings the items in line with [materials] before the frame gives them
  /// their lights, so a new one does not cost the view a frame of meshes.
  void updateItems(RenderScene scene, Map<_MaterialKey, _Material> materials) {
    if (_grid != null) _follow(scene, materials);
    for (final MapEntry(:key, :value) in items.entries) {
      value.setBounds(scene, materials[key]?.bounds);
    }
  }

  /// Follows how full the buffers were in a recent frame. Fills in the
  /// statistics as well when given the triangles of the scene.
  void readCounters(
    VirtualGeometrySettings settings,
    int? sourceTriangles, {
    required int drawableCount,
    required int clusterCount,
    required void Function() onNews,
  }) {
    if (_reading || !_drawn) return;
    _reading = true;
    final scale = detail.scale;
    final passes = gpuPasses;
    final drawables = passes.maxDrawables;
    final software = passes.maxSoftwareClusters;
    // A list with room for all of the scene cannot overflow, however full it is.
    final mayMissInstances = drawableCount > drawables;
    final mayMissClusters = clusterCount > software;
    passes
        .readCounters()
        .then((counters) {
          final share = math.max(
            mayMissInstances ? counters.drawables / drawables : 0.0,
            math.max(
              mayMissClusters ? counters.softwareClusters / software : 0.0,
              counters.hardwareClusters /
                  VirtualGeometryGpu.maxHardwareClusters,
            ),
          );
          if (settings.lowersDetailToFit &&
              detail.update(scale: scale, share: share)) {
            onNews();
          }
          if (sourceTriangles == null) return;
          settings.statistics
            ..instances = counters.drawables
            ..clusters = counters.softwareClusters + counters.hardwareClusters
            ..triangles = counters.triangles
            ..sourceTriangles = sourceTriangles
            ..displacedPieces = counters.pieces
            ..pixelError = settings.pixelError * scale
            ..dropped =
                counters.dropped +
                math.max(0, counters.pieces - passes.maxPieces);
        }, onError: (Object _) {})
        .whenComplete(() => _reading = false);
  }

  void _removeItems(RenderScene scene) {
    for (final item in items.values) {
      scene.remove(item.renderItem);
    }
    items.clear();
  }

  void dispose(RenderScene scene) {
    _removeItems(scene);
    gpuPasses.dispose();
  }

  // A quad for every tile of the screen: its corner in the position, its tile
  // in the texture coordinates.
  static MeshGeometry _tileGrid(int tilesX, int tilesY) {
    final tiles = tilesX * tilesY;
    final positions = Float32List(tiles * 12);
    final texCoords = Float32List(tiles * 8);
    final indices = Uint32List(tiles * 6);
    for (var t = 0; t < tiles; t++) {
      for (var corner = 0; corner < 4; corner++) {
        final v = t * 4 + corner;
        positions[v * 3] = (corner & 1).toDouble();
        positions[v * 3 + 1] = (corner >> 1).toDouble();
        texCoords[v * 2] = (t % tilesX).toDouble();
        texCoords[v * 2 + 1] = (t ~/ tilesX).toDouble();
      }
      indices.setAll(t * 6, [
        for (final corner in const [0, 1, 2, 2, 1, 3]) t * 4 + corner,
      ]);
    }
    return MeshGeometry.fromArrays(
      positions: positions,
      normals: Float32List(tiles * 12),
      texCoords: texCoords,
      indices: indices,
      retainCpuData: false,
    );
  }
}

/// The item that shades one material's pixels in one view.
class _MaterialItem {
  _MaterialItem(_MaterialKey key, this.index, MeshGeometry grid)
    : _source = key.material,
      _shading = key.shading,
      _revision = key.material.dataRevision {
    // Its own instance, since the parameters differ from item to item.
    final shading = _shading;
    _material = shading == null
        ? PhysicalMaterialVariant.forVirtualGeometry(
            _source.virtualGeometryDescriptor,
          )
        : newInstanceOf(shading)!;
    renderItem = RenderItem(geometry: grid, material: _material)
      ..visible = true
      ..primitiveCastsShadow = false
      ..colorSuppressed = true
      ..lightChannelMask = key.lightChannelMask
      ..receivesShadows = key.receivesShadows
      ..debugView = key.debugView;
  }

  final int index;
  final PhysicallyBasedMaterial _source;
  final FmatMaterial? _shading;
  late final FmatMaterial _material;
  int _revision;
  late final RenderItem renderItem;

  void setBounds(RenderScene scene, Aabb3? bounds) {
    final current = renderItem.worldBounds;
    if (bounds == null || current == null) {
      if (identical(bounds, current)) return;
      renderItem.worldBounds = bounds == null ? null : Aabb3.copy(bounds);
      if (renderItem.sceneSlot >= 0) scene.markBvhStructureDirty();
    } else if (current.min != bounds.min || current.max != bounds.max) {
      current.copyFrom(bounds);
      if (renderItem.sceneSlot >= 0) scene.markBvhBoundsDirty();
    }
  }

  static final gpu.SamplerOptions _nearest = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  void prepare(VirtualGeometryGpu from, _Screen screen) {
    final material = _material;
    if (_shading case final shading?) {
      material.parameters.copyStateFrom(shading.parameters);
    } else if (material is PhysicalMaterialVariant) {
      if (_revision != _source.dataRevision) {
        _revision = _source.dataRevision;
        material.updateDescriptor(_source.virtualGeometryDescriptor);
      }
      material
        ..name = _source.name
        ..extensionBits = _source.virtualGeometryExtensionBits;
    }
    material
      ..depthBias = _source.depthBias
      ..depthLayer = _source.depthLayer
      ..renderOrder = _source.renderOrder
      ..receivesContactShadows = _source.receivesContactShadows
      ..parameters.setTexture(
        'geometry_surface_a',
        from.surfaceA!,
        sampler: _nearest,
      )
      ..parameters.setTexture(
        'geometry_surface_b',
        from.surfaceB!,
        sampler: _nearest,
      )
      ..parameters.setTexture(
        'geometry_tiles',
        from.tileMask!,
        sampler: _nearest,
      )
      ..parameters.setFloat('geometry_material', index.toDouble())
      ..parameters.setVec2('geometry_tile_size', screen.tileSize)
      ..parameters.setVec3('geometry_screen_corner', screen.corner)
      ..parameters.setVec3('geometry_screen_right', screen.right)
      ..parameters.setVec3('geometry_screen_down', screen.down);
  }
}

/// The rectangle in the world that covers a view.
class _Screen {
  _Screen(
    VirtualGeometryView view,
    double near,
    double far,
    int width,
    int height,
  ) : tileSize = Vector2(
        VirtualGeometryGpu.tileSize / width,
        VirtualGeometryGpu.tileSize / height,
      ) {
    final m = view.viewProjection;
    final inverse = VirtualGeometryView.eyeRelativeInverse(
      m,
      view.eyeX,
      view.eyeY,
      view.eyeZ,
    );
    // Well away from the near plane, where rounding in the world position would
    // move the rectangle by whole pixels.
    final depth = math.sqrt(near * math.min(far, near * 1e4));
    Vector3 at(double x, double y) {
      final p = [
        for (var row = 0; row < 4; row++)
          inverse[row] * x +
              inverse[4 + row] * y +
              inverse[8 + row] * 0.5 +
              inverse[12 + row],
      ];
      final ray = Vector3(p[0] / p[3], p[1] / p[3], p[2] / p[3]);
      final along = m[3] * ray.x + m[7] * ray.y + m[11] * ray.z;
      return ray
        ..scale(depth / along)
        ..add(Vector3(view.eyeX, view.eyeY, view.eyeZ));
    }

    corner = at(-1, 1);
    right = at(1, 1) - corner;
    down = at(-1, -1) - corner;
  }

  final Vector2 tileSize;
  late final Vector3 corner;
  late final Vector3 right;
  late final Vector3 down;
}

class _BeginPass extends RenderGraphPass {
  _BeginPass(
    this._renderer,
    this._view, {
    required this.settings,
    required this.eye,
    required this.projection,
    required this.rasterNear,
    required this.viewProjection,
    required this.previousViewProjection,
    required this.width,
    required this.height,
    required this.isAveraged,
  });

  final VirtualGeometryRenderer _renderer;
  final _View _view;
  final VirtualGeometrySettings settings;
  final Vector3 eye;
  final ProjectionParams projection;

  /// The near plane the scene is drawn with, which may be fitted to it.
  final double rasterNear;
  final Matrix4 viewProjection;
  final Matrix4? previousViewProjection;
  final int width;
  final int height;
  final bool isAveraged;

  // Rounded up, so that a growing scene does not make new buffers every frame.
  static int _capacity(int count, int most) {
    var capacity = 1024;
    while (capacity < count && capacity < most) {
      capacity *= 2;
    }
    return math.min(capacity, most);
  }

  @override
  String get name => 'VirtualGeometryPass';

  @override
  void execute(RenderGraphContext context) {
    if (!_renderer._ready) return;
    final view = VirtualGeometryView(
      viewProjection: Float64List.fromList(viewProjection.storage),
      eyeX: eye.x,
      eyeY: eye.y,
      eyeZ: eye.z,
      width: width,
      height: height,
      projectionScale: height / (2 * projection.scaleY),
      near: projection.near,
      nearClamp: projection.near * 0.1,
      pixelError: settings.pixelError * _view.detail.scale,
      softwarePixels: settings.smallTriangleSize,
    );
    final passes = _view.gpuPasses
      ..usesOcclusion = settings.occlusionCulling
      ..displacementPixels = settings.displacementPixels
      ..maxPieces = settings.maxDisplacedPieces
      ..maxDrawables = _capacity(
        _renderer._tables.drawableCount,
        settings.maxInstances,
      )
      ..maxSoftwareClusters = _capacity(
        _renderer._clusterCount,
        settings.maxClusters,
      );
    final commandBuffer = context.beginCommandBuffer();
    try {
      passes.encode(
        commandBuffer,
        uniformTransients,
        view,
        debugMode: settings.debugView.index,
        previousViewProjection: previousViewProjection,
        isAveraged: isAveraged,
      );
    } catch (error, stack) {
      _renderer._fail(error, stack);
      return;
    } finally {
      context.finishCommandBuffer(commandBuffer);
    }
    _view._drawn = true;
    final screen = _Screen(view, rasterNear, projection.far, width, height);
    for (final item in _view.items.values) {
      item
        ..prepare(passes, screen)
        ..renderItem.colorSuppressed = false;
    }
    _renderer._suppressMeshes(true);
  }
}

class _EndPass extends RenderGraphPass {
  _EndPass(this._renderer);

  final VirtualGeometryRenderer _renderer;

  @override
  String get name => 'VirtualGeometryEndPass';

  @override
  void execute(RenderGraphContext context) {
    _renderer._suppressMeshes(false);
    for (final view in _renderer._views.values) {
      for (final item in view.items.values) {
        item.renderItem.colorSuppressed = true;
      }
    }
  }
}
