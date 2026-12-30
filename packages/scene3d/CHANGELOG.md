## Unreleased

* Fix point, spot, and area lights drawing as screen tiles of wrong lighting on mobile GPUs.
* `Node.localTransform` and the `Node` constructor copy the matrix they are given, so one scratch matrix can set many nodes.
* `RenderView.clearColor` and `RenderView.includeSkybox` give one view its own clear color and leave the scene skybox out of it.
* Animated skeletons update with fewer temporary objects, and find their keyframes with a binary search.
* Fix cooked textures flattening the alpha of any block with a single color, which banded soft sprites and masks.
* Frustum culling stops testing a group of items once the whole group is inside the view.
* `RenderPassContext.applyShader` reads 32-bit float textures such as scene depth with nearest filtering unless a sampler is named.
* Opaque draws sort with a stable radix sort, which is faster in scenes with thousands of draws and keeps tied draws in submission order.
* Fix `RenderPassContext.applyShader` throwing in a chain pass whose shader reads no `input_color`.
* Shadow casters that share a mesh draw together whatever their materials, unless a material shows in its shadow.
* Fix a node that casts double-sided shadows merging with one that does not.
* A custom pass that declares `RenderInput.velocity` gets `velocityTexture` on every frame, with skinned meshes in it.
* `RenderTexture(captureDepth: true)` publishes its view's linear depth as `depthTexture` and `depthSource`, for a material or custom pass to compare against.
* Fix a `RenderTexture` with `generateMipmaps` throwing on native backends.
* `RenderTexture.mipLevelCount` reports the levels a target really has, and a target that could not build its mip chain is sampled as one level.
* Mirror reflections of an HDR environment are filtered to the radiance cube's resolution, which smooths the aliasing at its poles.
* Fix a texture keeping the anisotropic filtering of an earlier draw on WebGL2.
* `TrailComponent` reuses its path and vertex buffers instead of allocating them on every frame and pass.
* `AnimationClip.mask` (`AnimationMask`) limits a clip to chosen nodes, such as `AnimationMask.subtree(spine)` for an upper-body layer.
* Shadows draw on devices whose texture size limit is below 8192, such as a Raspberry Pi 5, where a large shadow atlas failed to allocate.
* `scaledResolutionDimension`, `createTransientTarget`, and `getHistoryTarget` accept an optional `minSize` (default `1`) so tiny glow chains can keep at least 2 px levels.
* `RenderView.reversedDepth` and `RenderView.fitNearPlane` override the scene depth settings for one view, so a custom offscreen view can use the standard depth range and its camera's own near plane while the main view stays fitted and reversed.
* WebGPU shader translation drops the resources a shader declares but never reads, so stages that share an include with unused samplers no longer fail to build.
* `Scene.virtualShadowMap` takes a `VirtualShadowMap`, which splits the shadows of the directional, spot, point and rect area lights into small pages, draws the ones a view needs at the detail each pixel can show, and keeps them until a caster over them moves. Up to 4 directional, 256 spot, and 64 point or rect area lights cast at once, with soft edges as wide as the light. `RectAreaLight.castsShadow` turns a panel's shadow on. `Node.shadowInvalidation` says when a node's shadow is drawn again, and `VirtualShadowMap.debugView` shows how the map serves the view. With `VirtualShadowMap.sunPerPixel` the sun's shadow is looked up once per screen pixel for opaque surfaces, where the view's depth prepass writes normals. The `virtual_shadows` key of `lighting_features` compiles it out.
* `RuntimeVirtualTexture` bakes a surface's finished look once per texel instead of once per pixel per frame, for the pages the GPU reports on screen. Materials read it back with `#include <virtual_texture.glsl>`, and `VirtualTextureDraw` draws meshes and decals into it. `Scene.virtualTextureFeedback` tunes the reports. New pages fade in over `VirtualTexture.fadeDuration`, a pool that is too small makes everything a little coarser instead of dropping levels, and `VirtualTextureDetail` fades procedural detail out over the levels of a bake shader.
* `StreamedVirtualTexture` draws images too large for GPU memory by loading only the pages on screen. `buildVirtualTextures` cuts an image into pages in the build hook, `loadVirtualTexture` opens it, and `VirtualTextureSource` streams from a server or any other place.
* `VirtualGeometry` splits a mesh into clusters at many levels of detail, and each view draws only the ones its pixels can show, so detail costs about as much as the screen has pixels. `VirtualGeometry.bake` makes one from triangles, `toBytes` and `fromBytes` store it, and it draws like any geometry with a `PhysicallyBasedMaterial`, instanced or not. `Scene.virtualGeometry` holds its settings, debug views and statistics. It keeps vertex colors, tangents and both texture channels, casts into virtual shadow maps from its clusters, and reports its motion. It needs compute shaders, which WebGPU has on the web, and other devices draw a simplified mesh. MSAA does not work with it, so views that show it use temporal anti-aliasing instead.
* `VirtualGeometry.bakeFoliage` bakes leaves, needles or grass, which merge and then turn into voxels from afar so that a crown stays as dense. `placements` stores one twig that stands many times, and `FoliageOptions` tunes the levels.
* `VirtualGeometry.open` streams a mesh too large for memory, loading finer pages as views need them. `buildVirtualGeometry` splits a mesh from a `.glb` into pages in the build hook, `loadVirtualGeometry` opens it, and `VirtualGeometry.encodePages` makes the same files from a baked mesh. `VirtualGeometrySettings.streamingMemory` limits how much is kept.
* `VirtualGeometrySettings.lowersDetailToFit` draws a crowded view with a little less detail when it wants more than `maxInstances` or `maxClusters`, rather than leaving clusters out. `VirtualGeometryStatistics.pixelError` reports the detail used.
* Temporal anti-aliasing is sharper and calmer, most of all on leaves and other thin shapes. It samples the whole pixel, weighs each sample by where it lies, and no longer sharpens its own history. `jitterScale`, `minimumCurrentWeight` and `sharpness` of `TemporalAntiAliasingSettings` have new defaults.
* `VirtualGeometry.open` streams foliage too, each group of leaves by itself. `VirtualGeometryInput.foliage` bakes it in the build hook.
* `VirtualGeometry.bake` takes a `SurfaceDisplacement`, a height map that shapes the surface with real triangles. `VirtualGeometry.displacement` applies one while drawing instead, for maps that repeat over a large surface.
* New `SkinnedVirtualGeometry` splits a skinned character into clusters that follow its joints and morph targets. `SkinnedVirtualGeometry.bakeGeometry` makes one from an imported mesh, and `encodePages` and `open` stream one.
* `Scene.raycast` hits a `SkinnedVirtualGeometry` in its pose, and the pages of a streamed `VirtualGeometry` that are in memory.
* `Scene.raycast` hits virtual geometry at full detail, and finds the triangle through its clusters rather than testing every one. `VirtualGeometry.tracedError` sets how detailed a mesh traced lighting sees.
* `PhysicallyBasedMaterial.sway` takes a `SurfaceSway`, which moves meshes and virtual geometry as wind does, their shadows included. `upAxis` is for worlds where z is up, and `meshUp` keeps the foot of a mesh still that is slanted to follow a slope.
* `InstancedMesh.setInstanceDrawDistance` leaves an instance of a `VirtualGeometry` out beyond a distance.
* `PhysicallyBasedMaterial.virtualGeometryMaterial` shades virtual geometry with a `.fmat` of your own, which can read a virtual texture to blend into the ground.
* `#include <ground_blend.glsl>` blends the foot of a mesh or of virtual geometry into uneven ground, by its height map.
* Motion vectors include the sway of a `SurfaceSway`, also on an `InstancedMesh`, and the movement of morph targets.
* Fix the motion vectors of moving meshes with morph targets, of characters whose mesh node is not at the origin, and of double-sided meshes seen from behind.
* `.fmat` adds `writable_varyings: true`, which lets `Surface()` change the position, normal and view vector its lighting uses.
* Traced global illumination reads metalness textures, so a model that leaves its metallic factor at 1, as most glTF models do, reflects diffuse light.
* `GlobalIlluminationSettings.technique` can be `GlobalIlluminationTechnique.surfaceCache`, which keeps indirect light in small patches on the surfaces, lit by tracing rays on devices with compute. `SurfaceCacheSettings` tunes it, and its `updateInterval` updates the patches in only some of the frames. The irradiance field stays the default.
* `MeshGeometry.sharingVertices` draws another fixed mesh's vertices with indices of its own, uploading only the indices, so one mesh can be drawn many times with a different subset of its triangles (a level-of-detail cut, a culled subset) without copying its vertices. `MeshGeometry.setIndexData` replaces a mesh's indices without uploading its vertices again, on fixed and updatable storage alike.
* `buildMaterials` takes `includeDirectories`, directories of the app's own GLSL put on the include path after flutter_scene's `shaders/`, so `.fmat` materials can share code through `#include`. Editing a `.glsl` file in them recompiles the materials.
* `RenderPassContext.drawObjects` draws the instances the color pass draws: those in view for a batch with `cullInstances`, cut to the mesh's `drawSelector`. It drew every instance of any batch whose bounds reached the view, so a large culled or level-of-detail batch cost a mask far more than it cost the color pass. A batch drawn whole binds the instance data the color pass already retains instead of packing it again. `RenderPassContext.primaryView` says whether a custom pass draws for a screen view.
* `RenderPassContext.cameraInfo` (`PostCameraInfo`) carries the near plane the frame rasterizes with. A view fits its near plane to the visible content, but the block held the camera's own, so a custom pass that reconstructed points on the near plane put them where no geometry was clipped.
* `PointLight.photometry` and `SpotLight.photometry` shape a light by an angular intensity profile, such as an IES file's averaged over azimuth, measured from `PointLight.photometryAxis` (in the node's space) or the spot's direction. On a spot the profile is the beam and replaces the cone falloff. Profiles ride in the punctual light texture, so they cost no extra sampler; lights that share a profile list share one packed copy.
* `DirectionalLight.cookie` projects a texture along the light that scales its direct light, like a light cookie: drifting cloud shadows, dappled light under a canopy. `cookieSize`, `cookieOffset` (for scrolling), `cookieRepeat` and `cookieStrength` place it, and `cookieUv` gives the texture coordinate a world point samples, for rendering a matching cookie. It needs a shadow-casting light and rides the shadow atlas as one extra tile, so it costs no texture unit, and a light without a cookie draws as before. God rays follow it.
* A `.fmat` material may declare up to 16 `stage: vertex` samplers beside its 15 fragment samplers.
* `RenderStats.gpuTimer` takes a `GpuPassTimer`, which fills the GPU time of each pass and frame on platforms that can time their command buffers.
* `GlobalIlluminationSettings.tracedMeshStore` keeps what traced global illumination sorts of large meshes, so later runs of an app start faster.
* `Material.globalIlluminationColor` and `globalIlluminationTexture` give traced global illumination the color of a material whose shader decides it.
* With `GlobalIlluminationTechnique.surfaceCache`, the environment's reflection fades where little of the environment's light arrives, so closed rooms no longer reflect the sky.
* `Node.contributesToGlobalIllumination` set false keeps a node's meshes out of traced global illumination, for fine detail such as grass.
* `.fmat` materials with `writes_depth_override: true` can set `material.flat_normal`, the surface normal without relief, which `GlobalIlluminationTechnique.surfaceCache` uses to place its light.

## 0.25.0

* `CustomGeometry.onBind` supplies vertex uniforms for each draw and camera, including meshes that share a material.
* Fix an `InstancedMesh` drawing every copy of a billboard, line, or other geometry that takes its transform from a uniform in the same place.
* `decodeMeshoptBuffer` decodes compressed vertex and index streams into packed bytes.
* `Texture2DArray.empty` accepts `mipLevelCount`, `writeLayer` accepts `mipLevel`, and `DataTextureFormat.rgba8Srgb` preserves linear alpha.
* `PlanarReflectorComponent.overscan` captures a wider view for distorted reflections near screen edges.
* `ShaderMaterial.writeTranslucentDepth` lets refractive surfaces occlude themselves and later translucent draws.
* Instanced meshes now receive planar reflections from their parent reflector.
* `ShaderMaterial.planarReflection` samples mirrored color and optional linear depth from a `PlanarReflectorComponent`.
* Split out of `flutter_scene`.
* Bloom on renders wider than 3840 pixels makes up to 4x fewer texture fetches in its second prefilter pass.
* `InstancedMesh.instanceTransformAt` and `instanceColorAt` read one instance's transform and color as copies, optionally into a caller's `Matrix4`/`Vector4`.
* The 2D renderer (`package:scene3d/canvas.dart`) and text, with no Flutter or `dart:ui` dependency.
* `BrowserSceneView` (`package:scene3d/browser.dart`) draws a scene on a canvas element with no Flutter.
* `dart run scene3d:build` and `buildWebAssets` (`package:scene3d/web_build.dart`) build the engine's shaders and an app's scenes and materials for a web page, outside a build hook.
* `dart run scene3d:build --fetch-impellerc` (`buildWebAssets(fetchImpellerc: true)`) downloads a pinned, sha256-checked `impellerc` on a machine with no Flutter SDK.
* Winding diagnostics (`WindingIssue`, `Scene.findInvertedMeshes`, `MeshData.findWindingIssues`) and `GeometryBuilder.addQuad` with `outwardHint`.
* The material lint reports screen-space derivatives in functions that return or discard early.
* `LiveTexture`, a push-updated texture source, and `MaterialParameters.setTextureSource`; browser image sources upload directly on the web.
* `PlanarReflectorComponent.enableMsaa` and `RenderPassContext.drawLitScene(enableMsaa:)` capture with 4x MSAA, falling back to one sample where the backend lacks offscreen MSAA.
* `MipmapFilter` (`box`, `tent13`, `tent13Karis`) picks the downsample for `RenderPassContext.generateMipmaps` and `PlanarReflectorComponent.mipmapFilter`; `tent13Karis` tames HDR fireflies in the first mip.
* `Geometry.vertexSpace` (`VertexSpace.model`, `VertexSpace.world`) declares world-space vertices; every pass, raycasts, and culling then skip the node transform while instance transforms still apply.
* A depth-only vertex shader set with `Geometry.setDepthOnlyVertex` now gets its model transform in the shadow, depth, selection, and wireframe passes even when the color layout passes `bindsModelTransform: false`.
* `Node.receivesShadows` turns off shadow sampling for a node's meshes while they still cast, and `.fscene` documents carry it.
* `Node.clone` copies `shadowCastingMode` and `receivesShadows`.
