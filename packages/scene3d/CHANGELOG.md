## Unreleased

* `Node.localTransform` and the `Node` constructor copy the matrix they are given, so one scratch matrix can set many nodes.
* Fix cooked textures flattening the alpha of any block with a single color, which banded soft sprites and masks.
* `RenderPassContext.applyShader` reads 32-bit float textures such as scene depth with nearest filtering unless a sampler is named.
* Fix `RenderPassContext.applyShader` throwing in a chain pass whose shader reads no `input_color`.
* A custom pass that declares `RenderInput.velocity` gets `velocityTexture` on every frame, with skinned meshes in it.
* `RenderTexture.mipLevelCount` reports the levels a target really has, and a target that could not build its mip chain is sampled as one level.
* `TrailComponent` reuses its path and vertex buffers instead of allocating them on every frame and pass.
* Shadows draw on devices whose texture size limit is below 8192, such as a Raspberry Pi 5, where a large shadow atlas failed to allocate.
* `scaledResolutionDimension`, `createTransientTarget`, and `getHistoryTarget` accept an optional `minSize` (default `1`) so tiny glow chains can keep at least 2 px levels.
* `RenderView.reversedDepth` and `RenderView.fitNearPlane` override the scene depth settings for one view, so a custom offscreen view can use the standard depth range and its camera's own near plane while the main view stays fitted and reversed.
* `Scene.virtualShadowMap` takes a `VirtualShadowMap`, which splits the shadows of the directional, spot, point and rect area lights into small pages, draws the ones a view needs at the detail each pixel can show, and keeps them until a caster over them moves. Up to 4 directional, 256 spot, and 64 point or rect area lights cast at once, with soft edges as wide as the light. `RectAreaLight.castsShadow` turns a panel's shadow on. `Node.shadowInvalidation` says when a node's shadow is drawn again, and `VirtualShadowMap.debugView` shows how the map serves the view. With `VirtualShadowMap.sunPerPixel` the sun's shadow is looked up once per screen pixel for opaque surfaces, where the view's depth prepass writes normals. The `virtual_shadows` key of `lighting_features` compiles it out.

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
