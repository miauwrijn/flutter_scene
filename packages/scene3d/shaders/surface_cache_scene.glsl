// Buffers and uniforms of the traced scene for the surface cache kernels.
// Requires surface_cache.glsl and the requirements of gi_ray_query.glsl.

// Every mesh's bottom level and triangles, packed by GiScene.
layout(binding = 5) readonly buffer BlasNodes {
  vec4 data[];
}
blas_nodes;

layout(binding = 6) readonly buffer BlasTriangles {
  vec4 data[];
}
blas_triangles;

// The top level's nodes, then the instances, materials, lights, and emissive
// instances, each from the row TraceSceneInfo gives.
layout(binding = 7) readonly buffer SceneRecords {
  vec4 data[];
}
scene_records;

uniform TraceSceneInfo {
  // Rotates a world direction into the environment's frame.
  mat4 environment_transform;
  // The first row of the instances, materials, and lights, and the top
  // level's node count.
  vec4 rows;
  // x: the first instance outside the top level. y: instances. z: punctual
  // lights. w: environment intensity.
  vec4 counts;
  // xyz: unit direction toward the sun. w: 1 when there is a sun.
  vec4 sun_direction;
  // rgb: the sun's color times intensity.
  vec4 sun_radiance;
  // xy: the material atlas's reciprocal size. z: its tile edge. w: the
  // roughness band a miss reads the sky at.
  vec4 material_atlas;
  // x: the first row of the emissive instances. y: how many. z: triangles in
  // all of them.
  vec4 emissive;
  // x: light rays traced this frame. y: the punctual lights that are
  // directional, which come first.
  vec4 lights;
}
trace_info;

#ifndef GI_VISIBILITY_ONLY
uniform highp sampler2D material_atlas;
#endif

vec4 BlasNodeRow(int i) { return blas_nodes.data[i]; }
vec4 BlasTriangleRow(int i) { return blas_triangles.data[i]; }
vec4 TlasNodeRow(int i) { return scene_records.data[i]; }
vec4 InstanceRow(int i) {
  return scene_records.data[int(trace_info.rows.x) + i];
}
vec4 MaterialRow(int i) {
  return scene_records.data[int(trace_info.rows.y) + i];
}
vec4 LightRow(int i) { return scene_records.data[int(trace_info.rows.z) + i]; }
int TlasNodeCount() { return int(trace_info.rows.w); }
int FirstUnboundedInstance() { return int(trace_info.counts.x); }
int InstanceCount() { return int(trace_info.counts.y); }
int PunctualLightCount() { return int(trace_info.counts.z); }
int DirectionalLightCount() { return int(trace_info.lights.y); }
int LightRayCount() { return int(trace_info.lights.x); }
vec4 MaterialAtlasInfo() { return trace_info.material_atlas; }
mat3 EnvironmentTransform() { return mat3(trace_info.environment_transform); }
float EnvironmentIntensity() { return trace_info.counts.w; }

#include <gi_ray_query.glsl>

// Whether a wall separates two points on patches facing [normal]. The path must
// be blocked at a quarter patch above the surface, which clears its curvature,
// and at a full patch, which clears steps and sills.
bool IsWalledOff(vec3 from, vec3 to, vec3 normal, float size) {
  vec3 offset = to - from;
  float distance = length(offset);
  if (distance < 1e-4) return false;
  vec3 direction = offset / distance;
  return Occluded(from + normal * (0.25 * size), direction, distance) &&
         Occluded(from + normal * size, direction, distance);
}
