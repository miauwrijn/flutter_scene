// Ray queries against the traced scene (gi_scene.dart), shared by the kernels
// that light with rays.
//
// The scene is two levels, a top-level BVH over instances and a bottom-level
// BVH per mesh, both in GiBvhNodes' threaded layout (gi_bvh.dart). A ray that
// stops at any hit walks them without a stack. One that wants the nearest hit
// goes to the nearer child first and keeps the other on a stack, since the
// slowest of all rays holds up the whole dispatch. Instances past the top level's are tested one by one;
// those are the skinned meshes, whose bottom levels are refit on the GPU.
//
// With GI_VISIBILITY_ONLY defined there is only Trace and Occluded, which need
// neither texture.glsl nor the samplers.
//
// Requires texture.glsl, the `prefiltered_radiance` (unless GI_NO_SKY is
// defined) and `material_atlas` samplers, and, for where the kernel keeps its
// records:
//
//   vec4 BlasNodeRow(int i), BlasTriangleRow(int i), TlasNodeRow(int i),
//        InstanceRow(int i), MaterialRow(int i), LightRow(int i);
//   int TlasNodeCount(), FirstUnboundedInstance(), InstanceCount(),
//       PunctualLightCount();
//   vec4 MaterialAtlasInfo();     // xy: reciprocal size. z: tile edge. w: the
//                                 // roughness band a miss reads the sky at.
//   mat3 EnvironmentTransform();  // World to the environment's frame.
//   float EnvironmentIntensity();

const float kNoHit = 1e30;

// The nodes a ray may still visit. A kernel that limits its rays sets it first.
// One that runs out keeps the nearest hit so far, or misses.
int trace_steps = 0x7FFFFFFF;

struct Hit {
  float t;
  int triangle;
  int instance;
  vec2 barycentric;
};

// The distance at which a ray enters a box, or -1 when it misses it or enters
// past [t_max].
float EnterBox(vec3 origin, vec3 inverse_direction, vec3 low, vec3 high,
               float t_max) {
  vec3 near = (low - origin) * inverse_direction;
  vec3 far = (high - origin) * inverse_direction;
  vec3 t0 = min(near, far);
  vec3 t1 = max(near, far);
  float enter = max(max(t0.x, t0.y), max(t0.z, 0.0));
  float exit = min(min(t1.x, t1.y), min(t1.z, t_max));
  return enter <= exit ? enter : -1.0;
}

// The nodes to come back to, and where the ray enters them. Both levels share
// it.
const int kTraceStack = 48;
int trace_stack[kTraceStack];
float trace_enter[kTraceStack];

// Hit distance along the ray, or kNoHit, with the hit's barycentrics.
float HitTriangle(int index, vec3 origin, vec3 direction, out vec2 uv) {
  uv = vec2(0.0);
  vec3 v0 = BlasTriangleRow(index * 4).xyz;
  vec3 e1 = BlasTriangleRow(index * 4 + 1).xyz;
  vec3 e2 = BlasTriangleRow(index * 4 + 2).xyz;
  vec3 p = cross(direction, e2);
  float det = dot(e1, p);
  if (abs(det) < 1e-12) return kNoHit;
  float inverse_det = 1.0 / det;
  vec3 s = origin - v0;
  float u = dot(s, p) * inverse_det;
  if (u < 0.0 || u > 1.0) return kNoHit;
  vec3 q = cross(s, e1);
  float v = dot(direction, q) * inverse_det;
  if (v < 0.0 || u + v > 1.0) return kNoHit;
  float t = dot(e2, q) * inverse_det;
  uv = vec2(u, v);
  return t > 1e-5 ? t : kNoHit;
}

// Tests the triangles of a leaf.
void TraceLeaf(int packed, int triangle_base, int instance, vec3 origin,
               vec3 direction, inout Hit hit) {
  int first = packed / 8;
  int count = packed - first * 8;
  for (int i = 0; i < count; i++) {
    vec2 uv;
    int triangle = triangle_base + first + i;
    float t = HitTriangle(triangle, origin, direction, uv);
    if (t < hit.t) {
      hit.t = t;
      hit.triangle = triangle;
      hit.instance = instance;
      hit.barycentric = uv;
    }
  }
}

// Walks the subtree at [node] of a bottom level in the order of its nodes.
void WalkMesh(int node, int node_base, int triangle_base, int instance,
              vec3 origin, vec3 direction, vec3 inverse_direction,
              bool any_hit, inout Hit hit) {
  // The walk is over at the first node after the subtree.
  int end = int(BlasNodeRow((node_base + node) * 2).w);
  while (node != end && trace_steps > 0) {
    trace_steps--;
    vec4 low = BlasNodeRow((node_base + node) * 2);
    vec4 high = BlasNodeRow((node_base + node) * 2 + 1);
    if (EnterBox(origin, inverse_direction, low.xyz, high.xyz, hit.t) >= 0.0) {
      if (high.w < 0.0) {
        node += 1;
        continue;
      }
      TraceLeaf(int(high.w), triangle_base, instance, origin, direction, hit);
      if (any_hit && hit.triangle >= 0) return;
    }
    node = int(low.w);
  }
}

// Traces one instance's bottom level, or the part of it that the instance
// stands for. The ray's affine image in object space keeps its parameter, so
// distances compare across instances as they are. The stack is free from
// [bottom] on.
void TraceInstance(int instance, vec3 origin, vec3 direction, bool any_hit,
                   int bottom, inout Hit hit) {
  vec4 r0 = InstanceRow(instance * 4);
  vec4 r1 = InstanceRow(instance * 4 + 1);
  vec4 r2 = InstanceRow(instance * 4 + 2);
  vec4 meta = InstanceRow(instance * 4 + 3);
  vec3 o = vec3(dot(r0.xyz, origin) + r0.w, dot(r1.xyz, origin) + r1.w,
                dot(r2.xyz, origin) + r2.w);
  vec3 d = vec3(dot(r0.xyz, direction), dot(r1.xyz, direction),
                dot(r2.xyz, direction));
  vec3 inverse_direction = 1.0 / d;
  int node_base = int(meta.x);
  int triangle_base = int(meta.y);
  int node = int(abs(meta.w)) - 1;
  if (any_hit) {
    WalkMesh(node, node_base, triangle_base, instance, o, d, inverse_direction,
             true, hit);
    return;
  }
  int top = bottom;
  while (trace_steps > 0) {
    trace_steps--;
    int packed = int(BlasNodeRow((node_base + node) * 2 + 1).w);
    if (packed >= 0) {
      TraceLeaf(packed, triangle_base, instance, o, d, hit);
    } else {
      // The first child follows its parent, and its miss link is the second.
      int near = node + 1;
      vec4 low = BlasNodeRow((node_base + near) * 2);
      vec4 high = BlasNodeRow((node_base + near) * 2 + 1);
      float enter = EnterBox(o, inverse_direction, low.xyz, high.xyz, hit.t);
      int far = int(low.w);
      low = BlasNodeRow((node_base + far) * 2);
      high = BlasNodeRow((node_base + far) * 2 + 1);
      float enter_far =
          EnterBox(o, inverse_direction, low.xyz, high.xyz, hit.t);
      if (enter < 0.0 || (enter_far >= 0.0 && enter_far < enter)) {
        int other = near;
        near = far;
        far = other;
        float other_enter = enter;
        enter = enter_far;
        enter_far = other_enter;
      }
      if (enter_far >= 0.0) {
        if (top < kTraceStack) {
          trace_stack[top] = far;
          trace_enter[top] = enter_far;
          top++;
        } else {
          WalkMesh(far, node_base, triangle_base, instance, o, d,
                   inverse_direction, false, hit);
        }
      }
      if (enter >= 0.0) {
        node = near;
        continue;
      }
    }
    // Skips what lies behind the hits found since.
    while (top > bottom && trace_enter[top - 1] >= hit.t) top--;
    if (top == bottom) return;
    top--;
    node = trace_stack[top];
  }
}

// Traces the instances of a top-level leaf.
void TraceInstances(int packed, vec3 origin, vec3 direction, bool any_hit,
                    int bottom, inout Hit hit) {
  int first = packed / 8;
  int count = packed - first * 8;
  for (int i = 0; i < count; i++) {
    TraceInstance(first + i, origin, direction, any_hit, bottom, hit);
    if (any_hit && hit.triangle >= 0) return;
  }
}

// Walks the subtree at [node] of the top level in the order of its nodes.
void WalkScene(int node, vec3 origin, vec3 direction, vec3 inverse_direction,
               bool any_hit, inout Hit hit) {
  int end = int(TlasNodeRow(node * 2).w);
  while (node != end && trace_steps > 0) {
    trace_steps--;
    vec4 low = TlasNodeRow(node * 2);
    vec4 high = TlasNodeRow(node * 2 + 1);
    if (EnterBox(origin, inverse_direction, low.xyz, high.xyz, hit.t) >= 0.0) {
      if (high.w < 0.0) {
        node += 1;
        continue;
      }
      TraceInstances(int(high.w), origin, direction, any_hit, kTraceStack, hit);
      if (any_hit && hit.triangle >= 0) return;
    }
    node = int(low.w);
  }
}

// Goes through the top level, the nearer child first.
void TraceScene(vec3 origin, vec3 direction, vec3 inverse_direction,
                inout Hit hit) {
  int node = 0;
  int top = 0;
  while (trace_steps > 0) {
    trace_steps--;
    int packed = int(TlasNodeRow(node * 2 + 1).w);
    if (packed >= 0) {
      TraceInstances(packed, origin, direction, false, top, hit);
    } else {
      int near = node + 1;
      vec4 low = TlasNodeRow(near * 2);
      vec4 high = TlasNodeRow(near * 2 + 1);
      float enter =
          EnterBox(origin, inverse_direction, low.xyz, high.xyz, hit.t);
      int far = int(low.w);
      low = TlasNodeRow(far * 2);
      high = TlasNodeRow(far * 2 + 1);
      float enter_far =
          EnterBox(origin, inverse_direction, low.xyz, high.xyz, hit.t);
      if (enter < 0.0 || (enter_far >= 0.0 && enter_far < enter)) {
        int other = near;
        near = far;
        far = other;
        float other_enter = enter;
        enter = enter_far;
        enter_far = other_enter;
      }
      if (enter_far >= 0.0) {
        if (top < kTraceStack) {
          trace_stack[top] = far;
          trace_enter[top] = enter_far;
          top++;
        } else {
          WalkScene(far, origin, direction, inverse_direction, false, hit);
        }
      }
      if (enter >= 0.0) {
        node = near;
        continue;
      }
    }
    while (top > 0 && trace_enter[top - 1] >= hit.t) top--;
    if (top == 0) return;
    top--;
    node = trace_stack[top];
  }
}

// The nearest hit before [t_max], or with [any_hit] the first one found.
Hit Trace(vec3 origin, vec3 direction, float t_max, bool any_hit) {
  Hit hit;
  hit.t = t_max;
  hit.triangle = -1;
  hit.instance = -1;
  hit.barycentric = vec2(0.0);
  vec3 inverse_direction = 1.0 / direction;
  if (TlasNodeCount() > 0) {
    if (any_hit) {
      WalkScene(0, origin, direction, inverse_direction, true, hit);
      if (hit.triangle >= 0) return hit;
    } else {
      TraceScene(origin, direction, inverse_direction, hit);
    }
  }
  for (int i = FirstUnboundedInstance(); i < InstanceCount(); i++) {
    TraceInstance(i, origin, direction, any_hit, 0, hit);
    if (any_hit && hit.triangle >= 0) return hit;
  }
  return hit;
}

bool Occluded(vec3 origin, vec3 direction, float distance) {
  return Trace(origin, direction, distance, true).triangle >= 0;
}

#ifndef GI_VISIBILITY_ONLY

// A material texture's tile, wrapped like a repeat sampler.
// TODO(gi-trace-albedo): honor each texture's own address mode, texture
// transform, and texture coordinate set.
vec3 SampleMaterialTile(vec2 tile, vec2 uv) {
  float edge = MaterialAtlasInfo().z;
  vec2 texel = tile + vec2(0.5) + fract(uv) * (edge - 1.0);
  return textureLod(material_atlas, texel * MaterialAtlasInfo().xy, 0.0).rgb;
}

#ifndef GI_NO_SKY
vec3 SkyRadiance(vec3 direction) {
  vec3 environment_direction = EnvironmentTransform() * direction;
  return SampleRadianceEnv(prefiltered_radiance, environment_direction,
                           MaterialAtlasInfo().w) *
         EnvironmentIntensity();
}
#endif

// Punctual light [i]'s unshadowed irradiance at a surface, the lit shader's
// falloff, Lambert only. Also the direction and distance to shadow it along.
// TODO(gi-trace-lights): rect area lights add nothing. Sample one point on
// the rectangle per hit.
vec3 PunctualLightIrradiance(int i, vec3 position, vec3 normal,
                             out vec3 to_light, out float distance) {
  vec4 l0 = LightRow(i * 4);
  vec4 l1 = LightRow(i * 4 + 1);
  vec4 l2 = LightRow(i * 4 + 2);
  vec4 l3 = LightRow(i * 4 + 3);
  float type = l0.w;
  vec3 radiance = type > 2.5 ? vec3(0.0) : l1.rgb;
  distance = kNoHit;
  if (type < 0.5) {
    to_light = -normalize(l2.xyz);
  } else {
    vec3 offset = l0.xyz - position;
    float dist_sq = dot(offset, offset);
    distance = sqrt(max(dist_sq, 1e-8));
    to_light = offset / distance;
    float factor = dist_sq * l1.w * l1.w;
    float window = clamp(1.0 - factor * factor, 0.0, 1.0);
    float source_radius = l3.w;
    radiance *= (window * window) /
                max(pow(max(dist_sq, source_radius * source_radius),
                        l3.z * 0.5),
                    1e-4);
    if (type > 1.5) {
      float cone = clamp(dot(normalize(l2.xyz), -to_light) * l2.w + l3.x,
                         0.0, 1.0);
      radiance *= cone * cone;
    }
  }
  return radiance * max(dot(normal, to_light), 0.0);
}

// Every punctual light at a surface, each with a traced shadow ray.
// TODO(gi-trace-lights): every light is shaded at every hit. Pick a few by
// importance once scenes carry many.
vec3 PunctualIrradiance(vec3 position, vec3 normal) {
  vec3 sum = vec3(0.0);
  int count = PunctualLightCount();
  for (int i = 0; i < count; i++) {
    vec3 to_light;
    float distance;
    vec3 irradiance =
        PunctualLightIrradiance(i, position, normal, to_light, distance);
    if (max(irradiance.r, max(irradiance.g, irradiance.b)) <= 0.0) continue;
    if (Occluded(position, to_light, distance)) continue;
    sum += irradiance;
  }
  return sum;
}

// The geometry a hit landed on.
struct HitSurface {
  vec3 normal;
  int material;
  bool double_sided;
};

HitSurface ReadHitSurface(Hit hit) {
  vec4 t1 = BlasTriangleRow(hit.triangle * 4 + 1);
  vec4 t2 = BlasTriangleRow(hit.triangle * 4 + 2);
  vec4 r0 = InstanceRow(hit.instance * 4);
  vec4 r1 = InstanceRow(hit.instance * 4 + 1);
  vec4 r2 = InstanceRow(hit.instance * 4 + 2);
  vec4 meta = InstanceRow(hit.instance * 4 + 3);
  // An object normal goes to world by the transpose of world-to-object.
  vec3 object_normal = cross(t1.xyz, t2.xyz);
  HitSurface surface;
  surface.normal =
      normalize(r0.xyz * object_normal.x + r1.xyz * object_normal.y +
                r2.xyz * object_normal.z) *
      sign(meta.w);
  surface.material = int(meta.z);
  surface.double_sided = MaterialRow(surface.material * 3).w >= 0.5;
  return surface;
}

// The diffuse albedo and emission at a hit, textures included.
void ReadHitMaterial(Hit hit, HitSurface surface, out vec3 albedo,
                     out vec3 emission) {
  vec4 t0 = BlasTriangleRow(hit.triangle * 4);
  vec4 t1 = BlasTriangleRow(hit.triangle * 4 + 1);
  vec4 t3 = BlasTriangleRow(hit.triangle * 4 + 3);
  vec4 tiles = MaterialRow(surface.material * 3 + 2);
  vec2 barycentric = hit.barycentric;
  vec2 uv = vec2(t0.w, t1.w) * (1.0 - barycentric.x - barycentric.y) +
            t3.xy * barycentric.x + t3.zw * barycentric.y;
  albedo = MaterialRow(surface.material * 3).rgb;
  if (tiles.x >= 0.0) albedo *= SampleMaterialTile(tiles.xy, uv);
  emission = MaterialRow(surface.material * 3 + 1).rgb;
  if (tiles.z >= 0.0) emission *= SampleMaterialTile(tiles.zw, uv);
}
#endif  // GI_VISIBILITY_ONLY
