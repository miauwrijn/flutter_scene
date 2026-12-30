// Reads the surface that virtual geometry found at this pixel, for a material
// drawn as a proxy over the screen. The material declares:
//
//   { type: sampler2d, name: geometry_surface_a },
//   { type: sampler2d, name: geometry_surface_b },
//   { type: float, name: geometry_material },
//   { type: vec3, name: geometry_screen_corner },
//   { type: vec3, name: geometry_screen_right },
//   { type: vec3, name: geometry_screen_down },
//
// and sets `writable_varyings` and `writes_depth_override`. GetUV0() is the
// position on the screen, from the top left. A material that also reads a
// virtual texture includes virtual_texture.glsl before this file.
#ifndef FLUTTER_SCENE_VIRTUAL_GEOMETRY_SURFACE_GLSL
#define FLUTTER_SCENE_VIRTUAL_GEOMETRY_SURFACE_GLSL

struct GeometrySurface {
  highp vec3 position;
  highp vec3 normal;
  vec3 color;
  highp vec2 uv;
  // Per pixel changes to the right and down, taken from neighbors on the same
  // surface.
  highp vec3 position_dx;
  highp vec3 position_dy;
  highp vec2 uv_dx;
  highp vec2 uv_dy;
  // The second texture channel, 0 where the mesh has none.
  highp vec2 uv1;
  highp vec2 uv1_dx;
  highp vec2 uv1_dy;
  // The mesh's own tangent and the bitangent's sign, or 0 without one.
  highp vec4 tangent;
  bool front_facing;
  // Whether `color` is a debug view to show as it is.
  bool debug;
};

highp vec3 GeometryOctDecode(highp float packed, highp float steps) {
  highp vec2 e = vec2(floor(packed / steps), mod(packed, steps)) /
                     (steps - 1.0) * 2.0 - 1.0;
  highp vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0,
                                    n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

// The bits that flutter_scene_virtual_geometry_resolve.comp packs in a float.
uint GeometryCode(highp float packed) {
  return floatBitsToUint(packed) - 0x00800000u;
}

// The change over one pixel along `axis`, from whichever neighbor of the same
// material lies closer. Returns the side it was on, or 0 for neither. `ray` goes
// from the eye to depth 1 at the pixel, and changes by `ray_step` to the next.
int GeometryStep(ivec2 pixel, ivec2 axis, ivec2 size, highp vec4 a,
                 highp vec3 ray, highp vec3 ray_step,
                 out highp vec3 position_step, out highp vec2 uv_step) {
  // The back and the material.
  const uint kSame = 0x3FD00000u;
  uint same = GeometryCode(a.y) & kSame;
  position_step = vec3(0.0);
  uv_step = vec2(0.0);
  highp float nearest = -1.0;
  int found = 0;
  for (int side = -1; side <= 1; side += 2) {
    ivec2 at = pixel + axis * side;
    if (any(lessThan(at, ivec2(0))) || any(greaterThanEqual(at, size))) {
      continue;
    }
    highp vec4 other = texelFetch(geometry_surface_a, at, 0);
    if (other.x <= 0.0 || (GeometryCode(other.y) & kSame) != same) continue;
    highp vec3 step =
        ray * ((other.x - a.x) * float(side)) + ray_step * other.x;
    highp float distance_squared = dot(step, step);
    if (nearest < 0.0 || distance_squared < nearest) {
      nearest = distance_squared;
      found = side;
      position_step = step;
      uv_step = (other.zw - a.zw) * float(side);
    }
  }
  return found;
}

// Discards the pixels of other materials.
GeometrySurface ReadGeometrySurface() {
  ivec2 size = textureSize(geometry_surface_b, 0);
  ivec2 pixel = clamp(ivec2(GetUV0() * vec2(size)), ivec2(0), size - 1);
  highp vec4 a = texelFetch(geometry_surface_a, pixel, 0);
  if (a.x <= 0.0) discard;
  vec4 b = texelFetch(geometry_surface_b, pixel, 0);
  uint code = GeometryCode(a.y);
  int owner = int((code >> 22u) & 255u) + 256 * int(b.a * 255.0 + 0.5);
  if (owner != int(material_params.geometry_material + 0.5)) discard;
  GeometrySurface surface;
  // The proxy is a rectangle at one depth all over. The ray goes through the
  // pixel that was read, which is not the fragment's own in a smaller target.
  highp vec3 across = material_params.geometry_screen_right;
  highp vec3 down = material_params.geometry_screen_down;
  highp vec3 eye = v_position + v_viewvector;
  highp vec2 at = (vec2(pixel) + 0.5) / vec2(size);
  highp vec3 ray = material_params.geometry_screen_corner - eye +
                   across * at.x + down * at.y;
  highp float to_unit = 1.0 / abs(dot(normalize(cross(across, down)), ray));
  ray *= to_unit;
  surface.position = eye + ray * a.x;
  surface.debug = ((code >> 21u) & 1u) != 0u;
  surface.normal = GeometryOctDecode(float(code & 0xFFFFFu), 1024.0);
  surface.color = b.rgb;
  surface.front_facing = ((code >> 20u) & 1u) == 0u;
  surface.uv = a.zw;
  int x_side = GeometryStep(pixel, ivec2(1, 0), size, a, ray,
                            across * (to_unit / float(size.x)),
                            surface.position_dx, surface.uv_dx);
  int y_side = GeometryStep(pixel, ivec2(0, 1), size, a, ray,
                            down * (to_unit / float(size.y)),
                            surface.position_dy, surface.uv_dy);
  // A strip one pixel wide still picks a mip from the direction it has.
  if (x_side == 0) surface.uv_dx = surface.uv_dy;
  if (y_side == 0) surface.uv_dy = surface.uv_dx;
  surface.uv1 = surface.uv1_dx = surface.uv1_dy = vec2(0.0);
  surface.tangent = vec4(0.0);
  if (textureSize(geometry_surface_a, 0).y > size.y) {
    ivec2 at = pixel + ivec2(0, size.y);
    highp vec3 detail = texelFetch(geometry_surface_a, at, 0).xyz;
    surface.uv1 = detail.xy;
    surface.uv1_dx = (texelFetch(geometry_surface_a, at + ivec2(x_side, 0), 0)
                          .xy - detail.xy) * float(x_side);
    surface.uv1_dy = (texelFetch(geometry_surface_a, at + ivec2(0, y_side), 0)
                          .xy - detail.xy) * float(y_side);
    if (x_side == 0) surface.uv1_dx = surface.uv1_dy;
    if (y_side == 0) surface.uv1_dy = surface.uv1_dx;
    if (detail.z > 0.5) {
      highp float code = detail.z - 1.0;
      surface.tangent = vec4(GeometryOctDecode(mod(code, 4194304.0), 2048.0),
                             code >= 4194304.0 ? -1.0 : 1.0);
    }
  }
#ifdef FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK
  // LookupVirtualTexture() expects the larger steps of the feedback target.
  highp float spacing = virtual_texture_feedback_info.feedback.x;
  surface.position_dx *= spacing;
  surface.position_dy *= spacing;
  surface.uv_dx *= spacing;
  surface.uv_dy *= spacing;
  surface.uv1_dx *= spacing;
  surface.uv1_dy *= spacing;
#endif
  return surface;
}

// Moves the fragment onto `surface`, for the lighting that follows.
void ShadeGeometrySurface(GeometrySurface surface) {
  highp vec3 eye = v_position + v_viewvector;
  v_position = surface.position;
  v_viewvector = eye - surface.position;
  v_normal = surface.normal;
}

// The surface with a texture channel as its `uv`.
GeometrySurface SelectGeometryUv(GeometrySurface surface, int channel) {
  if (channel == 1) {
    surface.uv = surface.uv1;
    surface.uv_dx = surface.uv1_dx;
    surface.uv_dy = surface.uv1_dy;
  }
  return surface;
}

vec4 SampleGeometryTexture(sampler2D image, GeometrySurface surface,
                           highp vec4 transform, float rotation) {
  highp vec2 uv = ApplyMaterialUvTransform(surface.uv, transform, rotation);
  return textureGrad(
      image, uv,
      ApplyMaterialUvTransform(surface.uv + surface.uv_dx, transform,
                               rotation) - uv,
      ApplyMaterialUvTransform(surface.uv + surface.uv_dy, transform,
                               rotation) - uv);
}

// PerturbNormal() with the mesh's tangent, or without one the surface's own
// derivatives, which the screen's would not be at the edge of a surface.
vec3 PerturbGeometryNormal(sampler2D image, GeometrySurface surface,
                           highp vec4 transform, float rotation, float scale) {
  vec3 map = SampleGeometryTexture(image, surface, transform, rotation).xyz;
  map = map * 255.0 / 127.0 - 128.0 / 127.0;
  map.xy *= scale;
  highp vec3 authored =
      surface.tangent.xyz -
      surface.normal * dot(surface.normal, surface.tangent.xyz);
  if (surface.tangent.w != 0.0 && dot(authored, authored) > 1e-10) {
    authored = normalize(authored);
    highp vec3 across =
        cross(surface.normal, authored) * surface.tangent.w;
    return normalize(authored * (surface.front_facing ? map.x : -map.x) +
                     across * map.y + surface.normal * map.z);
  }
  highp vec2 uv = ApplyMaterialUvTransform(surface.uv, transform, rotation);
  highp vec2 uv_dx = ApplyMaterialUvTransform(surface.uv + surface.uv_dx,
                                              transform, rotation) - uv;
  highp vec2 uv_dy = ApplyMaterialUvTransform(surface.uv + surface.uv_dy,
                                              transform, rotation) - uv;
  highp vec3 normal = surface.normal;
  highp vec3 y_perpendicular = cross(surface.position_dy, normal);
  highp vec3 x_perpendicular = cross(normal, surface.position_dx);
  highp vec3 tangent = y_perpendicular * uv_dx.x + x_perpendicular * uv_dy.x;
  highp vec3 bitangent = y_perpendicular * uv_dx.y + x_perpendicular * uv_dy.y;
  highp float largest = max(dot(tangent, tangent), dot(bitangent, bitangent));
  if (largest < 1e-24) return normal;
  highp float orientation =
      dot(cross(surface.position_dx, surface.position_dy), normal) < 0.0
          ? -1.0 : 1.0;
  float facing = surface.front_facing ? 1.0 : -1.0;
  tangent *= orientation * facing;
  bitangent *= -orientation * facing;
  highp float to_unit = inversesqrt(largest);
  return normalize(tangent * (map.x * to_unit) +
                   bitangent * (map.y * to_unit) + normal * map.z);
}

#endif
