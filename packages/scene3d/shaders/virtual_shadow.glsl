// Looks up shadows in a virtual shadow map, the sun's in a clipmap around the
// eye and each spot cone's and cube face's in a map of its own.
//
// The pages and their table share the shadow atlas with the spot and point
// tiles, so this needs no sampler of its own. The cascades are unused then, so
// their matrices carry its uniforms (see VirtualShadowFrame.pack):
//   light_space_matrix[0]: world to light space, xy in world units and z over
//     the depth range.
//   light_space_matrix[1][0]: levels, level 0's page size, pages per pool row,
//     the page table's first atlas row.
//   light_space_matrix[1][1]: xy one atlas texel in UV, z 1 / depth range,
//     w the rays per pixel of a contact-hardening shadow.
//   light_space_matrix[1][2]: a pixel's width as x + y * view depth, z the
//     least width that matters under the filter, w the focus distance.
//   light_space_matrix[1][3]: xy the eye in light space, z the samples along
//     a ray, w how fast the depth of field blurs away from its focus.
//   light_space_matrix[2] and [3][0..1]: two vectors for each directional light
//     after the primary one, its axes across and up in xyz and their offsets
//     in w.
//   light_space_matrix[3][2]: xyz where those lights' depth ranges start, w the
//     first atlas row of their page tables.
//   light_space_matrix[3][3]: xyz the eye in the world.
//
// Requires, declared before this file is included: the FragInfo uniform block
// (as `frag_info`), the `shadow_map` sampler, and directional_shadow.glsl.

#ifndef VIRTUAL_SHADOW_GLSL_
#define VIRTUAL_SHADOW_GLSL_

#include <virtual_shadow_page.glsl>

// One bilinear percentage-closer tap at [position]. The receiver is a plane
// through [receiver] with depth gradient [slope], and each texel is compared at
// its own middle, so a tilted surface does not shadow itself on a coarse page
// either. [slack] is the depth allowed per texel, for surfaces that curve away
// from the plane.
float VirtualShadowPageTap(VirtualShadowPage page, highp vec2 position,
                           highp vec3 receiver, highp vec2 slope,
                           highp float slack) {
  highp vec2 texel = (position - page.corner) / page.texel - 0.5;
  highp vec2 base =
      clamp(floor(texel), vec2(0.0), vec2(kVirtualShadowPageTexels - 2.0));
  vec2 weight = clamp(texel - base, 0.0, 1.0);
  highp vec2 middle = page.corner + (base + 0.5) * page.texel - receiver.xy;
  highp float depth = receiver.z + dot(middle, slope) - page.texel * slack;
  highp vec2 step_depth = slope * page.texel;
  // Cleared texels hold 1, which has to read as lit past the depth range.
  highp vec4 receivers = min(
      vec4(depth, depth + step_depth.x, depth + step_depth.y,
           depth + step_depth.x + step_depth.y),
      vec4(1.0));
  highp vec4 casters = vec4(VirtualShadowDepth(page, base),
                            VirtualShadowDepth(page, base + vec2(1.0, 0.0)),
                            VirtualShadowDepth(page, base + vec2(0.0, 1.0)),
                            VirtualShadowDepth(page, base + vec2(1.0, 1.0)));
  vec4 lit = step(receivers, casters);
  float result = mix(mix(lit.x, lit.y, weight.x),
                     mix(lit.z, lit.w, weight.x), weight.y);
  return page.found ? result : 1.0;
}

// Noise that differs from pixel to pixel, 0 to 1.
float VirtualShadowNoise() {
  return fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                                      vec2(0.06711056, 0.00583715))));
}

// The rotation, as its cosine and sine, that [noise] turns the samples by.
vec2 VirtualShadowRotation(float noise) {
  return vec2(cos(noise * 6.28318531), sin(noise * 6.28318531));
}

// The point at angle [theta] and distance [radius], turned by [rotation].
vec2 VirtualShadowPolar(float theta, float radius, vec2 rotation) {
  vec2 p = vec2(cos(theta), sin(theta)) * radius;
  return vec2(p.x * rotation.x - p.y * rotation.y,
              p.x * rotation.y + p.y * rotation.x);
}

// The filter's sample positions, spread evenly over the unit disk.
vec2 VirtualShadowDisk(int i, float count, vec2 rotation) {
  return VirtualShadowPolar(float(i) * 2.39996323,
                            sqrt((float(i) + 0.5) / count), rotation);
}

#ifdef FLUTTER_SCENE_VIRTUAL_SHADOW_DEBUG
// The rays the last lookup took.
float virtual_shadow_rays = 0.0;
#endif

#ifndef FLUTTER_SCENE_NO_PCSS_SHADOWS
// Where ray [i] ends on the light, on the unit disk. Any first few rays cover
// the disk.
vec2 VirtualShadowRayTarget(int i, vec2 rotation) {
  return VirtualShadowPolar(float(i) * 2.39996323,
                            sqrt(fract((float(i) + 0.5) * 0.61803399)),
                            rotation);
}

// How far along its ray step [k] of [steps] lies, 1 to 0 from the far end.
// Steps get closer near the surface, where the edge is sharp.
float VirtualShadowRayShare(int k, int steps, float jitter) {
  float share =
      k == 0 ? 1.0 : (float(steps - k) - jitter) / float(steps);
  return share * share;
}

// The share of the sun's disk that rays from [receiver] reach, marched through
// the depth pages. The edge sharpens where a caster touches the surface and
// widens with their distance.
//
// The map holds the first surface under the sun only, so a ray counts as
// blocked where that surface lies between two of its steps. One that dips
// behind a caster meets nothing there, even if a second caster hides below.
float TraceVirtualShadow(highp vec3 receiver, highp vec2 slope,
                         highp float level, highp float texel, vec2 rotation,
                         float noise) {
  highp float depth_scale = frag_info.light_space_matrix[1][1].z;
  int rays = int(frag_info.light_space_matrix[1][1].w + 0.5);
  int steps = int(frag_info.light_space_matrix[1][3].z + 0.5);
  highp float cone = tan(frag_info.camera_right.w);
  // Past this distance toward the sun the edge gets no wider.
  highp float reach =
      min(frag_info.shadow_softness / max(cone, 1e-5), 0.5 / depth_scale);
  // Most steps stay on one page, which is looked up once.
  highp float page_size =
      VirtualShadowPageSize(level, frag_info.light_space_matrix[1][0].y);
  highp vec2 page_cell = floor(receiver.xy / page_size);
  VirtualShadowPage page = FindVirtualShadowPage(receiver.xy, level);
  float hits = 0.0;
  float taken = 0.0;
  for (int i = 0; i < 32; i++) {
    // Rays that agree so far are taken for the rest.
    bool agree = i == 4 && (hits < 0.5 || hits > 3.5);
    if (agree) rays = min(rays, 4);
    if (i >= rays) break;
    vec2 disk = VirtualShadowRayTarget(i, rotation);
    // Each ray starts elsewhere in the texel, which hides its square.
    highp vec2 start = disk * texel;
    highp float start_depth = receiver.z + dot(start, slope);
    float jitter = fract(noise + float(i) * 0.7548777);
    float hit = 0.0;
    // Everything past the ray's far end counts as at that end.
    highp float above = -1.0;
    for (int k = 0; k < 32; k++) {
      if (k >= steps || hit > 0.5) break;
      highp float along = reach * VirtualShadowRayShare(k, steps, jitter);
      highp vec2 aside = disk * cone * along;
      highp float ray = start_depth - along * depth_scale +
          min(dot(aside, slope), 0.0);
      highp vec2 at = receiver.xy + start + aside;
      highp vec2 cell = floor(at / page_size);
      if (any(notEqual(cell, page_cell))) {
        page = FindVirtualShadowPage(at, level);
        page_cell = cell;
      }
      highp float caster = VirtualShadowDepthAt(page, at);
      // A texel's depth is its middle's.
      highp float slack = page.texel *
          (0.5 * (abs(slope.x) + abs(slope.y)) + depth_scale);
      // Reach back half a step, against gaps between them.
      highp float farther =
          above < 0.0 ? -1.0 : above - 0.5 * (ray - above);
      if (page.found && caster < ray - slack && caster >= farther) {
        hit = 1.0;
      }
      above = ray;
    }
    hits += hit;
    taken += 1.0;
  }
#ifdef FLUTTER_SCENE_VIRTUAL_SHADOW_DEBUG
  virtual_shadow_rays = taken;
#endif
  return 1.0 - hits / max(taken, 1.0);
}
#endif

// The radius of a soft edge, in pixels, under which five taps are enough.
const float kVirtualShadowNarrowEdge = 6.0;

// The radius of a soft edge, in texels, from which rays trace it.
const float kVirtualShadowTracedEdge = 2.0;

// The sun's visibility at [biased_world_pos], 1 lit to 0 shadowed. [n] is the
// geometric normal.
float SampleVirtualShadow(highp vec3 biased_world_pos, vec3 n) {
  highp mat4 to_light = frag_info.light_space_matrix[0];
  highp vec4 grid = frag_info.light_space_matrix[1][0];
  highp float depth_scale = frag_info.light_space_matrix[1][1].z;
  highp vec4 pixel = frag_info.light_space_matrix[1][2];
  highp vec3 receiver = (to_light * vec4(biased_world_pos, 1.0)).xyz;

  // The receiving plane's depth gradient across the light.
  vec3 across = vec3(to_light[0][0], to_light[1][0], to_light[2][0]);
  vec3 up = vec3(to_light[0][1], to_light[1][1], to_light[2][1]);
  vec3 along = normalize(frag_info.directional_light_direction.xyz);
  float facing = dot(n, along);
  facing = (facing < 0.0 ? -1.0 : 1.0) * max(abs(facing), 0.1);
  highp vec2 slope =
      -vec2(dot(n, across), dot(n, up)) / facing * depth_scale;
  receiver.z -= frag_info.shadow_bias * depth_scale;

  float filter_index = frag_info.directional_light_direction.w;
  bool contact_hardening = filter_index > 1.5 && filter_index < 2.5;
#ifdef FLUTTER_SCENE_NO_PCSS_SHADOWS
  contact_hardening = false;
#endif
  highp vec4 eye = frag_info.light_space_matrix[1][3];
  highp float width =
      VirtualShadowPixelWidth(pixel, eye, GetFragmentViewDepth());
  // A blurred edge shows no fine texels. pixel.z is 0 where the edge may be
  // sharp.
  width = max(width, pixel.z);
  highp float level =
      VirtualShadowLevel(width, receiver.xy - eye.xy, grid.y, grid.x);
  highp float texel =
      VirtualShadowPageSize(level, grid.y) / kVirtualShadowPageTexels;

  // The stable filters keep one pattern, the others turn it per pixel.
  bool rotated = filter_index < 0.5 || contact_hardening;
  float noise = VirtualShadowNoise();
  vec2 rotation = rotated ? VirtualShadowRotation(noise) : vec2(1.0, 0.0);

  highp float radius = max(frag_info.shadow_softness, texel);
  float lit = 1.0;
  // Rays only show in an edge that is wider than a few texels. The taps below
  // soften a narrower one, and one within a texel needs a single tap.
  bool traced = contact_hardening &&
      frag_info.light_space_matrix[1][1].w > 0.5 &&
      frag_info.shadow_softness > kVirtualShadowTracedEdge * texel;
#ifndef FLUTTER_SCENE_NO_PCSS_SHADOWS
  if (traced) {
    lit = TraceVirtualShadow(receiver, slope, level, texel, rotation, noise);
  }
#endif
  if (!traced) {
    // Most pixels are fully lit or fully shadowed, so the middle and the outer
    // ring decide whether the whole disk is needed. One loop, since each call
    // puts another copy of the tap in the shader.
    int taps =
        contact_hardening && frag_info.shadow_softness <= texel ? 1 : 5;
    // The turned patterns of neighboring pixels fill in a narrow edge.
    bool narrow = rotated && radius < kVirtualShadowNarrowEdge * width;
    float sum = 0.0;
    for (int i = 0; i < 21; i++) {
      if (i < taps) {
        highp vec2 at = receiver.xy;
        if (i > 0) {
          at += VirtualShadowDisk(i < 5 ? i + 11 : i - 5, 16.0, rotation) *
              radius;
        }
        sum += VirtualShadowPageTap(FindVirtualShadowPage(at, level), at,
                                    receiver, slope, 0.5 * depth_scale);
      }
      if (i == 4 && taps == 5 && !narrow && sum > 0.001 && sum < 4.999) {
        taps = 21;
        sum = 0.0;
      }
    }
    lit = sum / (taps == 21 ? 16.0 : float(taps));
  }
  return lit;
}

// Where a directional light after the primary one looks from.
struct VirtualShadowSun {
  // Its axes, with the offset to light space in w.
  highp vec4 across;
  highp vec4 up;
  highp float depth_start;
};

VirtualShadowSun GetVirtualShadowSun(highp float map) {
  highp float index = map - kVirtualShadowFirstSunMap;
  highp vec4 starts = frag_info.light_space_matrix[3][2];
  VirtualShadowSun sun;
  sun.across = frag_info.light_space_matrix[2][0];
  sun.up = frag_info.light_space_matrix[2][1];
  sun.depth_start = starts.x;
  if (index > 1.5) {
    sun.across = frag_info.light_space_matrix[3][0];
    sun.up = frag_info.light_space_matrix[3][1];
    sun.depth_start = starts.z;
  } else if (index > 0.5) {
    sun.across = frag_info.light_space_matrix[2][2];
    sun.up = frag_info.light_space_matrix[2][3];
    sun.depth_start = starts.y;
  }
  return sun;
}

// The light-space position of [world], as light_space_matrix[0] gives it for
// the primary light.
highp vec3 VirtualShadowSunPosition(VirtualShadowSun sun, highp vec3 world) {
  highp vec4 point = vec4(world, 1.0);
  return vec3(dot(sun.across, point), dot(sun.up, point),
              dot(cross(sun.up.xyz, sun.across.xyz), world) *
                      frag_info.light_space_matrix[1][1].z +
                  sun.depth_start);
}

// The finest drawn page of map [map] at [uv], from [level] up. For a
// directional light [uv] is in light-space units.
VirtualShadowPage FindVirtualLocalShadowPage(highp float map, highp vec2 uv,
                                             highp float level) {
  highp vec4 grid = frag_info.light_space_matrix[1][0];
  bool is_sun = VirtualShadowIsSun(map);
  highp vec2 entry;
  if (is_sun) {
    highp vec2 cell = floor(uv / VirtualShadowPageSize(level, grid.y));
    entry = mod(cell, kVirtualShadowPagesPerSide) +
        kVirtualShadowPagesPerSide *
            vec2(level, map - kVirtualShadowFirstSunMap) +
        vec2(0.0, frag_info.light_space_matrix[3][2].w);
  } else {
    entry = VirtualShadowLocalEntry(map, uv, level, grid.z) +
        vec2(0.0, grid.w);
  }
  VirtualShadowPage page = ReadVirtualShadowEntry(entry + 0.5);
  if (is_sun) {
    highp float size = VirtualShadowPageSize(page.level, grid.y);
    page.corner = floor(uv / size) * size;
    page.texel = size / kVirtualShadowPageTexels;
  } else {
    highp float side = VirtualShadowLocalSide(page.level);
    page.corner = min(floor(uv * side), vec2(side - 1.0)) / side;
    page.texel = 1.0 / (side * kVirtualShadowPageTexels);
  }
  return page;
}

// The light a local map belongs to, for the width of its soft edges. [across]
// and [up] are its half axes in the map's frame, right, up and away from the
// light, and [is_rect] tells a panel from a disk. All zero for a light without
// a size, whose edge then widens as [radius] says (see
// SampleVirtualLocalShadow).
struct VirtualShadowSource {
  highp vec3 across;
  highp vec3 up;
  bool is_rect;
};

#ifndef FLUTTER_SCENE_NO_PCSS_SHADOWS
// The share of [source] that rays from [receiver] reach, marched through local
// map [map]. As TraceVirtualShadow, but in the light's perspective, where a
// share t of the way to a point o on the light lies at (P + k o) / (1 + k) with
// k = t / (1 - t), and so moves over the map by k o alone. For a directional
// light [half_width] is the tangent of its angular radius.
float TraceVirtualLocalShadow(highp float map, highp vec3 receiver,
                              highp vec2 slope, highp float view_z,
                              highp float proj_a, highp float half_width,
                              highp float slack_scale, highp float radius,
                              highp float level, VirtualShadowSource source,
                              vec2 rotation, float noise) {
  int rays = int(frag_info.light_space_matrix[1][1].w + 0.5);
  int steps = int(frag_info.light_space_matrix[1][3].z + 0.5);
  bool is_sun = VirtualShadowIsSun(map);
  highp float depth_scale = frag_info.light_space_matrix[1][1].z;
  highp float texel =
      floor(exp2(level) + 0.5) / kVirtualShadowLocalTexels;
  highp float map_scale = 0.5 / max(half_width, 1e-5);
  // Window depth is proj_a - depth_b / distance.
  highp float depth_b = max(proj_a - receiver.z, 1e-7) * view_z;
  highp vec2 from = (receiver.xy - 0.5) / map_scale * view_z;
  highp float size = max(length(source.across), length(source.up));
  bool sized = size > 0.0;
  if (!sized) size = 2.5 * radius / map_scale * view_z;
  // How far along a ray may get before it leaves the radius.
  highp float farthest = radius * view_z / max(size * map_scale, 1e-6);
  highp float reach = min(farthest / (1.0 + farthest), 0.95);
  if (is_sun) {
    texel = VirtualShadowPageSize(level,
                                  frag_info.light_space_matrix[1][0].y) /
        kVirtualShadowPageTexels;
    reach = min(radius / max(half_width, 1e-5), 0.5 / depth_scale);
  }
  float hits = 0.0;
  float taken = 0.0;
  for (int i = 0; i < 32; i++) {
    bool agree = i == 4 && (hits < 0.5 || hits > 3.5);
    if (agree) rays = min(rays, 4);
    if (i >= rays) break;
    vec2 disk = VirtualShadowRayTarget(i, rotation);
    highp vec2 start = disk * texel;
    vec2 spot = source.is_rect
        ? disk * length(disk) / max(max(abs(disk.x), abs(disk.y)), 1e-4)
        : disk;
    highp vec3 target = sized
        ? source.across * spot.x + source.up * spot.y
        : vec3(disk * size, 0.0);
    highp float start_depth = receiver.z + dot(start, slope);
    float jitter = fract(noise + float(i) * 0.7548777);
    float hit = 0.0;
    highp float above = -1.0;
    for (int k = 0; k < 32; k++) {
      if (k >= steps || hit > 0.5) break;
      highp float t = reach * VirtualShadowRayShare(k, steps, jitter);
      highp vec2 aside = disk * half_width * t;
      highp float rise = t * depth_scale;
      if (!is_sun) {
        highp float along = t / (1.0 - t);
        highp float distance = max(view_z + along * target.z, 1e-4);
        aside = ((from + along * target.xy) / distance - from / view_z) *
            map_scale;
        rise = depth_b * ((1.0 + along) / distance - 1.0 / view_z);
      }
      // From the receiver's own depth, which the plane under the ray may
      // lower further.
      highp float ray =
          start_depth - rise + min(dot(aside, slope), 0.0);
      highp vec2 at = receiver.xy + start + aside;
      bool inside = is_sun || (all(greaterThanEqual(at, vec2(0.0))) &&
                               all(lessThanEqual(at, vec2(1.0))));
      VirtualShadowPage page = FindVirtualLocalShadowPage(
          map, is_sun ? at : clamp(at, 0.0, 1.0), level);
      highp float caster = VirtualShadowDepthAt(page, at);
      highp float slack = page.texel *
          (0.5 * (abs(slope.x) + abs(slope.y)) + 2.0 * slack_scale);
      highp float farther =
          above < -0.5 ? -1.0 : above - 0.5 * (ray - above);
      if (page.found && inside && caster < ray - slack &&
          caster >= farther) {
        hit = 1.0;
      }
      above = max(ray, 0.0);
    }
    hits += hit;
    taken += 1.0;
  }
#ifdef FLUTTER_SCENE_VIRTUAL_SHADOW_DEBUG
  virtual_shadow_rays = taken;
#endif
  return 1.0 - hits / max(taken, 1.0);
}
#endif

// The level of local map [map] to read at this fragment, for a point at
// distance [view_z] from the light. See SampleVirtualLocalShadow.
highp float VirtualLocalShadowLevel(highp float map, highp float view_z,
                                    highp float half_width,
                                    highp float radius) {
  highp float pixel_width = VirtualShadowPixelWidth(
      frag_info.light_space_matrix[1][2], frag_info.light_space_matrix[1][3],
      GetFragmentViewDepth());
  return VirtualShadowLocalLevel(
      map, VirtualShadowLocalWidth(pixel_width, view_z, half_width, radius));
}

// The same for the clipmap of a directional light after the primary one, at
// light-space [position].
highp float VirtualShadowSunLevel(VirtualShadowSun sun,
                                  highp vec2 position) {
  highp vec4 grid = frag_info.light_space_matrix[1][0];
  highp float width = VirtualShadowPixelWidth(
      frag_info.light_space_matrix[1][2], frag_info.light_space_matrix[1][3],
      GetFragmentViewDepth());
  highp vec3 eye = VirtualShadowSunPosition(
      sun, frag_info.light_space_matrix[3][3].xyz);
  return VirtualShadowLevel(width, position - eye.xy, grid.y, grid.x);
}

// The visibility, 1 lit to 0 shadowed, of a point in map [map] at [level].
//
// [proj] is its place on the map in xy and its window depth in z, which is
// [proj_a] - B / [view_z], and [slope] the depth gradient of its surface.
// [half_width] is the map's half width at a distance of 1. The edge is as wide
// as [source] makes it, but at most [radius] of the map, and sharper near the
// caster.
//
// In the clipmap of a directional light [proj] is the light-space position,
// [half_width] the tangent of the light's angular radius, and [radius] is in the
// world.
float SampleVirtualLocalShadow(highp float map, highp vec3 proj,
                               highp vec2 slope, highp float view_z,
                               highp float proj_a, highp float half_width,
                               highp float depth_bias, highp float radius,
                               highp float level, VirtualShadowSource source) {
  bool is_sun = VirtualShadowIsSun(map);
  // Half a texel of world depth, in window depth.
  highp float slack = is_sun ? 0.5 * frag_info.light_space_matrix[1][1].z
                             : max(proj_a - proj.z, 0.0) * half_width;
  highp vec3 receiver = vec3(proj.xy, proj.z - depth_bias);
  float visibility = 1.0;
  bool traced = false;
#ifndef FLUTTER_SCENE_NO_PCSS_SHADOWS
  traced = true;
#endif
  bool hard = radius <= 0.0 ||
      (traced && frag_info.light_space_matrix[1][1].w < 0.5);
  if (hard) {
    visibility = VirtualShadowPageTap(
        FindVirtualLocalShadowPage(map, receiver.xy, level), receiver.xy,
        receiver, slope, slack);
  } else {
    float noise = VirtualShadowNoise();
    vec2 rotation = VirtualShadowRotation(noise);
#ifndef FLUTTER_SCENE_NO_PCSS_SHADOWS
    visibility = TraceVirtualLocalShadow(map, receiver, slope, view_z, proj_a,
                                         half_width, slack, radius, level,
                                         source, rotation, noise);
#else
    // What blocks the light around the point, and how far from it.
    highp float blockers = 0.0;
    float blocked = 0.0;
    for (int i = 0; i < 6; i++) {
      highp vec2 at =
          receiver.xy + VirtualShadowDisk(i, 6.0, rotation) * radius;
      if (!is_sun) at = clamp(at, 0.0, 1.0);
      VirtualShadowPage page = FindVirtualLocalShadowPage(map, at, level);
      highp vec2 texel = clamp(floor((at - page.corner) / page.texel),
                               vec2(0.0), vec2(kVirtualShadowPageTexels - 1.0));
      highp float caster = VirtualShadowDepth(page, texel);
      highp vec2 middle =
          page.corner + (texel + 0.5) * page.texel - receiver.xy;
      highp float plane = dot(middle, slope);
      if (page.found && caster < receiver.z + plane - page.texel * slack) {
        blockers += caster - plane;
        blocked += 1.0;
      }
    }
    if (blocked > 0.5) {
      highp float separation = max(receiver.z - blockers / blocked, 0.0) /
          max(proj_a - receiver.z, 1e-5);
      highp float spread = clamp(radius * separation * 2.5,
                                 0.75 / kVirtualShadowLocalTexels, radius);
      if (is_sun) spread = radius;
      float sum = 0.0;
      for (int i = 0; i < 8; i++) {
        highp vec2 at =
            receiver.xy + VirtualShadowDisk(i, 8.0, rotation) * spread;
        if (!is_sun) at = clamp(at, 0.0, 1.0);
        sum += VirtualShadowPageTap(FindVirtualLocalShadowPage(map, at, level),
                                    at, receiver, slope, slack);
      }
      visibility = sum * 0.125;
    }
#endif
  }
  return visibility;
}

#endif  // VIRTUAL_SHADOW_GLSL_
