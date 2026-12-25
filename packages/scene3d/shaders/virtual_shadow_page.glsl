// Finds the pages of a virtual shadow map and reads their depths. See
// virtual_shadow.glsl for the uniforms.
//
// Requires, declared before this file is included: a uniform block `frag_info`
// with `light_space_matrix`, and the `shadow_map` sampler.

#ifndef VIRTUAL_SHADOW_PAGE_GLSL_
#define VIRTUAL_SHADOW_PAGE_GLSL_

#include <virtual_shadow_level.glsl>

// Matches VirtualShadowPageCache.entryLevelScale.
const highp float kVirtualShadowEntryLevelScale = 65536.0;

// A drawn page. Lengths are in light-space units for the directional light, and
// fractions of the map for a local map.
struct VirtualShadowPage {
  highp vec2 corner;
  // The side of one of its texels.
  highp float texel;
  // Its top-left atlas texel.
  highp vec2 origin;
  highp float level;
  bool found;
};

// The page that the table entry at atlas texel [entry_texel] names. Its corner
// and texel are left for the caller.
VirtualShadowPage ReadVirtualShadowEntry(highp vec2 entry_texel) {
  highp float entry =
      textureLod(shadow_map,
                 entry_texel * frag_info.light_space_matrix[1][1].xy, 0.0).r;
  highp float columns = frag_info.light_space_matrix[1][0].z;
  highp float index = max(entry - 1.0, 0.0);
  VirtualShadowPage page;
  page.found = entry > 0.5;
  page.level = floor((index + 0.5) / kVirtualShadowEntryLevelScale);
  highp float slot = index - page.level * kVirtualShadowEntryLevelScale;
  highp float row = floor((slot + 0.5) / columns);
  page.origin = vec2(slot - row * columns, row) * kVirtualShadowPageTexels;
  page.corner = vec2(0.0);
  page.texel = 1.0;
  return page;
}

// The finest drawn page at light-space [position], from [level] up.
VirtualShadowPage FindVirtualShadowPage(highp vec2 position,
                                        highp float level) {
  highp vec4 grid = frag_info.light_space_matrix[1][0];
  highp vec2 cell = floor(position / VirtualShadowPageSize(level, grid.y));
  VirtualShadowPage page = ReadVirtualShadowEntry(
      mod(cell, kVirtualShadowPagesPerSide) +
      vec2(level * kVirtualShadowPagesPerSide, grid.w) + 0.5);
  highp float size = VirtualShadowPageSize(page.level, grid.y);
  page.corner = floor(position / size) * size;
  page.texel = size / kVirtualShadowPageTexels;
  return page;
}

// The caster depth at [texel] of [page], counted from its corner.
highp float VirtualShadowDepth(VirtualShadowPage page, highp vec2 texel) {
  // A page is stored top-down like the rest of the atlas, so V flips.
  highp vec2 atlas_texel =
      page.origin +
      vec2(texel.x + 0.5, kVirtualShadowPageTexels - 0.5 - texel.y);
  return textureLod(shadow_map,
                    atlas_texel * frag_info.light_space_matrix[1][1].xy, 0.0).r;
}

// The caster depth of the texel of [page] that holds [position].
highp float VirtualShadowDepthAt(VirtualShadowPage page, highp vec2 position) {
  return VirtualShadowDepth(
      page, clamp(floor((position - page.corner) / page.texel), vec2(0.0),
                  vec2(kVirtualShadowPageTexels - 1.0)));
}

#endif  // VIRTUAL_SHADOW_PAGE_GLSL_
