// Picks a virtual shadow map's level of detail. Shared by the lookup and by
// the pass that asks for pages, which have to agree.

#ifndef VIRTUAL_SHADOW_LEVEL_GLSL_
#define VIRTUAL_SHADOW_LEVEL_GLSL_

// Match virtual_shadow_clipmap.dart.
const highp float kVirtualShadowPagesPerSide = 128.0;
const highp float kVirtualShadowPageTexels = 128.0;

// The side of a page of [level], for level 0 pages [page_size] wide. Rounded,
// since some GPUs return an inexact power of two.
highp float VirtualShadowPageSize(highp float level, highp float page_size) {
  return floor(exp2(level) + 0.5) * page_size;
}

// A pixel's width in the world at view depth [depth], or that of the lens blur
// over it. [pixel] and [eye] as light_space_matrix[1][2] and [3] in
// virtual_shadow.glsl.
highp float VirtualShadowPixelWidth(highp vec4 pixel, highp vec4 eye,
                                    highp float depth) {
  return max(pixel.x + pixel.y * depth, eye.w * abs(depth - pixel.w));
}

// The level whose texels are no larger than [width], the finer of a pixel's
// and what the filter can show. [offset] is the point's light-space distance
// from the eye. Far from it a finer level's window ends, so a coarser one
// takes over.
highp float VirtualShadowLevel(highp float width, highp vec2 offset,
                               highp float page_size, highp float levels) {
  highp float fitting =
      floor(log2(max(width * kVirtualShadowPageTexels / page_size, 1.0)));
  highp float reach = max(abs(offset.x), abs(offset.y));
  highp float covering = ceil(log2(max(
      reach / ((0.5 * kVirtualShadowPagesPerSide - 2.0) * page_size), 1.0)));
  return min(max(fitting, covering), levels - 1.0);
}

// The texels along a local map's side at level 0. Its last level is one page.
const highp float kVirtualShadowLocalTexels = 16384.0;
const highp float kVirtualShadowLocalLastLevel = 7.0;

// The width of a local map's block of the page table.
const highp float kVirtualShadowLocalTableWidth = 192.0;

// Match virtual_shadow_local_map.dart. Maps from this index on are small, for
// lights that take little of the view. They start at a coarser level, and their
// blocks fill the space beside the clipmap's table.
const highp float kVirtualShadowFirstSmallMap = 1024.0;
const highp float kVirtualShadowSmallFirstLevel = 4.0;
const highp float kVirtualShadowSmallTableWidth = 12.0;
const highp float kVirtualShadowSmallTableHeight = 8.0;
const highp float kVirtualShadowSmallTableStart = 2048.0;

bool VirtualShadowIsSmall(highp float map) {
  return map > kVirtualShadowFirstSmallMap - 0.5;
}

// Matches virtual_shadow_space.dart. Maps from this index on are the clipmaps
// of the directional lights after the primary one, whose map is 0.
const highp float kVirtualShadowFirstSunMap = 4096.0;

bool VirtualShadowIsSun(highp float map) {
  return map < 0.5 || map > kVirtualShadowFirstSunMap - 0.5;
}

// The pages along a local map's side at [level].
highp float VirtualShadowLocalSide(highp float level) {
  return floor(kVirtualShadowPagesPerSide * exp2(-level) + 0.5);
}

// How much of a local map a pixel [width] wide in the world covers at distance
// [view_z] from the light, or what the filter can still show.
highp float VirtualShadowLocalWidth(highp float width, highp float view_z,
                                    highp float half_width,
                                    highp float radius) {
  return max(width / max(2.0 * half_width * view_z, 1e-5), radius / 32.0);
}

// The level of local map [map] whose texels are no larger than [width] of it, or
// the finest it has.
highp float VirtualShadowLocalLevel(highp float map, highp float width) {
  return clamp(floor(log2(max(width * kVirtualShadowLocalTexels, 1.0))),
               VirtualShadowIsSmall(map) ? kVirtualShadowSmallFirstLevel : 0.0,
               kVirtualShadowLocalLastLevel);
}

// The place of [uv]'s page in the block that [map] has in the page table (see
// VirtualShadowLocalMap.tableOffset).
highp vec2 VirtualShadowLocalCell(highp float map, highp vec2 uv,
                                  highp float level) {
  highp float side = VirtualShadowLocalSide(level);
  highp float first = VirtualShadowIsSmall(map)
      ? kVirtualShadowSmallTableHeight
      : kVirtualShadowPagesPerSide;
  highp vec2 offset = side > first - 0.5 ? vec2(0.0)
                                         : vec2(first, first - 2.0 * side);
  return offset + clamp(floor(uv * side), vec2(0.0), vec2(side - 1.0));
}

// The table texel of local map [map]'s page at [uv], from the table's corner.
// The blocks lie in rows under the clipmap's, in a table as wide as [columns]
// pages, and the small ones beside it.
highp vec2 VirtualShadowLocalEntry(highp float map, highp vec2 uv,
                                   highp float level, highp float columns) {
  bool small = VirtualShadowIsSmall(map);
  highp vec2 start = small ? vec2(kVirtualShadowSmallTableStart, 0.0)
                           : vec2(0.0, kVirtualShadowPagesPerSide);
  highp vec2 size = small ? vec2(kVirtualShadowSmallTableWidth,
                                 kVirtualShadowSmallTableHeight)
                          : vec2(kVirtualShadowLocalTableWidth,
                                 kVirtualShadowPagesPerSide);
  highp float place = map - (small ? kVirtualShadowFirstSmallMap : 1.0);
  highp float per_row =
      floor((columns * kVirtualShadowPageTexels - start.x) / size.x);
  highp float row = floor((place + 0.5) / per_row);
  return start + vec2(place - row * per_row, row) * size +
         VirtualShadowLocalCell(map, uv, level);
}

#endif  // VIRTUAL_SHADOW_LEVEL_GLSL_
