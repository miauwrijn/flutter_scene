// Writes the virtual shadow page a block of pixels needs, for the CPU to read
// back, on a device without compute shaders. One output pixel stands for one
// block, and samples a different spot of it every frame. Where several lights
// have pages the blocks take turns between those that reach them.
//
// The pixel is two 16-bit halves, low byte first (see
// readVirtualShadowRequests). The first has 11 bits that name the map, 0 where
// nothing is needed, then the level in 3 and the point's place across the page
// in 2, so the filter's reach into the next page can be asked for too. The
// second has the page's coordinates in 7 bits each and the place along it in 2.
// A directional light's levels count as maps, and its coordinates are modulo
// the window's side.

precision highp float;

uniform sampler2D linear_depth;

in vec2 v_uv;

out vec4 frag_color;

#include <virtual_shadow_requests.glsl>

vec2 Bytes(highp float half_word) {
  highp float high = floor(half_word / 256.0);
  return vec2(half_word - high * 256.0, high);
}

vec4 Encode(VirtualShadowRequest request) {
  bool sun = VirtualShadowIsSun(request.map);
  float side = VirtualShadowLocalSide(request.level);
  highp vec2 at = sun
      ? request.position / VirtualShadowPageSize(request.level, info.grid.y)
      : request.position * side;
  highp vec2 page =
      sun ? floor(at) : clamp(floor(at), vec2(0.0), vec2(side - 1.0));
  highp vec2 cell = mod(page, kVirtualShadowPagesPerSide);
  highp vec2 inside = clamp(floor((at - page) * 4.0), vec2(0.0), vec2(3.0));
  highp float map = 16.0 + request.map;
  if (sun) {
    map = 1.0 + request.level;
    if (request.map > 0.5) {
      map += 1535.0 + 16.0 * (request.map - kVirtualShadowFirstSunMap);
    }
  } else if (VirtualShadowIsSmall(request.map)) {
    map = 512.0 + request.map - kVirtualShadowFirstSmallMap;
  }
  highp float level = sun ? 0.0 : request.level;
  return vec4(Bytes(map + (level + inside.x * 8.0) * 2048.0),
              Bytes(cell.x + cell.y * 128.0 + inside.y * 16384.0)) / 255.0;
}

void main() {
  vec2 uv = v_uv + info.projection.zw;
  float depth = textureLod(linear_depth, uv, 0.0).r;
  // Where a translucent surface covers an opaque one, they take turns.
  float translucent = RequestTranslucentDepth(v_uv, depth);
  vec2 turn = floor(gl_FragCoord.xy) + info.blocks.z;
  if (RequestIsVisible(translucent) &&
      (!RequestIsVisible(depth) || mod(turn.x + turn.y, 2.0) > 0.5)) {
    depth = translucent;
  }
  vec3 view = RequestViewPosition(uv, depth);
  vec3 world = (info.view_to_world * vec4(view, 1.0)).xyz;
  float pixel_width = VirtualShadowPixelWidth(info.pixel, info.eye, depth);

  // Keeps each request with the chance of one over those so far, so that every
  // one is as likely.
  VirtualShadowRequest chosen = RequestSun(0, view);
  float wanted = chosen.wanted ? 1.0 : 0.0;
  float random = fract(
      52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * info.blocks.z,
                             vec2(0.06711056, 0.00583715))));
  int lights = int(info.lights.x + 0.5);
  for (int i = 1; i < kVirtualShadowMaxSuns + lights; i++) {
    VirtualShadowRequest request;
    if (i < kVirtualShadowMaxSuns) {
      request = RequestSun(i, view);
    } else {
      request = RequestLight(i - kVirtualShadowMaxSuns, world, pixel_width);
    }
    if (request.wanted) {
      wanted += 1.0;
      random = fract(random + 0.61803399);
      if (random * wanted < 1.0) chosen = request;
    }
  }
  frag_color = RequestIsVisible(depth) && wanted > 0.5 ? Encode(chosen)
                                                       : vec4(0.0);
}
