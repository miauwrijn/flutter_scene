// A pyramid of the farthest depth under each texel, built by
// flutter_scene_virtual_geometry_depth_pyramid.comp. The first level has a
// texel for 8 by 8 pixels.
//
// It lies at the start of the Screen buffer. Declare that as screen first.

uniform ClusterOcclusion {
  // The view the depth was drawn with.
  mat4 view_projection;
  // x 1 when the pyramid is valid, yz the first level's size, w how much to
  // grow a sphere by.
  vec4 info;
  // x the levels, yz the target's size.
  vec4 shape;
}
occlusion;

// Whether a sphere lies wholly behind the drawn depth, by the level where it
// spans at most [most] texels more than one. A finer level sees past fewer of
// the gaps around it, and takes more reads.
bool OccludedWithin(vec4 s, float most) {
  if (occlusion.info.x < 0.5) return false;
  mat4 m = occlusion.view_projection;
  vec4 c = m * vec4(s.xyz, 1.0);
  float radius = s.w + occlusion.info.w;
  float nearest = c.w - radius;
  if (nearest <= 0.2) return false;
  vec2 scale = vec2(length(vec3(m[0][0], m[1][0], m[2][0])),
                    length(vec3(m[0][1], m[1][1], m[2][1])));
  vec2 full = occlusion.shape.yz;
  vec2 ndc = c.xy / c.w;
  vec2 at = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * full;
  // A sphere projects wider away from the center of the view.
  vec2 reach = sqrt(scale * scale + ndc * ndc) * radius / nearest * 0.5 * full;
  vec2 lo = floor((at - reach) / 8.0), hi = floor((at + reach) / 8.0);
  ivec2 size = ivec2(occlusion.info.yz);
  if (lo.x < 0.0 || lo.y < 0.0 || hi.x >= float(size.x) ||
      hi.y >= float(size.y)) {
    return false;
  }
  int levels = int(occlusion.shape.x + 0.5);
  int first = 0;
  float span = max(hi.x - lo.x, hi.y - lo.y);
  for (int l = 0; span > most; l++) {
    if (l + 1 >= levels) return false;
    first += size.x * size.y;
    size = max((size + 1) / 2, ivec2(1));
    lo = floor(lo * 0.5);
    hi = floor(hi * 0.5);
    span = max(hi.x - lo.x, hi.y - lo.y);
  }
  float farthest = 0.0;
  for (int y = int(lo.y); y <= int(hi.y); y++) {
    for (int x = int(lo.x); x <= int(hi.x); x++) {
      uint bits = screen.d[first + y * size.x + x];
      // An empty pixel hides nothing. Its bits are a NaN, so test them first.
      if (bits == 0xFFFFFFFFu) return false;
      farthest = max(farthest, uintBitsToFloat(bits));
    }
  }
  return nearest > farthest;
}

bool Occluded(vec4 s) { return OccludedWithin(s, 1.0); }
