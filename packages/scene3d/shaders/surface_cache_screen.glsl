// The reduced screen on which the cache is read. Requires surface_cache.glsl
// and view_projection.glsl.

// The first prepass pixel of the block a reduced pixel covers.
ivec2 BlockOrigin(ivec2 pixel) {
  return ivec2(vec2(pixel) / cache_info.screen.xy * cache_info.depth.xy);
}

ivec2 BlockSize(ivec2 pixel) {
  return clamp(BlockOrigin(pixel + 1) - BlockOrigin(pixel), ivec2(1),
               ivec2(4));
}

// The prepass pixel at the center of the block.
ivec2 SourcePixel(ivec2 pixel) {
  return min(BlockOrigin(pixel) + BlockSize(pixel) / 2,
             ivec2(cache_info.depth.xy) - 1);
}

vec3 ViewPositionOf(ivec2 source, float depth) {
  return ViewPositionFromUv((vec2(source) + 0.5) / cache_info.depth.xy, depth,
                            vec2(cache_info.camera_right.w,
                                 cache_info.camera_up.w),
                            cache_info.projection_offset.xyz);
}

vec3 ViewToWorldDirection(vec3 v) {
  return cache_info.camera_right.xyz * v.x + cache_info.camera_up.xyz * v.y +
         cache_info.camera_forward.xyz * v.z;
}

vec3 ViewToWorld(vec3 v) {
  return cache_info.camera_position.xyz + ViewToWorldDirection(v);
}

// The view-space shading normal of a prepass texel.
vec3 PrepassNormal(vec4 texel) { return ProbeOctDecode(texel.gb * 0.5 + 0.5); }

// The view-space triangle normal of a prepass texel (see
// depth_normal_pack.glsl). It selects the patch, as the triangle normal does
// for ray hits.
vec3 PrepassFlatNormal(vec4 texel) {
  vec2 packed = floor(texel.gb * 8388608.0 + 0.5);
  vec2 low = packed - floor((packed + 128.0) / 256.0) * 256.0;
  return low == vec2(0.0) ? PrepassNormal(texel)
                          : ProbeOctDecode(low / 127.0 * 0.5 + 0.5);
}

bool IsBackground(float depth) {
  return depth <= 0.0 || depth >= cache_info.depth.z * 0.999;
}

// A reduced pixel, packed into two uvec4: the linear harmonics of each channel
// in half floats, the view-space normal (16 bits per axis), and the view depth,
// negative without cached light. The low four bits of the depth hold the offset
// in the block.
struct ScreenLight {
  vec4 red;
  vec4 green;
  vec4 blue;
  vec3 normal;
  float depth;
  ivec2 offset;
};

uvec2 PackHalves(vec4 v) {
  v = clamp(v, vec4(-65504.0), vec4(65504.0));
  return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}

vec4 UnpackHalves(uvec2 words) {
  return vec4(unpackHalf2x16(words.x), unpackHalf2x16(words.y));
}

void PackScreenLight(ScreenLight light, out uvec4 low, out uvec4 high) {
  low = uvec4(PackHalves(light.red), PackHalves(light.green));
  uvec2 oct = uvec2(
      floor(clamp(ProbeOctEncode(light.normal), 0.0, 1.0) * 65535.0 + 0.5));
  uint depth = (floatBitsToUint(light.depth) & ~15u) | uint(light.offset.x) |
               (uint(light.offset.y) << 2u);
  high = uvec4(PackHalves(light.blue), oct.x | (oct.y << 16u), depth);
}

ScreenLight UnpackScreenLight(uvec4 low, uvec4 high) {
  ScreenLight light;
  light.red = UnpackHalves(low.xy);
  light.green = UnpackHalves(low.zw);
  light.blue = UnpackHalves(high.xy);
  light.normal = ProbeOctDecode(
      vec2(float(high.z & 65535u), float(high.z >> 16u)) / 65535.0);
  light.depth = uintBitsToFloat(high.w & ~15u);
  light.offset = ivec2(int(high.w & 3u), int((high.w >> 2u) & 3u));
  return light;
}

// The prepass pixel the light was read for.
ivec2 LightSource(ivec2 pixel, ScreenLight light) {
  return min(BlockOrigin(pixel) + light.offset, ivec2(cache_info.depth.xy) - 1);
}
