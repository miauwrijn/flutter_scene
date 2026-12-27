#ifndef VIRTUAL_TEXTURE_GLSL_
#define VIRTUAL_TEXTURE_GLSL_

// Reads a RuntimeVirtualTexture in a material. Declare the parameters
// `RuntimeVirtualTexture.bind` fills (here with name: "ground"), then:
//
//   VirtualTexture ground = MakeVirtualTexture(
//       material_params.ground_area, material_params.ground_pool,
//       material_params.ground_sampling);
//   highp vec2 p = GetWorldPosition().xz;
//   VirtualTextureLookup at =
//       LookupVirtualTexture(ground, ground_pages, p, dFdx(p), dFdy(p));
//   vec4 albedo = SampleVirtualTexture(ground_albedo, at);
//
// `p` is any coordinate the texture was laid out in: world units on a plane,
// or a mesh's own texture coordinates. Where a surface stands steep on that
// plane, dFdx(p) and dFdy(p) come close to zero and ask for the finest pages.
// Pass the size of the pixel on the surface instead.
//
// A material that includes this file also gets a feedback variant, in which
// every lookup made with derivatives records the page its pixel wants. That is
// how the texture learns what to bake, so make the lookup in every material
// that reads it.

struct VirtualTexture {
  // The area's first corner, its side, and its finest pages a side.
  highp vec4 area;
  // Texels a side of a page, its border, and the atlas size in texels.
  highp vec4 pool;
  // Footprint scale (the LOD bias), 1 / max anisotropy, the coarsest level
  // (negative until there is something to read), and the texture's id.
  highp vec4 sampling;
};

// Where to read: the page found, the next coarser level, and how far to blend to
// that one.
struct VirtualTextureLookup {
  highp vec2 uv0;
  highp vec2 uv1;
  // The pixel's footprint in the atlas at each of them.
  highp vec4 gradient0;
  highp vec4 gradient1;
  float blend;
  // The level asked for, and the levels found, which are coarser while a page
  // is not in yet.
  highp float wanted_level;
  highp float level;
};

VirtualTexture MakeVirtualTexture(highp vec4 area, highp vec4 pool,
                                  highp vec4 sampling) {
  return VirtualTexture(area, pool, sampling);
}

// Whether there is anything to read yet. Sampling before this gives undefined
// colors, so a material falls back to a plain one.
bool VirtualTextureReady(VirtualTexture source) {
  return source.sampling.z >= 0.0;
}

#ifdef FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK
uniform VirtualTextureFeedbackInfo {
  // How many screen pixels a feedback pixel spans, and a number that changes
  // every frame.
  highp vec4 feedback;
}
virtual_texture_feedback_info;

highp vec4 virtual_texture_request = vec4(0.0);
highp float virtual_texture_request_count = 0.0;

// Records one page: the texture's id, ten bits of x and y, four of level. A
// pixel has room for one, so with several textures each is kept in turn with
// equal chance.
void RequestVirtualTexturePage(VirtualTexture source, highp vec2 at,
                               highp float level) {
  // Before the coarsest page is in, the level to ask for is not known.
  if (source.sampling.z < 0.0) return;
  virtual_texture_request_count += 1.0;
  highp float noise =
      fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)) +
                virtual_texture_feedback_info.feedback.y +
                virtual_texture_request_count * 4.137) *
            43758.5453);
  if (noise * virtual_texture_request_count > 1.0) return;
  highp float pages =
      max(floor(source.area.w / exp2(level) + 0.5), 1.0);
  highp vec2 page = min(floor(at * pages), vec2(pages - 1.0));
  highp vec2 high = floor(page / 256.0);
  virtual_texture_request =
      vec4(source.sampling.w, page - high * 256.0,
           high.x + high.y * 4.0 + level * 16.0) / 255.0;
}
#endif

// Finds the page for `at` (0 to 1 over the area) at `level`, or the nearest
// coarser one that is in. Returns its atlas position in texels, the level
// found, and how far that page has faded in.
highp vec4 VirtualTextureFind(VirtualTexture source, sampler2D pages,
                              highp vec2 at, highp float level) {
  // The levels sit in one texture: the finest at the left, the rest in a
  // column beside it.
  highp float finest = source.area.w;
  highp float side = max(floor(finest / exp2(level) + 0.5), 1.0);
  highp vec2 corner =
      level < 0.5 ? vec2(0.0) : vec2(finest, finest - 2.0 * side);
  highp vec2 cell = min(floor(at * side), vec2(side - 1.0));
  highp vec4 texel = texelFetch(pages, ivec2(corner + cell), 0);
  highp vec4 entry = floor(texel * 255.0 + 0.5);
  highp float found = entry.z;
  highp float found_side = max(floor(finest / exp2(found) + 0.5), 1.0);
  highp vec2 in_page =
      at * found_side - min(floor(at * found_side), vec2(found_side - 1.0));
  highp float page_size = source.pool.x;
  highp float border = source.pool.y;
  return vec4(entry.xy * (page_size + 2.0 * border) + border +
                  in_page * page_size,
              found, texel.w);
}

// The footprint in texels of `level`, cut off where filtering would leave the
// page's border.
highp vec4 VirtualTextureGradient(VirtualTexture source, highp float level,
                                  highp vec2 dx, highp vec2 dy) {
  highp float texels = source.area.w * source.pool.x / exp2(level);
  highp vec2 x = dx * texels;
  highp vec2 y = dy * texels;
  highp float reach = 2.0 * source.pool.y - 1.0;
  x *= min(1.0, reach / max(length(x), 1e-6));
  y *= min(1.0, reach / max(length(y), 1e-6));
  return vec4(x / source.pool.zw, y / source.pool.zw);
}

VirtualTextureLookup VirtualTextureLookupLevel(VirtualTexture source,
                                               sampler2D pages, highp vec2 at,
                                               highp float level,
                                               highp vec2 dx, highp vec2 dy) {
  highp float last = max(source.sampling.z, 0.0);
  highp float wanted = clamp(level, 0.0, last);
  highp float level0 = floor(wanted);
  highp vec4 found0 = VirtualTextureFind(source, pages, at, level0);
  // The level over the one found, since that is what a page fades in from. A
  // page shows only once its parent is all the way in, so two are enough.
  highp vec4 found1 =
      VirtualTextureFind(source, pages, at, min(found0.z + 1.0, last));
  VirtualTextureLookup result;
  result.uv0 = found0.xy / source.pool.zw;
  result.uv1 = found1.xy / source.pool.zw;
  result.gradient0 = VirtualTextureGradient(source, found0.z, dx, dy);
  result.gradient1 = VirtualTextureGradient(source, found1.z, dx, dy);
  highp float blend = 1.0 - found0.w * (1.0 - max(wanted - found0.z, 0.0));
  result.blend = float(blend);
  result.wanted_level = wanted;
  result.level = mix(found0.z, found1.z, blend);
  return result;
}

// Looks up `p` for a pixel whose footprint is `dx` by `dy`, and in the
// feedback variant asks for its page. The level follows the footprint's short
// side, or its long side where it is stretched past the max anisotropy. Take
// the derivatives outside any branch.
VirtualTextureLookup LookupVirtualTexture(VirtualTexture source,
                                          sampler2D pages, highp vec2 p,
                                          highp vec2 dx, highp vec2 dy) {
  highp float extent = max(source.area.z, 1e-9);
  highp vec2 at = clamp((p - source.area.xy) / extent, vec2(0.0), vec2(1.0));
  dx /= extent;
  dy /= extent;
#ifdef FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK
  dx /= virtual_texture_feedback_info.feedback.x;
  dy /= virtual_texture_feedback_info.feedback.x;
#endif
  highp float width = length(dx);
  highp float height = length(dy);
  highp float footprint =
      max(min(width, height), max(width, height) * source.sampling.y);
  highp float level =
      log2(max(footprint * source.area.w * source.pool.x * source.sampling.x,
               1e-9));
#ifdef FLUTTER_SCENE_VIRTUAL_TEXTURE_FEEDBACK
  // The coarser level of the blend is this page's parent, which is always
  // baked along with it.
  RequestVirtualTexturePage(
      source, at, floor(clamp(level, 0.0, max(source.sampling.z, 0.0))));
#endif
  return VirtualTextureLookupLevel(source, pages, at, level, dx, dy);
}

// Looks up `p` for texels of `texel_size`, in the units of `p`. For the vertex
// stage, which has no derivatives. It asks for no pages.
VirtualTextureLookup LookupVirtualTextureTexel(VirtualTexture source,
                                               sampler2D pages, highp vec2 p,
                                               highp float texel_size) {
  highp float extent = max(source.area.z, 1e-9);
  highp vec2 at = clamp((p - source.area.xy) / extent, vec2(0.0), vec2(1.0));
  highp float level =
      log2(max(texel_size / extent * source.area.w * source.pool.x, 1e-9));
  return VirtualTextureLookupLevel(source, pages, at, level, vec2(0.0),
                                   vec2(0.0));
}

// Reads one layer, blended between the two levels. Two fetches.
vec4 SampleVirtualTexture(sampler2D layer, VirtualTextureLookup at) {
  return mix(textureGrad(layer, at.uv0, at.gradient0.xy, at.gradient0.zw),
             textureGrad(layer, at.uv1, at.gradient1.xy, at.gradient1.zw),
             at.blend);
}

// The same without the footprint, for a LookupVirtualTextureTexel.
vec4 SampleVirtualTextureLod(sampler2D layer, VirtualTextureLookup at) {
  return mix(textureLod(layer, at.uv0, 0.0), textureLod(layer, at.uv1, 0.0),
             at.blend);
}

// Reads one layer without blending, for values such as material indices. One
// fetch.
vec4 SampleVirtualTextureNearest(sampler2D layer, VirtualTextureLookup at) {
  return textureLod(layer, at.uv0, 0.0);
}

// A debug color for the level being read, red for the finest.
vec3 VirtualTextureLevelColor(VirtualTextureLookup at) {
  highp float hue = at.level * 0.11;
  return clamp(abs(fract(hue + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) -
                   1.0,
               0.0, 1.0);
}

// A debug color for what is still missing: green where the level the pixel
// wants is in, toward red the coarser its stand-in.
vec3 VirtualTextureResidencyColor(VirtualTextureLookup at) {
  return mix(vec3(0.1, 0.8, 0.2), vec3(0.9, 0.1, 0.1),
             clamp((at.level - at.wanted_level) * 0.34, 0.0, 1.0));
}

#endif  // VIRTUAL_TEXTURE_GLSL_
