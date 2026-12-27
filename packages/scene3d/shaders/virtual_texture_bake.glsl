#ifndef VIRTUAL_TEXTURE_BAKE_GLSL_
#define VIRTUAL_TEXTURE_BAKE_GLSL_

// What a shader that bakes a RuntimeVirtualTexture is given. The bake shader
// runs once per texel and layer and writes that texel of the surface:
//
//   #include <virtual_texture_bake.glsl>
//   out vec4 frag_color;
//   void main() {
//     vec2 p = VirtualTexturePosition();
//     frag_color = VirtualTextureLayer() == 0 ? Albedo(p) : Normal(p);
//   }
//
// The shader of a VirtualTextureDraw defines FLUTTER_SCENE_VIRTUAL_TEXTURE_DRAW
// before the include to read its mesh too, and writes premultiplied alpha.

uniform VirtualTextureBakeInfo {
  highp vec4 target; // texel size, layer, level, unused
}
virtual_texture_bake_info;

in highp vec2 v_position;

// Where this texel lies, in the coordinates materials look the texture up
// with.
highp vec2 VirtualTexturePosition() { return v_position; }

// How much of those coordinates one texel covers. Every level is baked on its
// own and blended with the next, so each has to look like the finer one from
// farther away. Read textures at the mip that matches:
// `textureLod(map, p / tiling, VirtualTextureLod(tiling, map_size))`. Fade
// procedural detail with VirtualTextureDetail, never cut it off at a size.
highp float VirtualTextureTexelSize() {
  return virtual_texture_bake_info.target.x;
}

// The layer being written, as `RuntimeVirtualTexture.bind` numbers them.
int VirtualTextureLayer() {
  return int(virtual_texture_bake_info.target.y + 0.5);
}

// The mip of a texture `size` texels wide repeating every `tiling` units whose
// texels match this level's.
float VirtualTextureLod(highp float tiling, float size) {
  return max(log2(VirtualTextureTexelSize() * size / max(tiling, 1e-6)), 0.0);
}

// How much of a pattern that repeats about every `size` units is left once it
// is averaged over a texel: 1 where texels are fine, falling smoothly to 0 where
// one covers the whole pattern. Mix from the pattern's average by it:
// `mix(average, pattern, VirtualTextureDetail(size))`. For noise that averages
// to 0, scale each octave by it.
float VirtualTextureDetail(highp float size) {
  highp float covered = 3.14159265 *
                        clamp(VirtualTextureTexelSize() / max(size, 1e-6),
                              0.001, 1.0);
  return max(float(sin(covered) / covered), 0.0);
}

#ifdef FLUTTER_SCENE_VIRTUAL_TEXTURE_DRAW
in highp vec2 v_texture_coords;
in vec4 v_color;
in highp float v_height;

// The mesh's texture coordinates.
highp vec2 VirtualTextureDrawUv() { return v_texture_coords; }

// The mesh's vertex color times the draw's tint, straight alpha.
vec4 VirtualTextureDrawColor() { return v_color; }

// How far the mesh is above the surface it is drawn onto.
highp float VirtualTextureDrawHeight() { return v_height; }
#endif

#endif  // VIRTUAL_TEXTURE_BAKE_GLSL_
