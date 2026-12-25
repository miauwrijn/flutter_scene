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

// How much of those coordinates one texel covers. Detail finer than this
// aliases, so pick mips by it:
// `textureLod(map, p / tiling, VirtualTextureLod(tiling, map_size))`.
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
