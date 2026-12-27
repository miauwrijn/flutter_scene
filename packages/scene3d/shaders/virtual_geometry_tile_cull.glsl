// Places a grid of quads over the screen, one for each 32 pixel tile, and
// drops the tiles that hold none of the material. The mesh carries a quad's
// corner in `position` and its tile in `uv`. The material declares:
//
//   { type: sampler2d, name: geometry_tiles, stage: vertex },
//   { type: float, name: geometry_material },
//   { type: vec2, name: geometry_tile_size },   // of the screen
//   { type: vec3, name: geometry_screen_corner },   // its top left, in the world
//   { type: vec3, name: geometry_screen_right },
//   { type: vec3, name: geometry_screen_down },
#include <virtual_geometry_tile_bit.glsl>

void PlaceGeometryTile(inout VertexInputs vertex) {
  ivec2 tile = ivec2(vertex.uv + 0.5);
  vec4 bits = texelFetch(geometry_tiles, tile, 0);
  int bit = GeometryTileBit(int(material_params.geometry_material + 0.5));
  int lane = bit >> 4;
  float word = lane == 0 ? bits.x
             : lane == 1 ? bits.y
             : lane == 2 ? bits.z : bits.w;
  bool used = ((int(word + 0.5) >> (bit & 15)) & 1) != 0;
  vec2 corner = used ? vertex.position.xy : vec2(0.0);
  vec2 screen =
      min((vec2(tile) + corner) * material_params.geometry_tile_size, 1.0);
  vertex.uv = screen;
  vertex.world_position = material_params.geometry_screen_corner +
                          material_params.geometry_screen_right * screen.x +
                          material_params.geometry_screen_down * screen.y;
}
