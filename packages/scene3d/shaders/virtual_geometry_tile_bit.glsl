// The bit of a screen tile's 64 that stands for a material. Two materials on
// one bit only cost each other some shading.
#ifndef VIRTUAL_GEOMETRY_TILE_BIT_GLSL
#define VIRTUAL_GEOMETRY_TILE_BIT_GLSL
int GeometryTileBit(int material) {
  return int((uint(material) * 2654435761u) >> 26u);
}
#endif
