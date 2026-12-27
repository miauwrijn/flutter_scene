// The tables of every mesh, material and assembly, one after another in a
// single buffer. A stage may bind only eight storage buffers on WebGPU.
layout(binding = 0) readonly buffer Tables { vec4 t[]; } tables;

uniform GeometryTables {
  // Where each table starts, in texels, after the meshes at 0.
  // x clusters, y nodes, z items, w assemblies.
  uvec4 trees;
  // x placements, y materials, z masks, w the first word of the triangles,
  // which follow the vertices.
  uvec4 surfaces;
  // x the first word of the depth in the Screen buffer, y the first texel of
  // the last frame's instances, z the pages of the clusters, or 0 when no mesh
  // has any, w the first word of the joints, which follow the triangles.
  uvec4 frame;
}
table_info;

vec4 MeshTexel(int i) { return tables.t[i]; }
vec4 ClusterTexel(int i) { return tables.t[int(table_info.trees.x) + i]; }
vec4 NodeTexel(int i) { return tables.t[int(table_info.trees.y) + i]; }
vec4 ItemTexel(int i) { return tables.t[int(table_info.trees.z) + i]; }
vec4 AssemblyTexel(int i) { return tables.t[int(table_info.trees.w) + i]; }
vec4 PlacementTexel(int i) { return tables.t[int(table_info.surfaces.x) + i]; }
vec4 MaterialTexel(int i) { return tables.t[int(table_info.surfaces.y) + i]; }
vec4 MaskTexel(int i) { return tables.t[int(table_info.surfaces.z) + i]; }
// The page a cluster is in and the page of the finer clusters it stands for, or
// 0 for none.
uvec2 PagesOf(int cluster) {
  vec4 t = tables.t[int(table_info.frame.z) + (cluster >> 1)];
  return uvec2(((cluster & 1) == 0 ? t.xy : t.zw) + 0.5);
}
