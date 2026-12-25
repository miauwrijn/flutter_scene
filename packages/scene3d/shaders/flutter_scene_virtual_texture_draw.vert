// The vertex stage of a VirtualTextureDraw: a mesh flattened onto one page.
uniform VirtualTextureDrawInfo {
  // The mesh to surface position and height.
  mat4 transform;
  // Surface position to clip space, scale then offset.
  vec4 page;
  vec4 tint;
}
draw_info;

in vec3 position;
in vec2 texture_coords;
in vec4 color;

out highp vec2 v_position;
out highp vec2 v_texture_coords;
out vec4 v_color;
out highp float v_height;

void main() {
  vec4 at = draw_info.transform * vec4(position, 1.0);
  v_position = at.xy;
  v_height = at.z;
  v_texture_coords = texture_coords;
  v_color = color * draw_info.tint;
  gl_Position = vec4(at.xy * draw_info.page.xy + draw_info.page.zw, 0.0, 1.0);
}
