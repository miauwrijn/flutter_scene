// Vertex shader that copies pages from the target their group was drawn in to
// their slots, all of them in one draw.
in vec2 position;
in vec2 source;

out vec2 v_uv;

void main() {
  v_uv = source;
  gl_Position = vec4(position, 0.0, 1.0);
}
