// The vertex stage of a RuntimeVirtualTexture bake: one quad per page. Each
// corner carries its position on the surface, so a fragment's center lands on
// its texel's center.
in vec4 position; // clip-space xy, surface position

out highp vec2 v_position;

void main() {
  v_position = position.zw;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
