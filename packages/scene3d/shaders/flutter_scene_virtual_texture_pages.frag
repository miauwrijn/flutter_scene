// Writes a page table entry: the page's column and row in the pool, and its
// level.
precision highp float;

in highp vec2 v_position; // pool slot, level

out vec4 frag_color;

void main() {
  float slot = floor(v_position.x + 0.5);
  float row = floor(slot / 256.0);
  frag_color =
      vec4(slot - row * 256.0, row, floor(v_position.y + 0.5), 255.0) / 255.0;
}
