// Writes a page table entry: the page's column and row in the pool, its level,
// and how far it has faded in.
precision highp float;

in highp vec2 v_position; // pool slot, level + half the fade

out vec4 frag_color;

void main() {
  float slot = floor(v_position.x + 0.5);
  float row = floor(slot / 256.0);
  float level = floor(v_position.y + 0.001);
  frag_color = vec4(slot - row * 256.0, row, level,
                    clamp((v_position.y - level) * 2.0, 0.0, 1.0) * 255.0) /
               255.0;
}
