// Writes one word of the page marks as the four bytes of a pixel, lowest first.

precision highp float;

in float v_column;
flat in uvec4 v_words_a;
flat in uvec4 v_words_b;
flat in uvec4 v_words_c;
flat in uvec4 v_words_d;
flat in uvec4 v_words_e;
flat in uvec4 v_words_f;
flat in uvec4 v_words_g;
flat in uvec4 v_words_h;

out vec4 frag_color;

void main() {
  int column = clamp(int(v_column), 0, 31);
  int group = column / 4;
  uvec4 words = v_words_a;
  if (group == 1) words = v_words_b;
  if (group == 2) words = v_words_c;
  if (group == 3) words = v_words_d;
  if (group == 4) words = v_words_e;
  if (group == 5) words = v_words_f;
  if (group == 6) words = v_words_g;
  if (group == 7) words = v_words_h;
  int place = column - group * 4;
  uint word = place == 0 ? words.x
      : place == 1       ? words.y
      : place == 2       ? words.z
                         : words.w;
  frag_color = vec4(float(word & 255u), float((word >> 8u) & 255u),
                    float((word >> 16u) & 255u), float(word >> 24u)) / 255.0;
}
