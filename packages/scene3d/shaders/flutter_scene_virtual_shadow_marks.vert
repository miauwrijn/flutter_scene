// Draws a buffer of page marks into a texture, for a device that reads back
// textures but not buffers. Each instance is 32 words of the buffer, bound as a
// vertex stream, and covers as many pixels of a row.

in vec2 corner;
in vec4 i_place;
in uvec4 i_words_a;
in uvec4 i_words_b;
in uvec4 i_words_c;
in uvec4 i_words_d;
in uvec4 i_words_e;
in uvec4 i_words_f;
in uvec4 i_words_g;
in uvec4 i_words_h;

out float v_column;
flat out uvec4 v_words_a;
flat out uvec4 v_words_b;
flat out uvec4 v_words_c;
flat out uvec4 v_words_d;
flat out uvec4 v_words_e;
flat out uvec4 v_words_f;
flat out uvec4 v_words_g;
flat out uvec4 v_words_h;

void main() {
  // i_place is the instance's corner and size in clip space.
  gl_Position = vec4(i_place.xy + corner * i_place.zw, 0.0, 1.0);
  v_column = corner.x * 32.0;
  v_words_a = i_words_a;
  v_words_b = i_words_b;
  v_words_c = i_words_c;
  v_words_d = i_words_d;
  v_words_e = i_words_e;
  v_words_f = i_words_f;
  v_words_g = i_words_g;
  v_words_h = i_words_h;
}
