// Draws the resolved surface cache, or a debug view of it, over the scene
// color.

uniform highp sampler2D surface_cache;

in vec2 v_uv;
out vec4 frag_color;

void main() {
  ivec2 texture_size = textureSize(surface_cache, 0);
  ivec2 size = ivec2(texture_size.x / 2, (texture_size.y - 2) / 2);
  ivec2 texel = clamp(ivec2(v_uv * vec2(size)), ivec2(0), size - 1);
  highp vec4 light = texelFetch(surface_cache, texel + ivec2(0, 2), 0);
  frag_color = vec4(light.a > 0.0 ? light.rgb : vec3(0.0), 1.0);
}
