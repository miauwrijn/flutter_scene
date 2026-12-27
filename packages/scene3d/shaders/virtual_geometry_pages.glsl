// The views of kernels that draw pages of a shadow map instead of the screen.
// It takes the place of the view's own tests in virtual_geometry_common.glsl,
// which includes it when VIRTUAL_GEOMETRY_PAGES is defined.

// For each page 12 texels: the columns of its matrix, six planes, (the light's
// position, or the direction to it, and the texels one unit covers, at distance
// 1 from a light with a position), (1 for a light with only a direction, the
// faces that cast, the light channels, the casters).
layout(binding = 11) readonly buffer ShadowPages { vec4 t[]; } pages;

const int kPageTexels = 12;
const int kPageSize = 128;
// The pages in a row of the texture they are copied to.
const int kPagesAcross = 16;

// Which triangles a caster is drawn with.
const int kFacesBoth = 0;
const int kFacesFront = 1;
const int kFacesBack = 2;

int current_page = 0;
int current_faces = kFacesBoth;

vec4 PageLight() { return pages.t[current_page * kPageTexels + 10]; }
vec4 PageRule() { return pages.t[current_page * kPageTexels + 11]; }

// What a drawable keeps of its page.
float PageTag() { return float(current_page * 4 + current_faces); }
void SetPage(float tag) {
  int t = int(tag + 0.5);
  current_page = t >> 2;
  current_faces = t & 3;
}

vec4 PageClip(vec3 p) {
  int o = current_page * kPageTexels;
  return pages.t[o] * p.x + pages.t[o + 1] * p.y + pages.t[o + 2] * p.z +
         pages.t[o + 3];
}

// Toward the light, not normalized.
vec3 ToEye(vec3 p) {
  vec4 light = PageLight();
  return PageRule().x > 0.5 ? light.xyz : light.xyz - p;
}

float PixelsAt(vec3 p) {
  float scale = PageLight().w;
  return PageRule().x > 0.5 ? scale : scale / max(length(ToEye(p)), 1e-6);
}

float Projected(float error, vec4 s) {
  if (error <= 0.0) return 0.0;
  float scale = PageLight().w;
  if (PageRule().x > 0.5) return error * scale;
  return error * scale / max(length(ToEye(s.xyz)) - s.w, view.rule.y);
}

bool Outside(vec4 s) {
  // Without a return in the loop, which the WGSL translator cannot place.
  float nearest = 1e30;
  for (int k = 0; k < 6; k++) {
    vec4 p = pages.t[current_page * kPageTexels + 4 + k];
    nearest = min(nearest, dot(p.xyz, s.xyz) + p.w);
  }
  return nearest < -s.w;
}

bool FacesAway(vec4 s, vec3 axis, float sine) {
  if (current_faces != kFacesFront) return false;
  vec3 v = -ToEye(s.xyz);
  if (PageRule().x > 0.5) return dot(v, axis) >= sine * length(v);
  return dot(v, axis) - s.w >= sine * (length(v) + s.w);
}
