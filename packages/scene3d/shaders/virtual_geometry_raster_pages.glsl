// The rasterizer of the kernels that draw pages of a shadow map.
// A triangle of clip space, nowhere before the near plane.
void RasterPageClip(vec4 p[3], vec2 uv[3], int mask) {
  vec2 s[3];
  vec3 z, iw;
  for (int c = 0; c < 3; c++) {
    vec3 ndc = p[c].xyz / p[c].w;
    s[c] = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * float(kPageSize);
    z[c] = ndc.z;
    iw[c] = 1.0 / p[c].w;
  }
  vec2 lo = max(ceil(min(s[0], min(s[1], s[2])) - 0.5), vec2(0.0));
  vec2 hi = min(floor(max(s[0], max(s[1], s[2])) - 0.5),
                vec2(float(kPageSize - 1)));
  float area = (s[1].x - s[0].x) * (s[2].y - s[0].y) -
               (s[1].y - s[0].y) * (s[2].x - s[0].x);
  if (hi.x < lo.x || hi.y < lo.y || abs(area) < 1e-12) return;
  float inv = 1.0 / area;
  vec3 dx =
      vec3(s[1].y - s[2].y, s[2].y - s[0].y, s[0].y - s[1].y) * inv;
  int corner = (current_page / kPagesAcross * kPageSize) * kPagesAcross *
                   kPageSize +
               current_page % kPagesAcross * kPageSize;
  for (float y = lo.y; y <= hi.y; y += 1.0) {
    float py = y + 0.5, first = lo.x, last = hi.x;
    SpanClip(s[0], s[1], s[2], py, inv, dx, 0.02, first, last);
    for (float x = first; x <= last; x += 1.0) {
      vec2 at = vec2(x + 0.5, py);
      vec3 b;
      b.x = ((s[1].x - at.x) * (s[2].y - at.y) -
             (s[1].y - at.y) * (s[2].x - at.x)) * inv;
      b.y = ((s[2].x - at.x) * (s[0].y - at.y) -
             (s[2].y - at.y) * (s[0].x - at.x)) * inv;
      b.z = 1.0 - b.x - b.y;
      if (min(b.x, min(b.y, b.z)) < 0.0) continue;
      // The empty page is at 1, so what lies past the far plane loses.
      uint bits = floatBitsToUint(max(dot(b, z), 0.0));
      int texel = corner + int(y) * kPagesAcross * kPageSize + int(x);
      if (bits >= screen.d[texel]) continue;
      if (mask >= 0) {
        vec3 w = b * iw;
        w /= w.x + w.y + w.z;
        if (!MaskBit(mask, w.x * uv[0] + w.y * uv[1] + w.z * uv[2])) continue;
      }
      atomicMin(screen.d[texel], bits);
    }
  }
}

// Draws a triangle between world positions into the current page.
void RasterPageTriangle(int drawable, int triangle, vec3 w[3], vec2 uv[3],
                        int mask) {
  vec4 p[3];
  for (int c = 0; c < 3; c++) {
    p[c] = PageClip(w[c]);
  }
  if (min(p[0].z, min(p[1].z, p[2].z)) > max(p[0].w, max(p[1].w, p[2].w))) {
    return;
  }
  if (current_faces != kFacesBoth && TriangleAt(triangle).code == 0) {
    int o = drawable * kDrawableTexels;
    float toward = dot(cross(w[1] - w[0], w[2] - w[0]), ToEye(w[0]));
    if (determinant(mat3(drawables.t[o].xyz, drawables.t[o + 1].xyz,
                         drawables.t[o + 2].xyz)) < 0.0) {
      toward = -toward;
    }
    if (current_faces == kFacesFront ? toward <= 0.0 : toward >= 0.0) return;
  }
  if (min(p[0].z, min(p[1].z, p[2].z)) >= 0.0) {
    RasterPageClip(p, uv, mask);
    return;
  }
  // Clipped at the near plane, which leaves up to four corners.
  vec4 clip[4];
  vec2 clip_uv[4];
  int n = 0;
  for (int c = 0; c < 3; c++) {
    int next = c == 2 ? 0 : c + 1;
    if (p[c].z >= 0.0 && n < 4) {
      clip[n] = p[c];
      clip_uv[n++] = uv[c];
    }
    if ((p[c].z >= 0.0) != (p[next].z >= 0.0) && n < 4) {
      float s = p[c].z / (p[c].z - p[next].z);
      clip[n] = mix(p[c], p[next], s);
      clip_uv[n++] = mix(uv[c], uv[next], s);
    }
  }
  for (int f = 1; f + 1 < n; f++) {
    p[0] = clip[0];
    p[1] = clip[f];
    p[2] = clip[f + 1];
    uv[0] = clip_uv[0];
    uv[1] = clip_uv[f];
    uv[2] = clip_uv[f + 1];
    RasterPageClip(p, uv, mask);
  }
}
