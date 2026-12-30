// Planar depth in two half floats, a coarse one and what it leaves out, which
// together hold about 22 bits. The scale takes the coarse one to a million
// units.

#ifndef DEPTH_SPLIT_GLSL_
#define DEPTH_SPLIT_GLSL_

const highp float kDepthSplitScale = 1.0 / 16.0;

vec2 SplitDepth(highp float depth) {
  highp float scaled = clamp(depth * kDepthSplitScale, -65000.0, 65000.0);
  highp float coarse = unpackHalf2x16(packHalf2x16(vec2(scaled, 0.0))).x;
  return vec2(coarse, scaled - coarse);
}

highp float JoinDepth(highp vec2 split) {
  return (split.x + split.y) / kDepthSplitScale;
}

#endif  // DEPTH_SPLIT_GLSL_
