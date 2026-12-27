// The movement of a SurfaceSway, for vertex shaders and compute shaders alike.

// How far a point has swayed. origin is where the surface is anchored.
//
// shape is (the most it moves, the height above the origin where it starts to
// move, the height over which that grows to the full amount, turbulence). wind
// is (direction in x and z, radians a second, radians a unit).
vec3 SurfaceSwayOffset(vec3 point, vec3 origin, vec4 shape, vec4 wind,
                       float time) {
  if (shape.x <= 0.0) return vec3(0.0);
  float height = clamp((point.y - origin.y - shape.y) / shape.z, 0.0, 1.0);
  float phase = time * wind.z - dot(point.xz, wind.xy) * wind.w;
  float gust = (sin(phase) + shape.w * sin(2.7 * phase + 1.3)) /
               (1.0 + shape.w);
  float amount = shape.x * height * height * (0.5 + 0.5 * gust);
  return vec3(wind.x * amount, 0.0, wind.y * amount);
}
