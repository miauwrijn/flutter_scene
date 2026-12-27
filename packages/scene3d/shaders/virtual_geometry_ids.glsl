// What a pixel sees, in 32 bits: the list in the high bits, then the entry in
// that list, and for a cluster the triangle or brick in it in the low 7 bits.
const uint kIdNone = 0xFFFFFFFFu;
const uint kIdBrick = 0x20000000u;
const uint kIdHardware = 0x80000000u;
const uint kIdBig = 0xC0000000u;

int IdWord(int pixel) {
  return DepthWord(int(view.target.x) * int(view.target.y) + pixel);
}
