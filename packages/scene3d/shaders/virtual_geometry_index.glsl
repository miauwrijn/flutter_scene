// A vertex or triangle index stored in the bits of a float, as
// VirtualGeometryTables.packIndex packs it. A float counts exactly only up to
// 2^24, its bits go further. The offset keeps the exponent above zero, so no
// GPU flushes a small index to zero as a denormal.
int UnpackIndex(float f) { return int(floatBitsToUint(f) - 0x00800000u); }
float PackIndex(int i) { return uintBitsToFloat(uint(i) + 0x00800000u); }
