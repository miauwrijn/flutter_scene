// The words of the Counters buffer.
const int kCountDrawables = 0;
const int kCountAssemblyJobs = 1;
const int kCountSoftware = 2;
const int kCountHardware = 3;
const int kCountInstancesCulled = 4;
const int kCountPlacementsCulled = 5;
const int kCountClustersCulled = 6;
const int kCountDrawablesDropped = 7;
const int kCountSoftwareDropped = 8;
const int kCountHardwareDropped = 9;
const int kCountTriangles = 10;
const int kCountOccluded = 11;
const int kCountOccludedClusters = 12;
const int kCountOccludedNodes = 13;
// The software clusters of the first occlusion pass.
const int kCountSoftwareFirst = 14;
// The triangles of software clusters that are too large for one lane.
const int kCountBig = 15;
// The hardware clusters drawn before the software ones.
const int kCountHardwareEarly = 16;
const int kCountTiles = 17;
// The pieces of displaced triangles, and those of the first occlusion pass.
const int kCountPieces = 18;
const int kCountPiecesFirst = 19;
const int kCounterWords = 32;

// What follows the counters in their buffer: the drawable and the triangle of
// each large triangle, then for each of its tiles the entry it is of, with the
// high bit set for a large triangle, the triangle, the tile, and the tiles in a
// row, and then the material bits of the screen's tiles.
const int kBigCapacity = 1 << 20;
const int kTileCapacity = 1 << 18;
const int kFirstBig = kCounterWords;
const int kFirstTile = kFirstBig + 2 * kBigCapacity;
const int kFirstTileBits = kFirstTile + 4 * kTileCapacity;
