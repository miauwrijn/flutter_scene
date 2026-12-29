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
// The triangles and voxel bricks that are too large for one lane.
const int kCountBig = 15;
// The hardware clusters drawn before the software ones.
const int kCountHardwareEarly = 16;
const int kCountTiles = 17;
// The pieces of displaced triangles, and those of the first occlusion pass.
const int kCountPieces = 18;
const int kCountPiecesFirst = 19;
// The large triangles whose depth was drawn before.
const int kCountBigDrawn = 20;
// The tiles whose depth was drawn before.
const int kCountTilesDrawn = 21;
// The branches of assemblies that the first occlusion pass held back.
const int kCountHeldBranches = 22;
// The large voxel bricks, and those whose depth was drawn before.
const int kCountBigBricks = 23;
const int kCountBigBricksDrawn = 24;
const int kCounterWords = 32;

// The buffer of what is held back: the drawable and the node of each held node of
// clusters, then the held branches, as jobs to walk from their node, and then the
// jobs of the frame. A job is an instance, an assembly, the bits of its page's
// tag, and the node to walk from. For shadow pages it only has the jobs.
const int kHeldNodeCapacity = 1 << 20;
const int kHeldBranchCapacity = 1 << 18;
const int kFirstHeldBranch = 2 * kHeldNodeCapacity;
#ifdef VIRTUAL_GEOMETRY_PAGES
const int kFirstJob = 0;
#else
const int kFirstJob = kFirstHeldBranch + 4 * kHeldBranchCapacity;
#endif

// What follows the counters in their buffer: the id of each large triangle or
// brick (virtual_geometry_ids.glsl), then for each of its tiles the entry it
// is of, the tile, and the tiles in a row, and then the material bits of the
// screen's tiles.
const int kBigCapacity = 1 << 20;
// Large triangles fill the list from its start, and large bricks from its end.
const int kBigHalf = kBigCapacity / 2;
const int kTileCapacity = 1 << 18;
const int kFirstBig = kCounterWords;
const int kFirstTile = kFirstBig + kBigCapacity;
const int kFirstTileBits = kFirstTile + 4 * kTileCapacity;
