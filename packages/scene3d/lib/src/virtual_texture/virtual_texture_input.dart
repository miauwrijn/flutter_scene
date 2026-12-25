import '../texture/mipmap.dart';

/// An image for `buildVirtualTextures` to cut into pages.
class VirtualTextureInput {
  const VirtualTextureInput({
    required this.name,
    required this.layers,
    this.pageSize = 128,
    this.borderSize = 4,
    this.repeat = false,
  });

  /// What `loadVirtualTexture` finds it by.
  final String name;

  /// The images of one surface and what each holds, by path relative to the
  /// package root. They must be the same size, and are layers 0, 1, and so on in
  /// this order.
  final Map<String, TextureContent> layers;

  /// The texels a side of a page.
  final int pageSize;

  /// The texels around a page that filtering may reach into. Together with the
  /// page they must make a multiple of 4.
  final int borderSize;

  /// Whether the image tiles, so filtering at one edge reads the opposite one.
  /// Its sides must then divide evenly into every level.
  final bool repeat;
}
