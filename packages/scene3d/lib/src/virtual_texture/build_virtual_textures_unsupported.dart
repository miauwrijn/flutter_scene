import 'virtual_texture_input.dart';

export 'virtual_texture_encoder.dart' show encodeVirtualTexture;
export 'virtual_texture_input.dart' show VirtualTextureInput;

/// Unavailable on the web: build hooks run on the native VM.
void buildVirtualTextures({
  required Object buildInput,
  required Object buildOutput,
  required List<VirtualTextureInput> textures,
}) => throw UnsupportedError(
  'buildVirtualTextures runs in a build hook, not on the web.',
);
