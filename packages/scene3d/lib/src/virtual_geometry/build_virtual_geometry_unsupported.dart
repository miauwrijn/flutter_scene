import 'virtual_geometry_input.dart';

export 'foliage_options.dart' show FoliageOptions;
export 'virtual_geometry_input.dart' show VirtualGeometryInput;

/// Unavailable on the web: build hooks run on the native VM.
void buildVirtualGeometry({
  required Object buildInput,
  required Object buildOutput,
  required List<VirtualGeometryInput> meshes,
}) => throw UnsupportedError(
  'buildVirtualGeometry runs in a build hook, not on the web.',
);
