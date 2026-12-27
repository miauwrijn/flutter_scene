import 'dart:typed_data';

import 'package:scene_core/src/base/assets.dart';
import 'package:scene_core/src/generated_assets/generated_asset_lookup.dart';
import 'package:scene_core/src/generated_assets/generated_assets.dart';

import 'package:scene3d/src/virtual_geometry/virtual_geometry.dart';

/// Opens a mesh the `buildVirtualGeometry` build hook split into pages, by the
/// name it was given there.
///
/// Its finer pages load from [bundle] (the app's assets by default) as views come
/// close enough to need them. Pass [package] when several packages have one by
/// this name. [mask] cuts the surface out, for a material with an alpha mask.
/// {@category Assets and loading}
Future<VirtualGeometry> loadVirtualGeometry(
  String name, {
  String? package,
  AssetSource? bundle,
  VirtualGeometryMask? mask,
}) async {
  final prefix = '$name#';
  final packages = <String>{};
  final keys = <String, String>{};
  for (final (:key, :entry) in (await loadGeneratedAssetIndex(
    bundle,
  )).entriesOf(GeneratedAssetFamily.virtualGeometry)) {
    if (!entry.id.startsWith(prefix)) continue;
    if (package != null && entry.owner != package) continue;
    packages.add(entry.owner);
    keys.putIfAbsent(entry.id.substring(prefix.length), () => key);
  }
  if (packages.isEmpty) {
    throw StateError(
      'No virtual geometry named "$name" was found. Make sure '
      'buildVirtualGeometry lists it. '
      '${generatedAssetFixHint('virtual geometry')}',
    );
  }
  if (packages.length > 1) {
    throw StateError(
      'Multiple virtual geometries named "$name" were found in packages: '
      '${packages.join(', ')}. Pass package to disambiguate.',
    );
  }
  final assets = bundle ?? defaultAssetSource;
  return VirtualGeometry.open((file) async {
    final key = keys[file];
    if (key == null) throw AssetNotFoundException('$name#$file');
    final data = await assets.load(key);
    return Uint8List.sublistView(data);
  }, mask: mask);
}
