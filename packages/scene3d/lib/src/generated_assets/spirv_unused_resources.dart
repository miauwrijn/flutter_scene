/// Removes the resources a shader declares but never uses from its SPIR-V,
/// before the WGSL translation.
///
/// Shaders that share a header often declare more than they read. The compiler
/// gives those no binding of their own, so in WGSL they would collide, and
/// count toward WebGPU's texture limit.
///
/// Binary layout per the SPIR-V specification, section 2.3 (Physical Layout
/// of a SPIR-V Module and Instruction).
library;

import 'dart:typed_data';

const int _opName = 5;
const int _opEntryPoint = 15;
const int _opFunction = 54;
const int _opVariable = 59;
const int _opDecorate = 71;

const int _decorationBinding = 33;

// Storage classes of samplers, uniform blocks, and storage buffers.
const Set<int> _resourceClasses = {0, 2, 12};

/// Returns [spirv] (little-endian words) without the resource variables that no
/// function mentions, or [spirv] itself when it has none.
Uint8List dropUnusedResources(Uint8List spirv) {
  if (spirv.length < 20 || spirv.length % 4 != 0) return spirv;
  final words = Uint32List.sublistView(
    spirv.offsetInBytes % 4 == 0 ? spirv : Uint8List.fromList(spirv),
  );
  if (words[0] != 0x07230203) return spirv;

  final unused = <int>{};
  var isInFunction = false;
  for (var i = 5; i < words.length;) {
    final count = words[i] >> 16;
    if (count == 0 || i + count > words.length) return spirv;
    final opcode = words[i] & 0xffff;
    isInFunction = isInFunction || opcode == _opFunction;
    if (isInFunction) {
      // Literals are not told apart from ids, which at worst keeps a variable.
      unused.removeAll(words.sublist(i + 1, i + count));
    } else if (opcode == _opVariable &&
        _resourceClasses.contains(words[i + 3])) {
      unused.add(words[i + 2]);
    }
    i += count;
  }
  if (unused.isEmpty) return spirv;

  final kept = <int>[...words.sublist(0, 5)];
  for (var i = 5; i < words.length;) {
    final count = words[i] >> 16;
    final instruction = words.sublist(i, i + count);
    i += count;
    switch (instruction[0] & 0xffff) {
      case _opName || _opDecorate when unused.contains(instruction[1]):
      case _opVariable when unused.contains(instruction[2]):
        break;
      case _opEntryPoint:
        // Execution model, function, the name, then the interface.
        var end = 3;
        while (!_endsString(instruction[end])) {
          end++;
        }
        final interface = [
          for (final id in instruction.skip(end + 1))
            if (!unused.contains(id)) id,
        ];
        kept
          ..add((end + 1 + interface.length) << 16 | _opEntryPoint)
          ..addAll(instruction.getRange(1, end + 1))
          ..addAll(interface);
      default:
        kept.addAll(instruction);
    }
  }
  return Uint32List.fromList(kept).buffer.asUint8List();
}

/// The binding numbers the resources of [spirv] have, or null when it is not a
/// SPIR-V module.
Set<int>? resourceBindings(Uint8List spirv) {
  if (spirv.length < 20 || spirv.length % 4 != 0) return null;
  final words = Uint32List.sublistView(
    spirv.offsetInBytes % 4 == 0 ? spirv : Uint8List.fromList(spirv),
  );
  if (words[0] != 0x07230203) return null;
  final bindings = <int>{};
  for (var i = 5; i < words.length; i += words[i] >> 16) {
    if (words[i] >> 16 == 0) break;
    if (words[i] & 0xffff == _opDecorate &&
        words[i + 2] == _decorationBinding) {
      bindings.add(words[i + 3]);
    }
  }
  return bindings;
}

// Whether a word of a string literal holds its terminating zero.
bool _endsString(int word) =>
    word & 0xff == 0 ||
    word & 0xff00 == 0 ||
    word & 0xff0000 == 0 ||
    word & 0xff000000 == 0;
