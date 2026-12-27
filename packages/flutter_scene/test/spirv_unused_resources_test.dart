// ignore_for_file: implementation_imports
@TestOn('vm')
library;

import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/generated_assets/spirv_unused_resources.dart';

const int _opName = 5;
const int _opEntryPoint = 15;
const int _opFunction = 54;
const int _opVariable = 59;
const int _opLoad = 61;
const int _opDecorate = 71;
const int _uniformConstant = 0;
const int _input = 1;
const int _binding = 33;

// "main" and its terminator.
const List<int> _main = [0x6e69616d, 0];

List<int> _op(int opcode, List<int> operands) => [
  (operands.length + 1) << 16 | opcode,
  ...operands,
];

/// A fragment shader with the samplers [declared], whose only function loads
/// those that are [used].
Uint8List _module({required List<int> declared, required List<int> used}) =>
    Uint32List.fromList([
      0x07230203,
      0x00010000,
      0,
      100,
      0,
      ..._op(_opEntryPoint, [4, 1, ..._main, 50, ...declared]),
      for (final id in declared) ..._op(_opName, [id, 0x61]),
      for (final id in declared) ..._op(_opDecorate, [id, _binding, id]),
      ..._op(_opVariable, [2, 50, _input]),
      for (final id in declared) ..._op(_opVariable, [2, id, _uniformConstant]),
      ..._op(_opFunction, [3, 1, 0, 4]),
      for (final id in used) ..._op(_opLoad, [5, id + 20, id]),
    ]).buffer.asUint8List();

void main() {
  test('drops the samplers no function reads', () {
    expect(
      dropUnusedResources(_module(declared: [10, 11, 12], used: [11])),
      _module(declared: [11], used: [11]),
    );
  });

  test('lists the bindings that are left', () {
    final module = _module(declared: [10, 11, 12], used: [11, 12]);
    expect(resourceBindings(dropUnusedResources(module)), {11, 12});
  });

  test('returns a module that uses all of its samplers unchanged', () {
    final module = _module(declared: [10, 11], used: [10, 11]);
    expect(identical(dropUnusedResources(module), module), isTrue);
  });

  test('passes anything that is not a module through', () {
    final bytes = Uint8List.fromList([3, 2, 35, 7]);
    expect(identical(dropUnusedResources(bytes), bytes), isTrue);
  });
}
