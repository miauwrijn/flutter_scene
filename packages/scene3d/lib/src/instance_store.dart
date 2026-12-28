import 'dart:collection';
import 'dart:typed_data';

import 'package:vector_math/vector_math.dart';

/// The transforms, colors, draw distances and windings of many instances.
///
/// They are kept in flat lists rather than an object each, which the garbage
/// collector would have to walk. The lists below read and write those, and stay
/// the same objects whatever they hold.
class InstanceStore {
  Float32List _transforms = Float32List(16);
  Float32List _colors = Float32List(4);
  Float64List _drawDistances = Float64List(1);
  Uint8List _flipped = Uint8List(1);

  /// The number of instances.
  int get length => _length;
  int _length = 0;

  /// The transforms. An entry is a view, so changing it changes the instance.
  late final List<Matrix4> transforms = _Transforms(this);

  /// The linear RGBA multipliers. An entry is a view as well.
  late final List<Vector4> colors = _Colors(this);

  /// The draw distances, 0 for any.
  late final List<double> drawDistances = _DrawDistances(this);

  /// Whether each transform mirrors.
  late final List<bool> flipped = _Flipped(this);

  /// Adds the instances of [transforms], 16 column-major floats each, with the
  /// four floats each has in [colors] and the distance in [drawDistances].
  void addAll(
    Float32List transforms, {
    Float32List? colors,
    List<double>? drawDistances,
  }) {
    final first = _length, count = transforms.length ~/ 16;
    _grow(count);
    _transforms.setRange(first * 16, _length * 16, transforms);
    if (colors == null) {
      _colors.fillRange(first * 4, _length * 4, 1);
    } else {
      _colors.setRange(first * 4, _length * 4, colors);
    }
    if (drawDistances == null) {
      _drawDistances.fillRange(first, _length, 0);
    } else {
      _drawDistances.setRange(first, _length, drawDistances);
    }
    updateFlipped(first, _length);
  }

  /// Works out [flipped] again for the instances from [start] to [end].
  void updateFlipped(int start, int end) {
    final m = _transforms;
    for (var i = start, o = start * 16; i < end; i++, o += 16) {
      // The last row of an affine transform leaves the determinant to its axes.
      final isAffine =
          m[o + 3] == 0 && m[o + 7] == 0 && m[o + 11] == 0 && m[o + 15] == 1;
      final determinant = isAffine
          ? m[o] * (m[o + 5] * m[o + 10] - m[o + 6] * m[o + 9]) -
                m[o + 4] * (m[o + 1] * m[o + 10] - m[o + 2] * m[o + 9]) +
                m[o + 8] * (m[o + 1] * m[o + 6] - m[o + 2] * m[o + 5])
          : transforms[i].determinant();
      _flipped[i] = determinant < 0 ? 1 : 0;
    }
  }

  /// Removes the instance at [index] and moves those after it down.
  void removeAt(int index) {
    RangeError.checkValidIndex(index, transforms);
    final last = --_length;
    _transforms.setRange(index * 16, last * 16, _transforms, index * 16 + 16);
    _colors.setRange(index * 4, last * 4, _colors, index * 4 + 4);
    _drawDistances.setRange(index, last, _drawDistances, index + 1);
    _flipped.setRange(index, last, _flipped, index + 1);
  }

  /// Removes all of them.
  void clear() => _length = 0;

  void _grow(int count) {
    _length += count;
    if (_length <= _flipped.length) return;
    // Exactly as many the first time, since most sets are filled at once.
    var room = _flipped.length == 1 ? _length : _flipped.length;
    while (room < _length) {
      room *= 2;
    }
    _transforms = Float32List(room * 16)..setAll(0, _transforms);
    _colors = Float32List(room * 4)..setAll(0, _colors);
    _drawDistances = Float64List(room)..setAll(0, _drawDistances);
    _flipped = Uint8List(room)..setAll(0, _flipped);
  }
}

abstract class _View<T> extends ListBase<T> {
  _View(this._store);

  final InstanceStore _store;

  @override
  int get length => _store._length;

  @override
  set length(int value) => throw UnsupportedError(
    'Instances are added and removed through their mesh',
  );

  int _checked(int index) =>
      RangeError.checkValidIndex(index, this, null, _store._length);
}

class _Transforms extends _View<Matrix4> {
  _Transforms(super.store);

  @override
  Matrix4 operator [](int index) {
    final at = _checked(index) * 16;
    return Matrix4.fromFloat32List(
      Float32List.sublistView(_store._transforms, at, at + 16),
    );
  }

  @override
  void operator []=(int index, Matrix4 value) =>
      _store._transforms.setAll(_checked(index) * 16, value.storage);
}

class _Colors extends _View<Vector4> {
  _Colors(super.store);

  @override
  Vector4 operator [](int index) {
    final at = _checked(index) * 4;
    return Vector4.fromFloat32List(
      Float32List.sublistView(_store._colors, at, at + 4),
    );
  }

  @override
  void operator []=(int index, Vector4 value) =>
      _store._colors.setAll(_checked(index) * 4, value.storage);
}

class _DrawDistances extends _View<double> {
  _DrawDistances(super.store);

  @override
  double operator [](int index) => _store._drawDistances[_checked(index)];

  @override
  void operator []=(int index, double value) =>
      _store._drawDistances[_checked(index)] = value;
}

class _Flipped extends _View<bool> {
  _Flipped(super.store);

  @override
  bool operator [](int index) => _store._flipped[_checked(index)] != 0;

  @override
  void operator []=(int index, bool value) =>
      _store._flipped[_checked(index)] = value ? 1 : 0;
}
