import 'dart:math' as math;

/// Lowers the detail of a view whose clusters do not fit its buffers, since
/// what does not fit is missing from the picture.
class DetailBudget {
  static const double _full = 0.95, _aim = 0.8, _spare = 0.7;

  // Even the coarsest clusters of a scene may not fit. Without an end the scale
  // would grow for as long as the view lasts, and take as long to come back.
  static const double _most = 32.0;

  /// What the allowed error is multiplied by, at least 1.
  double get scale => _scale;
  double _scale = 1.0;

  /// Follows a frame that was drawn at [scale] and wanted [share] of the room
  /// there is. Returns whether the scale changed.
  ///
  /// Counts arrive some frames late, so they say nothing about the scale since
  /// then. Between [_spare] and [_full] it stays, or a still view would not come
  /// to rest. A step back asks for a tenth more at the most, so from [_spare] it
  /// ends well short of [_full].
  bool update({required double scale, required double share}) {
    final wanted = share > _full
        ? math.min(scale * math.min(math.sqrt(share / _aim), 2.0), _most)
        : share < _spare
        ? math.max(1.0, scale * 0.95)
        : scale;
    if (wanted == _scale) return false;
    _scale = wanted;
    return true;
  }

  void reset() => _scale = 1.0;
}
