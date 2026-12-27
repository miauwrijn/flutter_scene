/// Lets a long computation yield to the event loop between units of work.
class TimeSlice {
  TimeSlice({this.budget = const Duration(milliseconds: 8)});

  /// How long to compute before yielding.
  final Duration budget;

  final Stopwatch _clock = Stopwatch()..start();

  /// How often this slice has yielded.
  int get yields => _yields;
  int _yields = 0;

  /// Yields one event loop turn once [budget] is spent.
  Future<void> yieldIfExhausted() async {
    if (_clock.elapsed < budget) return;
    _yields++;
    await Future<void>.delayed(Duration.zero);
    _clock.reset();
  }
}
