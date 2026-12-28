/// What a run sends to the GPU and has drawn again, by cause, as counts and
/// sums. Null, the default, counts nothing.
Map<String, (int, int)>? debugFrameTraffic;

/// Adds [amount] under [cause] to [debugFrameTraffic].
void debugCountTraffic(String cause, int amount) {
  final traffic = debugFrameTraffic;
  if (traffic == null) return;
  final (count, sum) = traffic[cause] ?? (0, 0);
  traffic[cause] = (count + 1, sum + amount);
}
