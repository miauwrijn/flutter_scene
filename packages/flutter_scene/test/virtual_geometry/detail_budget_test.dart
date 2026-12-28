import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/virtual_geometry/runtime/detail_budget.dart';

void main() {
  test('fits a crowded view, and stays there', () {
    final detail = DetailBudget();
    // Four times what fits, and as much less as the error grows.
    double share() => 4 / detail.scale;
    // The counts of a frame come back three frames later.
    final late = <(double, double)>[];
    for (var i = 0; i < 60; i++) {
      late.add((detail.scale, share()));
      if (late.length < 4) continue;
      final (scale, share_) = late.removeAt(0);
      detail.update(scale: scale, share: share_);
    }
    expect(share(), inInclusiveRange(0.55, 0.95));
    final rest = detail.scale;
    expect(detail.update(scale: rest, share: share()), isFalse);
  });

  test('gives the detail back to a view that asks for a bit less', () {
    final detail = DetailBudget()..update(scale: 1, share: 1.6);
    final crowded = detail.scale;
    // The next view would fill 84 percent at full detail.
    double share() => 0.84 / (detail.scale * detail.scale);
    for (var i = 0; i < 60; i++) {
      detail.update(scale: detail.scale, share: share());
    }
    expect(detail.scale, lessThan(crowded * 0.85));
    expect(share(), lessThan(0.95));
    expect(detail.update(scale: detail.scale, share: share()), isFalse);
  });

  test('stops at a view whose coarsest clusters do not fit', () {
    final detail = DetailBudget();
    for (var i = 0; i < 1000; i++) {
      detail.update(scale: detail.scale, share: 2);
    }
    expect(detail.scale, lessThan(100));
    // The next view fits, and is sharp again within two seconds.
    for (var i = 0; i < 120; i++) {
      detail.update(scale: detail.scale, share: 0.1);
    }
    expect(detail.scale, 1);
  });

  test('gives the detail back once there is room', () {
    final detail = DetailBudget()..update(scale: 1, share: 3);
    expect(detail.scale, greaterThan(1.5));
    for (var i = 0; i < 60; i++) {
      detail.update(scale: detail.scale, share: 0.1);
    }
    expect(detail.scale, 1);
  });
}
