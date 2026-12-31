"""Unit tests for JetlinkLaneChangeBoost ported from carrot-rust-dev."""
import json
import math
import time

import pytest

from openpilot.selfdrive.controls.lib.jetlink_lane_change_boost import (
  ACCEL_MAX,
  LaneChangeBoost,
  read_jetlink_active,
  target,
)

XS = [i * 3.0 for i in range(33)]


def make_lines(curvature, heading=0.0):
  center = [curvature * x * x / 2.0 + heading * x for x in XS]
  return [y - 1.8 for y in center], [y + 1.8 for y in center]


def test_scales_only_lane_change_part_of_steering():
  # Straight road with car heading 2 deg toward lane change
  left, right = make_lines(0.0, 0.035)
  k = target(1.7, 17.5, True, True, 1.2e-3, XS, left, right, 0.9, 0.9)
  assert k == pytest.approx(0.7 * 1.2e-3, abs=1e-6)
  k_neg = target(1.7, 17.5, True, True, -1.2e-3, XS, left, right, 0.9, 0.9)
  assert k_neg == pytest.approx(-0.7 * 1.2e-3, abs=1e-6)

  # 400 m curve: boost scales only the delta beyond road curvature
  left, right = make_lines(1.0 / 400.0, 0.0)
  k_curve = target(1.7, 17.5, True, True, 1.0 / 400.0 + 1e-3, XS, left, right, 0.9, 0.9)
  assert k_curve == pytest.approx(0.7e-3, abs=2e-5)

  # One visible line is sufficient
  k_one = target(1.7, 17.5, True, True, 1.0 / 400.0 + 1e-3, XS, left, right, 0.9, 0.1)
  assert k_one == pytest.approx(0.7e-3, abs=2e-5)


def test_disabled_without_setting_jetlink_starting_lines_speed_or_in_tight_curve():
  left, right = make_lines(0.0, 0.0)
  assert target(1.0, 17.5, True, True, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
  assert target(1.7, 17.5, False, True, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
  assert target(1.7, 17.5, True, False, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
  assert target(1.7, 17.5, True, True, 1e-3, XS, left, right, 0.1, 0.2) == 0.0
  assert target(1.7, 5.0, True, True, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
  tight_l, tight_r = make_lines(1.0 / 100.0, 0.0)
  assert target(1.7, 17.5, True, True, 1.0 / 100.0 + 1e-3, XS, tight_l, tight_r, 0.9, 0.9) == 0.0


def test_malformed_inputs_never_request_extra_steering():
  left, right = make_lines(0.0, 0.0)
  for bad in (math.nan, math.inf, -math.inf):
    assert target(bad, 17.5, True, True, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
    assert target(1.7, bad, True, True, 1e-3, XS, left, right, 0.9, 0.9) == 0.0
    assert target(1.7, 17.5, True, True, bad, XS, left, right, 0.9, 0.9) == 0.0
  assert target(1.7, 17.5, True, True, 1e-3, XS, left, right, 1.1, math.nan) == 0.0
  assert target(1.7, 17.5, True, True, 1e-3, XS, left, right, 1.1, 0.9) > 0.0


def test_bounded_and_rate_limited_in_both_directions():
  left, right = make_lines(0.0, 0.0)
  k = target(2.5, 17.5, True, True, 4e-3, XS, left, right, 0.9, 0.9)
  assert k * (17.5 ** 2) == pytest.approx(ACCEL_MAX, abs=1e-9)

  for sign_k in (-4e-3, 4e-3):
    boost = LaneChangeBoost()
    for _ in range(100):
      boost.update(2.5, 17.5, True, True, sign_k, XS, left, right, 0.9, 0.9)
    assert abs(boost.value) * (17.5 ** 2) == pytest.approx(ACCEL_MAX, abs=1e-9)
    # Speed rises while fading -> still bounded by ACCEL_MAX at new speed
    after = boost.update(2.5, 25.0, True, False, sign_k, XS, left, right, 0.9, 0.9)
    assert after * sign_k > 0.0
    assert abs(after) * (25.0 ** 2) <= ACCEL_MAX + 1e-12
    assert boost.update(2.5, math.nan, True, True, sign_k, XS, left, right, 0.9, 0.9) == 0.0
    assert boost.value == 0.0

  boost = LaneChangeBoost()
  first = boost.update(1.7, 17.5, True, True, 1.2e-3, XS, left, right, 0.9, 0.9)
  assert 0.0 < first < 0.7 * 1.2e-3
  for _ in range(100):
    boost.update(1.7, 17.5, True, True, 1.2e-3, XS, left, right, 0.9, 0.9)
  assert boost.value == pytest.approx(0.7 * 1.2e-3, abs=1e-9)
  held = boost.value
  faded = boost.update(1.7, 17.5, True, False, 1.2e-3, XS, left, right, 0.9, 0.9)
  assert faded < held and held - faded <= 1.5 * 0.01 / (17.5 ** 2) + 1e-12


def test_read_jetlink_active_respects_freshness(tmp_path):
  status = tmp_path / 'model.json'
  assert not read_jetlink_active(status, now=100.0)
  status.write_text(json.dumps({'active': True, 'updated': 99.0}))
  assert read_jetlink_active(status, now=100.0)
  assert not read_jetlink_active(status, now=105.0)
  status.write_text(json.dumps({'active': False, 'updated': 99.5}))
  assert not read_jetlink_active(status, now=100.0)
  status.write_text('not-json')
  assert not read_jetlink_active(status, now=100.0)
