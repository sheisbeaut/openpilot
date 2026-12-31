"""Lane-change steering boost for external Jetlink models (JetlinkLaneChangeBoost, %, 100 = off, up to 250).

Ported from bin9208/openpilot-rust controlsd/src/lane_change_boost.rs:
While a Jetlink model drives a lane change that is starting, scales the model's
lane-change steering beyond the road curvature estimated from the ego lane lines:
  added = (gain - 1) * (model_curvature - road_curvature)
Off in curves tighter than a 150 m radius, below 20 km/h, when the driver steers,
or without visible lane lines. Clamped to ACCEL_MAX lateral acceleration and rate
limited at RATE m/s^3 so it ramps in and fades smoothly.
"""
import json
import math
from pathlib import Path
import time

DT = 0.01
MIN_SPEED = 20.0 / 3.6
LOOKAHEAD_S = 1.0
LOOKAHEAD_MIN = 10.0
LOOKAHEAD_MAX = 30.0
GAIN_MAX = 2.5
ACCEL_MAX = 0.6
RATE = 1.5
LINE_PROB_MIN = 0.3
ROAD_CURVATURE_MAX = 1.0 / 150.0
MODEL_STATUS = Path('/dev/shm/carrot-jetlink-model.json')


def interp_at(xs, ys, x):
  """Linearly interpolate ys(x) on monotonic xs without extrapolating."""
  n = len(xs)
  if n < 2 or n != len(ys) or not math.isfinite(x):
    return None
  if not (xs[0] <= x <= xs[-1]):
    return None
  for i in range(n - 1):
    x0, x1 = float(xs[i]), float(xs[i + 1])
    if x <= x1:
      if not (math.isfinite(x0) and math.isfinite(x1)) or x1 <= x0 or x < x0:
        return None
      t = (x - x0) / (x1 - x0)
      value = float(ys[i]) + t * (float(ys[i + 1]) - float(ys[i]))
      return value if math.isfinite(value) else None
  return None


def road_curvature(lane_x, left_y, right_y, left_prob, right_prob, lookahead):
  """Estimate road curvature (1/m, + right) from visible ego lane lines."""
  if not lane_x:
    return None
  start = max(float(lane_x[0]), 0.0)
  half = lookahead / 2.0
  total = 0.0
  count = 0
  for prob, ys in ((left_prob, left_y), (right_prob, right_y)):
    if math.isfinite(prob) and LINE_PROB_MIN <= prob <= 1.0:
      y0 = interp_at(lane_x, ys, start)
      ym = interp_at(lane_x, ys, start + half)
      yl = interp_at(lane_x, ys, start + lookahead)
      if y0 is not None and ym is not None and yl is not None:
        curv = (yl - 2.0 * ym + y0) / (half * half)
        if math.isfinite(curv):
          total += curv
          count += 1
  return (total / count) if count > 0 else None


def target(gain, speed, jetlink, starting, model_curvature, lane_x, left_y, right_y, left_prob, right_prob):
  """Return target added curvature (1/m, + right) for one control step."""
  if (not math.isfinite(gain) or gain <= 1.0 or not jetlink or not starting or
      not math.isfinite(speed) or speed < MIN_SPEED or not math.isfinite(model_curvature)):
    return 0.0
  lookahead = min(max(speed * LOOKAHEAD_S, LOOKAHEAD_MIN), LOOKAHEAD_MAX)
  road = road_curvature(lane_x, left_y, right_y, left_prob, right_prob, lookahead)
  if road is None or abs(road) > ROAD_CURVATURE_MAX:
    return 0.0
  clamped_gain = min(gain, GAIN_MAX)
  limit = ACCEL_MAX / (speed * speed)
  added = (clamped_gain - 1.0) * (model_curvature - road)
  return max(-limit, min(limit, added))


class LaneChangeBoost:
  """Stateful rate-limited lane-change curvature boost."""

  def __init__(self):
    self.value = 0.0

  def reset(self):
    self.value = 0.0

  def update(self, gain, speed, jetlink, starting, model_curvature, lane_x, left_y, right_y, left_prob, right_prob):
    if not math.isfinite(speed) or speed < 0.0:
      self.value = 0.0
      return 0.0
    aim = target(gain, speed, jetlink, starting, model_curvature, lane_x, left_y, right_y, left_prob, right_prob)
    speed_sq = max(speed, MIN_SPEED) ** 2
    step = RATE * DT / speed_sq
    self.value += max(-step, min(step, aim - self.value))
    limit = ACCEL_MAX / speed_sq
    self.value = max(-limit, min(limit, self.value))
    if not math.isfinite(self.value):
      self.value = 0.0
    return self.value


def read_jetlink_active(path=MODEL_STATUS, now=None):
  """Read fresh Jetlink active flag written by modeld JoiningModel."""
  try:
    value = json.loads(Path(path).read_text())
    if now is None:
      now = time.monotonic()
    if isinstance(value, dict) and 0.0 <= now - float(value['updated']) < 3.0:
      return bool(value.get('active', False))
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return False
