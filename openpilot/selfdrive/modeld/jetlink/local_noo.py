"""Comma-side Parallax V4.4.6 head and NOO v8 S2b post-processing for App v3 unified graphs.

Jetson v2 runs Parallax V4.4.6 and NOO v8 turn/curb on the Jetson host itself.
Android/App v3 unified models (e.g. springbock_noo_v8_S2b.onnx, 22240 outputs)
run the merged neural networks on the phone and return:
  - [0..2066)     standard Springbock outputs
  - [2066..18450) hidden_state (32 x 512)
  - [18452..22040) parallax_vision (4 unused + 3072 early + 512 summary)
  - [22040..22206) noo_lateral (166 floats, including S2b spring_steer_v2b)
  - [22206..22207) noo_steer (1 float steering candidate)
  - [22207..22240) noo_curb (33 floats curb delta_y)

This module runs carrot-wip's built-in Parallax V4.4.6 head, noo_math, and
noo_readout on the comma so both Jetson v2 and Android v3 share the exact same
downstream modeld/controlsd outputs.
"""
import hashlib
import logging
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from jetlink import noo_math, parallax_wire as px
from openpilot.selfdrive.modeld.jetlink.contracts import (
  NOO_ADDONS_OUTPUT_NELEM,
  PARALLAX_VISION_SLICE,
  has_local_noo_v8,
  has_local_parallax,
)
from openpilot.selfdrive.modeld.jetlink.noo_readout import Readout

STOCK_WIDTH = PARALLAX_VISION_SLICE[1]  # 22040
WEIGHTS7_SHA = '7099e2e266b6cad00d964ffc809c2ab41458d5be9660e0082cd2da90cda16491'
WEIGHTS8_SHA = 'c94e851e356e539e8b7e80667d463185040ca544353d06e9bc605e6780a1da32'


class _PrecomputedCurb:
  """Adapter presenting precomputed phone-side noo_curb[33] to jetlink.noo_math.curb_adjust."""
  def __init__(self, delta_y: np.ndarray):
    self._delta = np.ascontiguousarray(delta_y, dtype=np.float32).reshape(1, 33)

  def run(self, _, __):
    return [self._delta]


class LocalParallax:
  """Comma-side Parallax V4.4.6 head matching jetlink.parallax_wire.HostPolicy."""

  def __init__(self):
    from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
    from openpilot.selfdrive.modeld.parallax.rev425.context.v4 import V4Context
    from openpilot.selfdrive.modeld.parallax.rev425.heads.v4 import V4Head, WEIGHTS
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != px.WEIGHTS_SHA:
      raise ValueError('Parallax V4.4.6 weights do not match the expected SHA-256')
    self.runner = ParallaxRunner(context=V4Context(max_bridge=1), heads=V4Head())
    self.next_log = 0.0

  def reset(self):
    self.runner.reset()

  def _discard(self):
    self.reset()
    now = time.monotonic()
    if now >= self.next_log:
      logging.getLogger(__name__).exception('Discarding local Parallax frame')
      self.next_log = now + 10.0

  def prepare(self, sample, traffic):
    """Validate this frame and run V4Head on the preceding context (overlapped with phone inference)."""
    if sample is None or (sample.shape == (px.MOTION,) and not sample.any()):
      if self.runner.context.last_frame_id is not None:
        self.reset()
      return None
    try:
      if sample.shape != (px.MOTION,):
        raise ValueError('Invalid Parallax packet size')
      mode, speed, curvature, signals, hi, lo, a, b, c, d = sample[:px.HEADER].tolist()
      if (mode not in (0, 1, 2, px.READY_OBSERVATION) or signals not in range(16) or not np.isfinite(sample).all() or
          any(not x.is_integer() or not 0 <= x <= 65535 for x in (hi, lo, a, b, c, d))):
        raise ValueError('Invalid Parallax motion sample')
      side = np.asarray(traffic).reshape(-1).tolist()
      if side not in ([1.0, 0.0], [0.0, 1.0]):
        raise ValueError('Invalid traffic convention')
      self.runner.context.rhd = bool(side[1])
      frame = int(hi) << 16 | int(lo)
      eof = int(a) << 48 | int(b) << 32 | int(c) << 16 | int(d)
      strips, audio = px.sensors(sample)
      if strips is not None:
        self.runner.prepare_side(frame, strips)
      self.runner.nav = None
      self.runner.set_blindspot(int(signals) & 4, int(signals) & 8)
      pred = self.runner.begin(frame, eof, speed, curvature, bool(int(signals) & 1), bool(int(signals) & 2),
                               audio=audio, history_only=mode == 0)
      return mode, pred
    except Exception:
      self._discard()
      return None

  def reply_prepared(self, stock_row, prepared, *, prefix_row=None):
    """Feed stock_row[:22040] into V4Context and emit the standard px.REPLY vector."""
    result = np.zeros(px.REPLY, np.float32)
    source_prefix = stock_row if prefix_row is None else prefix_row
    result[:px.PREFIX] = source_prefix[:px.PREFIX]
    if prepared is None:
      return result
    try:
      mode, pred = prepared
      self.runner.finish(stock_row[:STOCK_WIDTH])
      if mode == px.READY_OBSERVATION:
        if pred is not None and pred.plan is not None:
          t, v = pred.plan[:, 0], pred.plan[:, 3]
          if (len(t) >= 2 and np.isfinite(t).all() and np.isfinite(v).all() and t[0] <= 3 and t[-1] >= 5 and
              np.all(np.diff(t) > 0) and -3.5 <= pred.acceleration <= 2.0):
            result[px.PREFIX] = px.READY_OBSERVATION
            fid, stamp = int(pred.source_frame), int(pred.source_timestamp_ns)
            result[px.ACTION_END:px.ACTION_END + 9] = (
              pred.acceleration, *np.interp((3.0, 5.0), t, v),
              fid >> 16, fid & 65535, *((stamp >> s) & 65535 for s in (48, 32, 16, 0)),
            )
        return result
      if mode in (1, 2) and pred is not None:
        result[px.PREFIX:px.ACTION_END] = mode, pred.acceleration, pred.curvature if mode == 2 else 0.0, pred.should_stop
        if pred.scene is not None:
          at = px.ACTION_END
          for key, count in px.SCENE_FIELDS:
            result[at:at + count] = pred.scene[key].reshape(count)
            at += count
    except Exception:
      self._discard()
      result[px.PREFIX:] = 0.0
    return result


class LocalNooV8:
  """Comma-side NOO v8 S2b addon merge (curb + steering hold) and v8 steering readout."""

  def __init__(self, folder=None):
    path = Path(__file__).parent if folder is None else Path(folder)
    for name, digest in (('weights7.json', WEIGHTS7_SHA), ('weights8.json', WEIGHTS8_SHA)):
      if hashlib.sha256((path / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
        raise ValueError('NOO calibration mismatch')
    self.off = Readout(path)
    self.on = Readout(path)
    self.history = np.zeros(1, np.float32)
    self.last_route = None
    self.steer = 0.0

  def reset(self):
    self.off.reset()
    self.on.reset()
    self.history.fill(0)
    self.last_route = None
    self.steer = 0.0

  @staticmethod
  def active_route(views, metadata, *, now_ns=None):
    """Return (route_id, maneuver_index) when map, route metadata, and turn command are valid."""
    if not metadata or not 0 < metadata[0] < 2**64:
      return None
    if now_ns is None:
      now_ns = time.monotonic_ns()
    if now_ns >= metadata[2]:
      return None
    image = views.get('nav_map')
    command = views.get('navigation')
    if image is None or command is None:
      return None
    cmd = np.asarray(command).reshape(-1)
    if (cmd.size == 47 and np.isfinite(cmd).all() and np.count_nonzero(cmd[:-1]) == 1 and
        max(cmd[10], cmd[15]) == 1 and 0.0 <= cmd[-1] <= 1.0 and np.asarray(image).any()):
      return int(metadata[0]), int(np.argmax(cmd[:-1]))
    return None

  def apply_addons(self, raw_output, command, speed, active):
    """Merge noo_lateral[166], noo_steer[1], noo_curb[33] onto Springbock's row[:22040]."""
    row_all = np.asarray(raw_output, dtype=np.float32).reshape(-1)
    if row_all.size != NOO_ADDONS_OUTPUT_NELEM or not np.isfinite(row_all).all():
      self.reset()
      raise ValueError('Invalid NOO v8 addon output vector')
    stock_row = row_all[:STOCK_WIDTH]
    lateral = row_all[22040:22206]
    candidate = float(row_all[22206])
    delta_y = row_all[22207:22240]
    if delta_y.max() > 1e-6 or delta_y.min() < -0.24001:
      self.reset()
      raise ValueError('Unexpected NOO v8 curb adjustment values')
    cmd = np.zeros(47, dtype=np.float32) if command is None else np.asarray(command, dtype=np.float32).reshape(47)
    if not np.isfinite(cmd).all():
      self.reset()
      raise ValueError('Non-finite NOO v8 navigation command')
    if self.last_route != active:
      self.steer = 0.0
      self.history.fill(0)
    self.last_route = active
    corrected = noo_math.merge(stock_row, lateral)
    curb_net = _PrecomputedCurb(delta_y) if active is not None else None
    corrected = noo_math.curb_adjust(corrected, cmd, curb_net, self.history)
    spd = float(speed) if speed is not None and np.isfinite(speed) else 0.0
    self.steer = noo_math.direct_adjust(corrected, spd, self.history[0], candidate, self.steer)
    if not np.isfinite(corrected[:px.PREFIX]).all():
      self.reset()
      raise ValueError('Invalid NOO v8 merged output')
    return corrected

  def predict(self, px_reply, motion, active):
    """Run dual NOO v8 readout (off/on Parallax) identical to jetlink.noo_v8.Navigation.predict."""
    if motion is None:
      self.off.reset()
      self.on.reset()
      return None
    if px_reply.shape != (px.REPLY,) or not np.isfinite(px_reply).all():
      raise ValueError('Invalid NOO output')
    actual, _, curvature, _ = px_reply[px.PREFIX:px.ACTION_END]
    forecast = SimpleNamespace(curvature=float(curvature)) if actual == 2 else None
    base = self.off.select(*motion, px_reply, None, active)
    steering = self.on.select(*motion, px_reply, forecast, active)
    if not np.isfinite([base.curvature, steering.curvature]).all():
      raise ValueError('Non-finite NOO readout')
    return base.curvature if base.active else None, steering.curvature if steering.active else None, actual


class LocalSession:
  """Session-scoped comma-side Parallax V4.4.6 + optional NOO v8 S2b post-processor."""

  def __init__(self, spec):
    if not has_local_parallax(spec):
      raise ValueError('LocalSession requires a local-parallax ModelSpec')
    self.parallax = LocalParallax()
    self.noo = LocalNooV8() if has_local_noo_v8(spec) else None

  def reset(self):
    self.parallax.reset()
    if self.noo is not None:
      self.noo.reset()

  def process(self, raw_output, px_prepared, command, motion, active_route):
    """Apply NOO v8 addons (if present), finish Parallax V4.4.6, and compute NOO v8 readout."""
    raw = np.asarray(raw_output, dtype=np.float32).reshape(-1)
    if raw.size < STOCK_WIDTH or not np.isfinite(raw).all():
      self.reset()
      raise ValueError('Invalid local Parallax model output')
    stock_row = raw[:STOCK_WIDTH]
    prefix_row = stock_row
    if self.noo is not None:
      speed = motion[2] if motion is not None else 0.0
      prefix_row = self.noo.apply_addons(raw, command, speed, active_route)
    px_reply = self.parallax.reply_prepared(stock_row, px_prepared, prefix_row=prefix_row)
    correction = self.noo.predict(px_reply, motion, active_route) if self.noo is not None else None
    return px_reply, correction
