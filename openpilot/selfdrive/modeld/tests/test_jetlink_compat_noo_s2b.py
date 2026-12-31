"""Unit tests for dual Jetson v2 / Android v3 compatibility (official wip + Springbock NOO v8 S2b) and JetlinkJoinDriving."""
from dataclasses import replace
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from jetlink import parallax_wire as px, protocol as V2, protocol_v3 as V3
from jetlink.client import JetlinkClient
from jetlink.spec import ModelSpec
from jetlink.transport.base import StreamTransport
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.jetlink import contracts, link, mac, model as jetlink_model
from openpilot.selfdrive.modeld.jetlink.inputs import fill_inputs
from openpilot.selfdrive.modeld.jetlink.local_noo import LocalNooV8, LocalParallax, LocalSession
from openpilot.selfdrive.modeld.model_join import may_join_warm
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

S2B_SHA = 'b' * 64


class MemoryStream(StreamTransport):
  def __init__(self, version=3, incoming=b'', gadget=False):
    super().__init__()
    self.wire_protocol = V2 if version == 2 else V3
    self.protocol_version = version
    self.incoming = bytearray(incoming)
    self.out = bytearray()
    self.tx_align = 16384 if gadget else 0

  def _write(self, bufs):
    data = b''.join(bufs)
    self.out.extend(data)
    return len(data)

  def _read_into(self, dest, timeout):
    n = min(len(dest), len(self.incoming), 257)
    dest[:n] = self.incoming[:n]
    del self.incoming[:n]
    return n

  def close(self):
    pass


def packet(version, kind, seq, payload=b'', gadget=False):
  multiple = 1024 if version == 2 else 512
  size = 32 + len(payload)
  flags = 0 if gadget or size % multiple else 128
  pad = (-size % 16384) if gadget else bool(flags)
  return struct.pack('<IHHIIIQ4x', 0x4B4E4C4A, version, kind, seq, flags, len(payload), 0) + payload + bytes(pad)


def make_s2b_spec(sha=S2B_SHA):
  """Construct the exact springbock_noo_v8_S2b.onnx ModelSpec (outputs=22240)."""
  base = json.loads((catalog.DIRECTORY / 'parallax.json').read_text())
  base['sha256'] = sha
  base['nbytes'] = 810_000_000
  base['input_shapes']['nav_map'] = [1, 1, 256, 256]
  base['input_shapes']['navigation'] = [1, 47]
  base['input_shapes']['state_map_features_q'] = [128, 1, 64]
  base['input_shapes']['state_navigation_features_q'] = [128, 1, 64]
  base['output_shapes']['outputs'] = [1, 22240]
  base['output_shapes']['next_state_map_features_q'] = [128, 1, 64]
  base['output_shapes']['next_state_navigation_features_q'] = [128, 1, 64]
  base['output_slices']['parallax_vision'] = [18452, 22040]
  base['output_slices']['noo_lateral'] = [22040, 22206]
  base['output_slices']['noo_steer'] = [22206, 22207]
  base['output_slices']['noo_curb'] = [22207, 22240]
  return ModelSpec.from_dict(base)


def make_local_parallax_only_spec():
  base = json.loads((catalog.DIRECTORY / 'parallax.json').read_text())
  base['sha256'] = 'c' * 64
  base['output_slices']['parallax_vision'] = [18452, 22040]
  return ModelSpec.from_dict(base)


def test_contracts_distinguish_jetson_v2_official_v3_and_s2b_unified():
  jetson_px = ModelSpec.from_dict(json.loads((catalog.DIRECTORY / 'parallax.json').read_text()))
  contracts.validate_model_spec(jetson_px)
  assert not contracts.has_local_parallax(jetson_px)
  assert not contracts.has_local_noo_v8(jetson_px)

  for key in ('n16', 'springbock', 'light-speed-2'):
    official = ModelSpec.from_dict(catalog.model_spec(key))
    contracts.validate_model_spec(official)
    assert not contracts.has_local_parallax(official)
    assert not contracts.has_local_noo_v8(official)

  s2b = make_s2b_spec()
  contracts.validate_model_spec(s2b)
  assert contracts.has_local_parallax(s2b)
  assert contracts.has_local_noo_v8(s2b)
  assert contracts.model_name(s2b) == 'Springbock NOO v8 / Parallax V4.4.6'

  px_only = make_local_parallax_only_spec()
  contracts.validate_model_spec(px_only)
  assert contracts.has_local_parallax(px_only)
  assert not contracts.has_local_noo_v8(px_only)
  assert contracts.model_name(px_only) == 'Springbock + Parallax V4.4.6'

  for missing in ('noo_lateral', 'noo_steer', 'noo_curb', 'parallax_vision'):
    broken = s2b.to_dict()
    del broken['output_slices'][missing]
    with pytest.raises(ValueError):
      contracts.validate_model_spec(ModelSpec.from_dict(broken))

  bad_hidden = s2b.to_dict()
  bad_hidden['output_slices']['hidden_state'] = [2066, 18449]
  with pytest.raises(ValueError):
    contracts.validate_model_spec(ModelSpec.from_dict(bad_hidden))


@pytest.mark.parametrize('model_kind', ['n16', 'springbock', 'light-speed-2', 's2b'])
def test_android_v3_wire_roundtrip_for_official_and_s2b_models(model_kind, tmp_path):
  if model_kind == 's2b':
    spec = make_s2b_spec()
  else:
    raw = catalog.model_spec(model_kind)
    raw['sha256'] = 'd' * 64 if model_kind == 'n16' else raw['sha256']
    spec = ModelSpec.from_dict(raw)

  peer = {'protocol': 3, 'backend': 'ort', 'device': 'htp-SM8650', 'loaded': spec.sha256}
  incoming = packet(3, V3.Msg.STATE_RESP, 1, json.dumps(peer).encode())
  incoming += packet(3, V3.Msg.ENGINE_RESP, 2, json.dumps({'state': 'ready', 'spec': spec.to_dict()}).encode())
  stream = MemoryStream(3, incoming)
  client = JetlinkClient(stream, deadline=2)
  mac.prepare(client, peer, lambda: True, lambda: True, lambda *a: None, cache=tmp_path, mode='android')
  assert client.spec.to_dict() == spec.to_dict()

  images = np.zeros(spec.warped_shape, dtype=np.uint8)
  packed = np.zeros(spec.packed_nelem, dtype=np.float32)
  views = {k: a.reshape(s) for (k, s), a in zip(
    spec.packed_shapes.items(), np.split(packed, np.cumsum(spec.packed_sizes[:-1])), strict=True)}
  inputs = {'desire_pulse': np.zeros(8, np.float32),
            'traffic_convention': np.array([1.0, 0.0], np.float32),
            'action_t': np.array([0.48, 0.375], np.float32)}
  if 'nav_map' in spec.input_shapes:
    nav_img = np.full((256, 256), 7, np.uint8)
    nav_cmd = np.zeros(47, np.float32)
    nav_cmd[10] = 1.0
    nav_cmd[46] = 0.25
    inputs['nav_map'] = nav_img
    inputs['navigation'] = nav_cmd
  fill_inputs(views, inputs, np.zeros(8, np.float32))

  stream.out.clear()
  seq = client.infer_begin(images, packed, frame_id=1, reset=True, want_state=False)
  frame_id, flags = struct.unpack_from('<II', stream.out, 32)
  assert frame_id == 1
  assert bool(flags & V3.Flag.NAV_MAP) == ('nav_map' in spec.input_shapes)
  assert flags & V2.Flag.WANT_HIDDEN

  out = np.full(spec.output_nelem, 0.05, dtype=np.float32)
  if model_kind == 's2b':
    out[22207:22240] = -0.05
  resp = struct.pack('<IIIII', 1, 0, 1200, 100, 1400) + out.tobytes()
  stream.incoming.extend(packet(3, V3.Msg.INFER_RESP, seq, resp))
  received = client.infer_end(seq)
  assert received.shape == (spec.output_nelem,)
  np.testing.assert_array_equal(received, out)


def test_local_noo_v8_addons_preserve_longitudinal_and_apply_curb_and_hold():
  noo = LocalNooV8()
  original = np.full(22240, 0.5, dtype=np.float32)
  # Ensure enough left room: left lanes/edges at -2.5m, y_t=0
  original[[66, 74, 536, 544]] = -2.5
  original[1098] = 0.0
  # Realistic forward x trajectory for np.gradient tangent computation
  for step in range(33):
    original[917 + step * 15 + 0] = step * 2.0
  lateral = np.full(166, 0.02, dtype=np.float32)
  lateral[165] = 0.25
  original[22040:22206] = lateral
  original[22206] = 0.05  # steering candidate lower than 0.25 -> direct_adjust holds back
  original[22207:22240] = -0.10  # curb delta_y

  cmd_none = np.zeros(47, dtype=np.float32)
  merged_none = noo.apply_addons(original, cmd_none, 10.0, None)
  assert merged_none.shape == (22040,)
  assert merged_none[2062] == pytest.approx(0.25)
  # Longitudinal plan columns and action[1..4] must remain untouched
  for step in range(33):
    for col in (0, 2, 3, 5, 6, 8, 9, 10, 12, 13):
      assert merged_none[917 + step * 15 + col] == original[917 + step * 15 + col]
    for col in (1, 4, 7, 11, 14):
      assert merged_none[917 + step * 15 + col] == pytest.approx(0.02)
  np.testing.assert_array_equal(merged_none[2063:2066], original[2063:2066])

  # Active right turn widens path (curb_adjust) and trims action[0] (direct_adjust)
  cmd_right = np.zeros(47, dtype=np.float32)
  cmd_right[10] = 1.0
  cmd_right[46] = 0.3
  merged_right = noo.apply_addons(original, cmd_right, 10.0, (42, 10))
  assert noo.history[0] == pytest.approx(0.025, abs=1e-5)  # rate-limited from 0 by 0.025 m/frame
  assert merged_right[917 + 1] < 0.02  # widened left (negative y shift)
  assert merged_right[2062] < 0.25  # direct_adjust held steering back

  # Invalid curb values are rejected and reset state
  for bad_curb in (np.nan, 0.01, -0.3):
    bad = original.copy()
    bad[22207] = bad_curb
    with pytest.raises(ValueError):
      noo.apply_addons(bad, cmd_right, 10.0, (42, 10))
    assert noo.history[0] == 0.0 and noo.last_route is None


@pytest.mark.parametrize('mode', [0, 1, 2, px.READY_OBSERVATION])
def test_local_parallax_matches_jetson_host_policy_exactly(mode):
  jetson_spec = ModelSpec.from_dict(json.loads((catalog.DIRECTORY / 'parallax.json').read_text()))
  s2b_spec = make_s2b_spec()
  host = px.HostPolicy(jetson_spec)
  session = LocalSession(s2b_spec)
  rng = np.random.default_rng(77)
  traffic = np.array([[1.0, 0.0]], dtype=np.float32)

  for i in range(34):
    ts = 20_000_000_000 + i * 50_000_000
    raw = np.zeros(22240, dtype=np.float32)
    raw[:22040] = rng.normal(0.0, 0.1, 22040).astype(np.float32)
    # Match stock lateral channels so prefix matches Jetson row without turn drift
    for block, col in enumerate((1, 4, 7, 11, 14)):
      raw[22040 + 33 * block:22040 + 33 * (block + 1)] = raw[917 + col:1412:15]
    raw[22205] = raw[2062]
    raw[22206] = 0.0
    raw[22207:22240] = 0.0

    sample = px.motion(mode, 13.0, 0.002, False, False, i, ts, left_blindspot=i % 5 == 0, right_blindspot=i % 7 == 0)
    expected_reply = host.reply(raw[:22040], sample, traffic)
    prepared = session.parallax.prepare(sample, traffic)
    actual_reply, correction = session.process(raw, prepared, np.zeros(47, np.float32), (i, ts, 13.0, 0.002), None)
    np.testing.assert_allclose(actual_reply, expected_reply, rtol=0, atol=1e-6)
    assert correction is not None
    parsed = contracts.parse_outputs(Parser(), s2b_spec, actual_reply)
    if mode == px.READY_OBSERVATION and i >= 30:
      assert '_ready_forecast' in parsed
      assert len(parsed['_ready_forecast']) == 9
    elif mode in (1, 2) and i >= 30:
      assert parsed['_parallax'][0] == mode
      assert '_parallax_scene' in parsed
      assert parsed['_parallax_scene'].shape == (px.SCENE_SIZE,)


def test_local_noo_readout_activates_on_right_turn_without_parallax_mode():
  s2b_spec = make_s2b_spec()
  session = LocalSession(s2b_spec)
  cmd_right = np.zeros(47, dtype=np.float32)
  cmd_right[10] = 1.0
  cmd_right[46] = 0.2
  nav_views = {'nav_map': np.ones((256, 256), dtype=np.uint8), 'navigation': cmd_right}
  now_ns = time.monotonic_ns()
  active = session.noo.active_route(nav_views, (99, now_ns, now_ns + 500_000_000), now_ns=now_ns)
  assert active == (99, 10)
  # Expired metadata disables active route
  assert session.noo.active_route(nav_views, (99, now_ns - 600_000_000, now_ns - 1), now_ns=now_ns) is None

  raw = np.zeros(22240, dtype=np.float32)
  raw[[66, 74, 536, 544]] = -2.5
  raw[22205] = 0.5  # noo_lateral[165] -> action[0]
  raw[22207:22240] = -0.05
  ts = 20_000_000_000
  # CarrotCruiseMode == 0 -> sample is None -> Parallax skipped, NOO v8 still active!
  prepared = session.parallax.prepare(None, np.array([[1.0, 0.0]], dtype=np.float32))
  assert prepared is None
  px_reply, correction = session.process(raw, prepared, cmd_right, (1, ts, 8.0, 0.02), active)
  assert px_reply[px.PREFIX] == 0.0
  assert correction is not None
  base_curv, steer_curv, actual = correction
  assert actual == 0.0
  assert base_curv is not None and np.isfinite(base_curv)
  assert steer_curv is not None and np.isfinite(steer_curv)


def test_joining_model_branches_and_warm_join_driving(monkeypatch, tmp_path):
  # Verify may_join_warm gates
  msgs = dict(
    carState=NS(standstill=False, vEgo=20.0, steeringPressed=False, steeringAngleDeg=1.5, leftBlinker=False, rightBlinker=False),
    selfdriveState=NS(enabled=True, active=True),
    carControl=NS(enabled=True, latActive=True, longActive=True),
  )
  valid = dict.fromkeys(msgs, True)
  recv = dict.fromkeys(msgs, 100.0)
  assert may_join_warm(True, 100.1, msgs, valid, recv, desire=0)
  assert not may_join_warm(False, 100.1, msgs, valid, recv, desire=0)
  assert not may_join_warm(True, 100.1, msgs, valid, recv, desire=3)
  msgs['carState'].steeringAngleDeg = 6.0
  assert not may_join_warm(True, 100.1, msgs, valid, recv, desire=0)
  msgs['carState'].steeringAngleDeg = 1.0
  msgs['carState'].leftBlinker = True
  assert not may_join_warm(True, 100.1, msgs, valid, recv, desire=0)
  msgs['carState'].leftBlinker = False
  msgs['carState'].vEgo = 2.0
  assert not may_join_warm(True, 100.1, msgs, valid, recv, desire=0)
  msgs['carState'].vEgo = 20.0
  assert not may_join_warm(True, 100.4, msgs, valid, recv, desire=0)

  # Build lightweight JoiningModel instances without QCOM hardware
  import sys
  monkeypatch.setitem(sys.modules, 'openpilot.common.swaglog',
                      NS(cloudlog=NS(warning=lambda *a: None, exception=lambda *a: None, info=lambda *a: None)))
  s2b_spec = make_s2b_spec()
  monkeypatch.setattr(jetlink_model, 'WARM_JOIN_FRAMES', 3)
  monkeypatch.setattr(jetlink_model, 'FAULT', tmp_path / 'fault')

  class FakeClient:
    def __init__(self, spec, local_session=None, *, reply_fn=None):
      self.spec = spec
      self.local_session = local_session
      self.shared = None
      self.project_output = False
      self.deferred_nav = False
      self.timings = (1000, 100, 1200)
      self.calls = []
      self.closed = False
      self._reply_fn = reply_fn

    def image_buffer(self):
      return None

    def infer(self, image, packed, frame, reset=False, source_sof=0, nav_metadata=None, while_waiting=None):
      self.calls.append((frame, reset, while_waiting is not None))
      if while_waiting is not None:
        while_waiting()
      if self._reply_fn is not None:
        return self._reply_fn(frame, reset)
      out = np.zeros(self.spec.wire_output_nelem, dtype=np.float32)
      if self.spec.output_nelem == 22240:
        out[22205] = 0.2
      return out

    def close(self):
      self.closed = True

  class FakeSmall:
    def __init__(self):
      self.runs = 0

    def run(self, bufs, transforms, inputs, prepare_only):
      self.runs += 1
      return {'small': self.runs}

  def build_jm(spec, client):
    jm = object.__new__(jetlink_model.JoiningModel)
    jm.small = FakeSmall()
    jm.parser = Parser()
    jm.warp = lambda bufs, transforms, prepare=None, output_buffer=None: (
      prepare() if prepare is not None else None,
      np.zeros(spec.warped_shape, dtype=np.uint8),
    )[1]
    jm.phase_enabled = False
    jm.source_sof = 0
    jm.preparation = None
    jm.connection = None
    jm.client = client
    jm.spec = spec
    jm.packed = np.zeros(spec.wire_packed_nelem, dtype=np.float32)
    fields = np.split(jm.packed[:spec.packed_nelem], np.cumsum(spec.packed_sizes[:-1]))
    jm.views = {k: a.reshape(s) for (k, s), a in zip(spec.packed_shapes.items(), fields, strict=True)}
    jm.prev_desire = np.zeros(8, np.float32)
    jm.frame = 0
    jm.active = False
    jm.ready = True
    jm.join_allowed = False
    jm.warm_join_enabled = True
    jm.warm_join_allowed = True
    jm.next_join = 0.0
    jm.next_status = 0.0
    jm.reset = True
    jm.error = ''
    jm.small_runs = 5
    jm.last_slow_log = 0.0
    jm.parallax_input = None
    jm.noo_motion = (1, 20_000_000_000, 20.0, 0.0)
    jm.nav_metadata = None
    jm.camera_frame = 1
    return jm

  inputs = {
    'desire_pulse': np.zeros(8, np.float32),
    'traffic_convention': np.array([1.0, 0.0], np.float32),
    'action_t': np.array([0.48, 0.375], np.float32),
  }

  # 1) Android v3 S2b unified model: 3 shadow frames -> warm join with reset=False
  jm_s2b = build_jm(s2b_spec, FakeClient(s2b_spec, LocalSession(s2b_spec)))
  assert jm_s2b.uses_parallax and jm_s2b.uses_noo
  for _ in range(3):
    res = jm_s2b.run({}, {}, inputs, False)
    assert 'small' in res and not jm_s2b.active
    assert jm_s2b.shadow_future is not None
    jm_s2b.shadow_future.result(timeout=2.0)

  res = jm_s2b.run({}, {}, inputs, False)
  assert jm_s2b.active
  assert 'plan' in res and '_noo' in res
  assert jm_s2b.client.calls[0][1] is True
  assert jm_s2b.client.calls[-1][1] is False
  assert jm_s2b.client.calls[-1][2] is True  # while_waiting ran LocalParallax.prepare
  assert not (tmp_path / 'fault').exists()
  if jm_s2b.shadow_pool is not None:
    jm_s2b.shadow_pool.shutdown(wait=True)

  # 2) Android v3 official N16 Nav model: no LocalSession, no _parallax/_noo
  n16_spec = ModelSpec.from_dict(catalog.model_spec('n16'))
  jm_n16 = build_jm(n16_spec, FakeClient(n16_spec))
  jm_n16.join_allowed = True
  jm_n16.warm_join_enabled = False
  assert not jm_n16.uses_parallax and not jm_n16.uses_noo
  res_n16 = jm_n16.run({}, {}, inputs, False)
  assert jm_n16.active and 'plan' in res_n16
  assert '_parallax' not in res_n16 and '_noo' not in res_n16

  # 3) Jetson v2 Parallax/NOO v8: retains existing Jetson px.REPLY + Navigation path
  jetson_spec = ModelSpec.from_dict(json.loads((catalog.DIRECTORY / 'parallax.json').read_text()))
  monkeypatch.setattr(px, 'V8', True)
  monkeypatch.setattr(px, 'WIRE', px.PIXELS.stop)
  from openpilot.selfdrive.modeld.jetlink.noo_v8 import Navigation
  jm_jetson = build_jm(jetson_spec, FakeClient(jetson_spec))
  jm_jetson.noo = Navigation()
  jm_jetson.views.update(jm_jetson.noo.views)
  jm_jetson.join_allowed = True
  jm_jetson.warm_join_enabled = False
  assert jm_jetson.uses_parallax and jm_jetson.uses_noo
  assert jm_jetson.client.local_session is None
  res_jetson = jm_jetson.run({}, {}, inputs, False)
  assert jm_jetson.active and 'plan' in res_jetson and '_parallax' in res_jetson and '_noo' in res_jetson

  # 4) Shadow failure does NOT write FAULT file (no false commIssue)
  def fail_infer(*_):
    raise RuntimeError('phone busy')
  jm_fail = build_jm(s2b_spec, FakeClient(s2b_spec, LocalSession(s2b_spec), reply_fn=fail_infer))
  res_fail = jm_fail.run({}, {}, inputs, False)
  assert 'small' in res_fail and jm_fail.shadow_future is not None
  with pytest.raises(RuntimeError):
    jm_fail.shadow_future.result(timeout=2.0)
  res_after = jm_fail.run({}, {}, inputs, False)
  assert 'small' in res_after and jm_fail.client is None and not jm_fail.active
  assert not (tmp_path / 'fault').exists()
  if jm_fail.shadow_pool is not None:
    jm_fail.shadow_pool.shutdown(wait=True)
