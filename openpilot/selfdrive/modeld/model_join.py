"""Fresh vehicle-state gate shared by external inference backends."""

WARM_JOIN_STEER_DEG = 5.0
WARM_JOIN_MIN_SPEED = 3.0


def may_join(now, messages, valid, received):
  required = ('carState', 'selfdriveState', 'carControl')
  if not all(valid.get(k, False) and 0 <= now - received.get(k, -1e6) < .25 for k in required):
    return False
  cs = messages['carState']
  return (cs.standstill and abs(cs.vEgo) < .01) or cs.steeringPressed


def may_join_warm(enabled, now, messages, valid, received, desire=0):
  """JetlinkJoinDriving: allow warm join while driving straight without blinker/desire."""
  if not enabled:
    return False
  required = ('carState', 'selfdriveState', 'carControl')
  if not all(valid.get(k, False) and 0 <= now - received.get(k, -1e6) < .25 for k in required):
    return False
  cs = messages['carState']
  return (cs.vEgo > WARM_JOIN_MIN_SPEED
          and abs(getattr(cs, 'steeringAngleDeg', 999.)) < WARM_JOIN_STEER_DEG
          and not (getattr(cs, 'leftBlinker', False) or getattr(cs, 'rightBlinker', False))
          and int(desire) == 0)
