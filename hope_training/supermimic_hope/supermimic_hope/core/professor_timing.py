"""Transfer the standing forehand clock to the two other forehand poses.

Build once on the host. Preserve the original strike stencil and its adapters
exactly. The ordinary backhand is the independent timing control, not a pose
to average into a right-hand forehand.
"""
import numpy as np


def _fade(t, start, stop):
    u = np.clip((t-start)/(stop-start), 0., 1.)
    return u**3*(10.-15.*u+6.*u*u), 30.*u**2*(1.-u)**2/(stop-start)


def _envelopes(t, pre, post):
    u = np.clip(np.where(t < 0, (t+pre)/pre, t/post), 0., 1.)
    return np.column_stack((
        np.where(t < 0, 3*u**2-2*u**3, 1.-3*u**2+2*u**3),
        np.where(t < 0, (u**3-u**2)*pre, (u**3-2*u**2+u)*post),
        np.where(t < 0, (6*u-6*u**2)/pre, (6*u**2-6*u)/post),
        np.where(t < 0, 3*u**2-2*u, 3*u**2-4*u+1),
    ))


def _standing(source, t, duration, lead):
    # Same smooth clock as FourStrokeTask, with subframe Hermite interpolation
    # for joint positions and velocities to avoid skips on the 50 Hz grid.
    u = np.clip(-t/duration, 0., 1.)
    phase = t-(lead-duration)*u**2*(3.-2.*u)
    rate = 1.+6.*(lead-duration)/duration*u*(1.-u)
    k = np.clip(phase/.02+60, 0, 139)
    left = np.minimum(np.floor(k).astype(int), 138)
    s = (k-left)[:, None]
    v = source[left].copy()
    end = source[left+1]
    for pos, vel in ((slice(0, 3), slice(7, 10)), (slice(13, 44), slice(44, 75))):
        q, dq = v[:, pos].copy(), v[:, vel].copy()
        diff = end[:, pos]-q
        v[:, pos] = q + s*s*(3.-2.*s)*diff + .02*s*(1.-s)*((1.-s)*dq-s*end[:, vel])
        v[:, vel] = rate[:, None]*(6.*s*(1.-s)*diff/.02 + (1.-s)*(1.-3.*s)*dq
                                  + s*(3.*s-2.)*end[:, vel])
    v[:, 3:7] += s*(end[:, 3:7]-v[:, 3:7])
    v[:, 10:13] = rate[:, None]*((1.-s)*v[:, 10:13]+s*end[:, 10:13])
    return v


def design(original, minimum=(.50, .60), complete=(.58, .72)):
    """Return six 140x75 references and the common 3/5 per-row IK envelope."""
    if tuple(minimum[:2]) != (.50, .60) or tuple(complete[:2]) != (.58, .72):
        raise ValueError("Standing stroke timing changed. Recalibrate before using this transfer.")
    if original.shape != (6, 140, 75):
        raise ValueError("Expected the 50 Hz six-stroke reference")
    clips = np.asarray(original, dtype=np.float64).copy()
    t = (np.arange(140)-60)*.02
    standing = _standing(clips[0], t, minimum[0], complete[0])
    swing = np.array([2, 5, 8, 13, 18, 22, 24, 26, 28, 30])
    legs = np.array([0, 1, 3, 4, 6, 7, 9, 10, 14, 15, 19, 20])
    # End pose correction with the standing forehand's static tail (frame
    # 109). End rate correction at the shared median return-to-ready tick.
    w = _envelopes(t, minimum[0], .98)
    w[:, [1, 3]] = _envelopes(t, minimum[0], .82)[:, [1, 3]]
    a, b, da, db = w.T
    # A provisional stroke may prepare through -300 ms. Join the certified
    # contact frames, then hand the motion back after the front reversal.
    up, du = _fade(t, -.30, -.10)
    down, dd = _fade(t, .10, .40)
    mix, slope = (up-down)[:, None], (du-dd)[:, None]
    difference = clips[4]-clips[2]
    for f in (2, 4):
        ref = standing.copy()
        old = clips[f]
        if f == 4:
            # Apply the existing right-load difference to pelvis and legs only.
            for p, v in ((np.arange(3), np.arange(7, 10)), (13+legs, 44+legs)):
                ref[:, p] += a[:, None]*difference[:, p]
                ref[:, v] += a[:, None]*difference[:, v]+da[:, None]*difference[:, p]
            ref[:, 3:7] += a[:, None]*difference[:, 3:7]
        delta = old[60]-standing[60]
        for start, pos, vel in ((13, a, b), (44, da, db)):
            ref[:, start+swing] += pos[:, None]*delta[13+swing]+vel[:, None]*delta[44+swing]
        for pos, vel in ((slice(0, 3), slice(7, 10)), (slice(13, 44), slice(44, 75))):
            ref[:, vel] += mix*(old[:, vel]-ref[:, vel])+slope*(old[:, pos]-ref[:, pos])
            ref[:, pos] += mix*(old[:, pos]-ref[:, pos])
        ref[:, 3:7] += mix*(old[:, 3:7]-ref[:, 3:7])
        ref[:, 3:7] /= np.linalg.norm(ref[:, 3:7], axis=1, keepdims=True)
        # Retain the root curve around the strike for the cubic half-tick
        # clearance checks. Shoulder adaptation is unchanged inside ±100 ms.
        retain, dr = _fade(np.abs(t), .16, .30)
        delta_root = ref[:, :10]-old[:, :10]
        ref[:, :10] = old[:, :10]+retain[:, None]*delta_root
        ref[:, 7:10] += (np.sign(t)*dr)[:, None]*delta_root[:, :3]
        ref[:, 3:7] /= np.linalg.norm(ref[:, 3:7], axis=1, keepdims=True)
        # Body-frame angular velocity from the new quaternion curve.
        quat = ref[:, 3:7]
        dq = np.gradient(quat, .02, axis=0)
        ref[:, 10:13] = 2.*(quat[:, :1]*dq[:, 1:]-dq[:, :1]*quat[:, 1:]
                            - np.cross(quat[:, 1:], dq[:, 1:]))
        # A slight wrist-yaw clearance at the turn keeps corrections within
        # the original command bounds, with zero endpoint pose/rate changes.
        u = np.clip((t+.22)/.12, 0., 1.)
        ref[:, 13+30] += .005*64*u**3*(1.-u)**3
        ref[:, 44+30] += .005*192*u**2*(1.-u)**2*(1.-2.*u)/.12
        ref[55:66] = old[55:66]
        ref[:35] = clips[0, 0]
        ref[109:] = clips[0, 0]
        clips[f] = ref
    old_w = _envelopes(t, .50, 1.)
    w[:, 2:] += mix*(old_w[:, 2:]-w[:, 2:])+slope*(old_w[:, :2]-w[:, :2])
    w[:, :2] += mix*(old_w[:, :2]-w[:, :2])
    return clips, w
