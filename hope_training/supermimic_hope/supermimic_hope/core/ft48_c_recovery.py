"""Causal two-rate recovery for FT48 training references, optional and off by default.

Only use the preceding executed reference, the standard recovery of that step and
the current teacher plus the same countdown that is already public to the actor.
No access to the next flight's ID, hidden strike time, pose, or final target.
"""
import torch
from .rotations import quat_conj, quat_mul

LEG = (0, 1, 3, 4, 6, 7, 9, 10, 14, 15, 19, 20)
END = 20
RESERVE = .14

def _turn(q, omega):
    return .5 * quat_mul(q, torch.cat((torch.zeros_like(omega[:, :1]), omega), 1))

def _curve(t, budget):
    x = (t / budget).clamp(0., 1.)
    h = (x**3 * (10. + x*(-15. + 6.*x))).clamp(0., 1.)
    rate = 30.*x.square()*(1.-x).square()/budget
    return h, rate

class StepRecovery:
    def __init__(self, n, clips, rest):
        dev = clips.device
        self.rest = rest
        self.clips = clips
        self.previous = rest.expand(n, -1).clone()
        self.age = torch.full((n,), END, device=dev, dtype=torch.long)
        self.tick = torch.zeros_like(self.age)
        self.side = torch.zeros_like(self.age)
        self.lock_age = torch.full_like(self.age, 10)
        self.pending_ref = self.previous.clone()
        self.lower = torch.zeros(31, dtype=torch.bool, device=dev)
        self.lower[list(LEG)] = True

    def reset(self, ids):
        self.lock_age[ids] = 10
        self.pending_ref[ids] = self.rest
        self.age[ids] = END
        self.previous[ids] = self.rest
        self.tick[ids] = 0
        self.side[ids] = 0

    def advance(self, arrivals, k, before):
        # This is called after advancing the OLD clock, before drawing a new row.
        self.age.add_(1).clamp_max_(END)
        if before is not None:
            expired = before['goal_visible'].bool() & (before['obs_tts'] <= RESERVE)
            self.age.masked_fill_(expired, END)
            # -1 first packet unchecked, 0 waiting, 1..9 committed, 10 expired.
            code = before["hand_locked"]
            # After a right step, decide at the first packet only. Do not
            # re-enable if an unknown next action becomes known later.
            veto = (self.side == 6) & (self.lock_age == -1) & (
                ~before["goal_visible"].bool() | (code <= 0) | (code == 4))
            self.age.masked_fill_(veto, END)
            self.lock_age.masked_fill_(veto, 10)
            pending = (self.lock_age <= 0) & (code <= 0) & ~expired
            running = (self.lock_age >= 0) & (self.lock_age < 10) & (code > 0) & ~expired
            self.pending_ref.copy_(torch.where(pending[:,None], before["ref"], self.pending_ref))
            self.lock_age.copy_(torch.where(pending, 0, torch.where(running, self.lock_age+1, 10)))
        if not len(arrivals):
            return
        if before is None:
            self.reset(arrivals)
            return
        code = before['hand_locked'][arrivals]
        prev = before['ref'][arrivals]
        lag = k[arrivals] - 60
        side = torch.where(code == 8, 6, code.long()-1).clamp(0,6)
        # A hand code alone is insufficient. Direct standing IK can carry code 4.
        nominal = self.clips[side, (k[arrivals] - 1).clamp(0, 139)]
        placed = (prev[:, :7] - nominal[:, :7]).abs().amax(1) < 2.e-5
        placed &= torch.where(self.lower, (prev[:,13:44] - nominal[:,13:44]).abs(), 0.).amax(1) < 2.e-5
        good = ((code == 4) | (code == 5) | (code == 6) | (code == 8)) & placed & ((lag == 7) | (lag == 12))
        self.tick[arrivals] = lag.clamp(0, 35)
        self.side[arrivals] = side
        self.age[arrivals] = torch.where(good, 0, END)
        self.previous[arrivals] = prev
        self.lock_age[arrivals] = torch.where(good, -1, 10)

    def compose(self, ref, visible, remaining, code):
        # Pure read. Repeating tape() or resetting unrelated rows cannot advance time.
        veto = (self.side == 6) & (self.lock_age == -1) & (
            ~visible.bool() | (code <= 0) | (code == 4))
        age = torch.where(veto, END, self.age)[:, None]
        t = .02*(age.float()+1.)
        leg_time = torch.full_like(t, .40)
        arm_time = torch.full_like(t, .12)
        until = torch.where(visible.bool(), remaining-RESERVE, 1.).unsqueeze(1)
        budget = (until + t).clamp_min(.02)
        def blend(duration):
            h, v = _curve(t, torch.minimum(duration, budget))
            active = (age < END) & (t + 1.e-6 < duration) & (until > 1.e-6)
            return torch.where(active, h, 1.), torch.where(active, v, 0.)
        h, rate = blend(leg_time)
        a, speed = blend(arm_time)
        old = self.clips[self.side, 60 + self.tick + self.age]
        # Continue old upper body with its initial velocity and ease it towards rest.
        z = (t/.38).clamp_max(1.)
        delta = self.previous[:,13:44]-self.rest[13:44]
        velocity = self.previous[:,44:]
        q = self.rest[13:44]+delta*(1.+2.*z)*(1.-z)**2+.38*velocity*z*(1.-z)**2
        dq = -delta*6.*z*(1.-z)/.38 + velocity*(1.-z)*(1.-3.*z)
        q = torch.where(self.lower, old[:,13:44], q)
        dq = torch.where(self.lower, old[:,44:], dq)
        w = torch.where(self.lower, h, a)
        dw = torch.where(self.lower, rate, speed)
        # Pin the exact endpoint, with the original angular/linear velocity.
        def pose(x, y, u):
            return torch.where(u >= 1., y, torch.lerp(x, y, u))
        def tangent(x, y, dx, dy, u, du):
            return torch.where(u >= 1., dy, torch.lerp(dx, dy, u)+(y-x)*du)
        q0, q1 = old[:,3:7], ref[:,3:7]
        q0 = torch.where((q0*q1).sum(1,keepdim=True)<0., -q0, q0)
        raw = torch.lerp(q0, q1, h)
        norm = raw.norm(dim=1,keepdim=True).clamp_min(1.e-6)
        rot = raw / norm
        dr = tangent(q0,q1,_turn(q0,old[:,10:13]),_turn(q1,ref[:,10:13]),h,rate)
        omega = 2.*quat_mul(quat_conj(rot),dr)[:,1:]/norm
        pos = pose(old[:,:3], ref[:,:3], h)
        vel = tangent(old[:,:3], ref[:,:3], old[:,7:10], ref[:,7:10], h,rate)
        linked = torch.cat((pos, torch.where(h>=1.,q1,rot), vel, torch.where(h>=1.,ref[:,10:13],omega),
                          pose(q,ref[:,13:44],w), tangent(q,ref[:,13:44],dq,ref[:,44:],w,dw)),1)

        # First public style lock after an uncommitted packet can produce another jump.
        # Ease the upper body only. Always keep the legs and original motion ID.
        k = self.lock_age[:,None]
        age_lock = (k.clamp_min(0).float()+1.)*.02
        duration = (age_lock + until).clamp(.02,.20)
        w_l, v_l = _curve(age_lock,duration)
        active = (k >= 0) & (k < 9) & (age_lock + 1.e-6 < duration)
        active &= visible.bool()[:,None] & (code[:,None] > 0)
        start = self.pending_ref[:,13:44]
        rate0 = self.pending_ref[:,44:]
        coast = torch.exp(-age_lock/.04)
        init = start + .04*(1.-coast)*rate0
        shift = pose(init, linked[:,13:44], w_l)
        speed = tangent(init,linked[:,13:44],rate0*coast,linked[:,44:],w_l,v_l)
        mask = active & ~self.lower
        return torch.cat((linked[:,:13], torch.where(mask,shift,linked[:,13:44]),
                          torch.where(mask,speed,linked[:,44:])),1)
