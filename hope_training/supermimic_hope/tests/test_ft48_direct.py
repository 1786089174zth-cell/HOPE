"""Tests for the optional noHOPE-derived FT48 teacher."""
import torch
from supermimic_hope.core.ft48_direct import active_mask, curve, use_direct


def test_reference_endpoints_and_cubic_derivatives():
    lab = torch.tensor([[.25]*10 + [.3]*10 + [.32, 1.5]], dtype=torch.float64)
    rest = torch.zeros(10, dtype=lab.dtype)
    lo, hi = rest-1, rest+1
    t = torch.tensor([.62, .32, .22, .08, 0., -.09, -.6, -.7], dtype=lab.dtype)
    q, v = curve(lab, t, rest, lo, hi)
    assert torch.equal(q[[0,1,6,7]], rest.expand(4,-1))
    assert torch.equal(v[[0,1,6,7]], rest.expand(4,-1))
    torch.testing.assert_close(q[4], lab[0,:10])
    torch.testing.assert_close(v[4], lab[0,10:20])
    eps = 1.e-6
    left = curve(lab, t+eps, rest, lo, hi)[0]
    right = curve(lab, t-eps, rest, lo, hi)[0]
    torch.testing.assert_close(((right-left)/(2*eps))[[2,3,5]], v[[2,3,5]])


def test_commit_required_and_no_delayed_or_reassigned_teacher():
    lab = torch.zeros(12,22)
    lab[:,20] = .4
    lab[10,20] = 0
    family = torch.ones(12,dtype=torch.long)
    original = family.clone()
    family[7] = 3
    hold = torch.zeros(12, dtype=torch.bool)
    hold[8] = True
    public = torch.zeros(12,12)
    public[:,8:11] = torch.tensor([-1.,1.,2.])
    public[4,8] = 1.
    public[5,9] = 0.
    public[6,10] = 0.
    public[7,10] = 4.
    notice = torch.full((12,),.4)
    notice[1] = .36
    stream = torch.arange(12)>=3
    fixed = torch.arange(12)<2
    fixed[9] = True
    ok = active_mask(lab, family, original, stream, fixed, notice, public, hold)
    assert torch.where(ok)[0].tolist() == [0,3,11]
    ref = torch.arange(12*75).reshape(12,75).float()
    joints = torch.arange(10)
    lab[:,:10] = .1
    lab[:,10:20] = -.1
    new = use_direct(ref, torch.zeros(75), joints, -torch.ones(31),
                     torch.ones(31), lab, torch.zeros(12), ok)
    assert torch.equal(new[~ok],ref[~ok])
    torch.testing.assert_close(new[ok,13:23],lab[ok,:10])
    torch.testing.assert_close(new[ok,44:54],lab[ok,10:20])


def test_handoff_gate_rejects_rewind_revisions_and_early_start():
    from types import SimpleNamespace
    from supermimic_hope.core.ft48_direct import handoff_mask
    p = torch.zeros(7,12)
    p[1,8:11] = torch.tensor([-1.,1.,2.])
    p[2,8:12] = torch.tensor([-1.,1.,0.,2.])
    p[3,8:12] = torch.tensor([0.,1.,0.,1.])
    p[4,8:11] = torch.tensor([1.,1.,1.])
    ticks = torch.zeros(6,2,12,dtype=torch.int32)
    ticks[:,1,:9] = 1
    ticks[1,1,9] = 2                 # public side prep at a different posture
    ticks[2,1,9] = 3                 # the common prep is sufficiently close
    ticks[3,1,8] = 4                 # different earlier commitment
    ticks[4,1,8] = 0                 # only 140 ms, label needs 160
    ticks[5,1,5] = 0                 # commitment drops out
    lab = torch.zeros(2,22)
    lab[:,20] = .16
    prep = torch.zeros(2,12,75)
    prep[1,:,19] = .3
    task = SimpleNamespace(v12_ticks=ticks, v12_events=p,
                           causal=SimpleNamespace(rows=torch.arange(2)),
                           professor_labels=lab, professor_count=1,
                           q_family=torch.ones(2,dtype=torch.long), dt=.02,
                           hold_ref=torch.zeros(75), side_ready=prep,
                           common_ready=prep.mean(0))
    allowed = handoff_mask(task)
    assert not allowed[:,0].any()
    assert allowed[:,1].tolist() == [True,False,True,False,False,False]
