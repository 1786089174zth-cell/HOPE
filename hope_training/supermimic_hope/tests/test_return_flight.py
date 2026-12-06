from types import SimpleNamespace

import pytest
import torch

from supermimic_hope.core import task


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("check_net", [True, False])
def test_masked_flight_matches_dense_landing_and_derivatives(device, check_net):
    gen = torch.Generator(device=device).manual_seed(130)
    count = 192
    p = torch.rand((count, 3), generator=gen, device=device) + torch.tensor(
        [0.58, -0.4, 0.8], device=device
    )
    v = torch.randn((count, 3), generator=gen, device=device) + torch.tensor(
        [4.0, 0.0, 2.0], device=device
    )
    v[::7, 2] += 12.0  # include balls still airborne at the integration horizon
    w = 65 * torch.randn((count, 3), generator=gen, device=device)
    inputs = tuple(x.requires_grad_() for x in (p, v, w))
    active = torch.arange(count, device=device) % 3 != 0
    xy, clearance, landed = task._masked_landing(*inputs, active, check_net=check_net)
    if check_net:
        ref_xy, ref_clearance, ref_landed = task.flight_landing(
            *inputs, magnus=0.003992791, net_x=1.95
        )
        torch.testing.assert_close(landed[active], ref_landed[active])
        torch.testing.assert_close(
            clearance[active], ref_clearance[active], atol=2e-5, rtol=2e-5
        )
    else:
        ref_xy = task.flight_landing(*inputs)
        ref_clearance = clearance.detach()
    torch.testing.assert_close(xy[active], ref_xy[active], atol=2e-5, rtol=2e-5)
    weights = torch.randn((count, 3), generator=gen, device=device)
    expected = (
        (torch.cat((ref_xy, ref_clearance[:, None]), 1) * weights).sum(1) * active
    ).sum()
    actual = (torch.cat((xy, clearance[:, None]), 1) * weights).sum()
    for got, ref in zip(
        torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)
    ):
        torch.testing.assert_close(got, ref, atol=3e-5, rtol=2e-4)
        assert torch.count_nonzero(got[~active]) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_window_preserves_contact_reward_critic_targets_and_weighted_gradient(
    device, monkeypatch
):
    batch, horizon = 7, 5
    ball = torch.tensor([0.58, -0.25, 1.3], device=device).expand(batch, horizon + 1, 3)
    normal = torch.tensor([1.0, 0.0, 0.0], device=device).expand_as(ball)
    tape = {
        "tpos": ball,
        "vin": -2 * normal,
        "spin": torch.zeros_like(ball),
        "tts": torch.zeros_like(ball[:, :, 0]),
        "in_hold": torch.zeros_like(ball[:, :, 0]),
        "physical_question": torch.ones_like(ball[:, :, 0]),
    }
    x = torch.arange(batch, device=device)[:, None]
    t = torch.arange(horizon + 1, device=device)[None, :]
    # Mix misses, different contact times, holds and true hits in the same window.
    tape["tts"][(x + t) % 3 == 0] = 0.18
    tape["in_hold"][(x + t) % 5 == 0] = 1
    old = (ball - 0.055 * normal).clone()
    new = ball.clone()
    old[::3, :, 1] += 0.20
    new[::3, :, 1] += 0.20
    velocity = 2 * normal.clone()
    velocity[:, :, 2] = 1.0
    velocity[1::2, :, 0] = 4.0
    velocity[1::2, :, 2] = 3.0
    poses = torch.stack(
        (old, velocity, normal, new, velocity, normal), dim=2
    ).requires_grad_()
    env = SimpleNamespace(dt=0.02, cfg=SimpleNamespace(causal_return_weight=3.0))
    window = list(poses[:, 1:].unbind(1))
    got = task.FourStrokeTask.window_contact_reward(env, window, tape)
    discounts = (
        torch.linspace(0.2, 1.0, got.numel(), device=device)
        .reshape_as(got)
        .requires_grad_()
    )

    def dense(point, v, w, active, *, check_net):
        assert check_net
        return task.flight_landing(point, v, w, magnus=0.003992791, net_x=1.95)

    monkeypatch.setattr(task, "_masked_landing", dense)
    reference = []
    for k, data in enumerate(window, start=1):
        pos = data.unbind(1)
        _, _, quality = task.contacted_return(
            ball[:, k],
            tape["vin"][:, k],
            tape["spin"][:, k],
            tape["tts"][:, k],
            pos[:3],
            pos[3:],
            env.dt,
        )
        reference.append(
            env.dt
            * env.cfg.causal_return_weight
            * (1 - tape["in_hold"][:, k])
            * quality
        )
    ref = torch.stack(reference)
    assert 0 < ref.count_nonzero() < batch * horizon
    torch.testing.assert_close(got, ref, rtol=2e-4, atol=3e-6)
    grad = torch.autograd.grad((got * discounts).sum(), (poses, discounts))
    ref_grad = torch.autograd.grad((ref * discounts).sum(), (poses, discounts))
    assert ref_grad[0].abs().max() > 1e-6
    for optimized, expected in zip(grad, ref_grad):
        torch.testing.assert_close(optimized, expected, rtol=3e-4, atol=4e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_graph_replay_follows_the_new_contact_mask_and_clears_miss_gradients():
    p = torch.tensor([[0.58, -0.25, 1.3]], device="cuda").repeat(16, 1).requires_grad_()
    v = (
        torch.tensor([[4.0, 0.0, 1.0]], device="cuda")
        .expand_as(p)
        .contiguous()
        .requires_grad_()
    )
    spin = torch.zeros_like(p)
    mask = torch.zeros(len(p), dtype=torch.bool, device=p.device)

    def compute():
        xy, clearance, arrived = task._masked_landing(p, v, spin, mask, check_net=True)
        (dv,) = torch.autograd.grad(xy.sum() + clearance.sum(), v)
        return xy, arrived, dv

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = compute()
        for new_mask in (
            torch.ones_like(mask),
            torch.arange(len(mask), device=p.device) % 2 == 0,
            torch.zeros_like(mask),
        ):
            mask.copy_(new_mask)
            graph.replay()
            for actual, expected in zip(outputs, compute()):
                torch.testing.assert_close(actual, expected)
            assert torch.count_nonzero(outputs[2][~mask]) == 0
            if mask.any():
                assert torch.count_nonzero(outputs[2][mask]) > 0
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("device", DEVICES)
def test_revised_window_credits_first_real_contact_and_shapes_a_miss(device):
    cfg = task.TaskCfg(mixed_six_revised=True)
    b, t = 3, 6
    ball = torch.tensor([.58, -.31, 1.23], device=device).expand(b, t, 3)
    aim = torch.tensor([2.55, -.34], device=device).expand(b, t, 2)
    n = torch.tensor([1., 0., 0.], device=device).expand_as(ball)
    v = 2 * n
    zero = torch.zeros(b, t, device=device)
    # The second flight starts in the middle of the imagined window.
    serial = zero.long()
    serial[:, 4:] = 1
    prior = zero.clone()
    prior[1, 1] = 1
    tape = dict(tpos=ball, vin=-2*n, spin=torch.zeros_like(ball), tts=zero, flight_serial=serial,
                return_aim=aim, prior_contact=prior, in_hold=zero, goal_visible=zero+1)
    offset = torch.tensor([0., 0., .40], device=device, requires_grad=True)
    shift = torch.stack((offset*0, offset, offset*0), -1)[:, None]
    poses = torch.stack((ball-.055*n+shift, v, n, ball+shift, v, n), dim=2)
    win = list(poses[:, 1:].unbind(1))
    env = SimpleNamespace(dt=.02, cfg=cfg)
    actual = task.FourStrokeTask.window_contact_reward(env, win, tape)
    seen = prior[:, 1].bool()
    expected = []
    for j, pose in enumerate(win, 1):
        if j > 1:
            seen = seen & (serial[:, j] == serial[:, j-1])
        rack = pose.unbind(1)
        hit, legal, xy, gap = task.contacted_return(ball[:, j], -2*n[:, j], tape["spin"][:, j],
            zero[:, j], rack[:3], rack[3:], .02, physical_details=True)
        reward = task.physical_strike_terms(cfg, hit & ~seen, legal, xy, aim[:, j], gap, zero[:, j], ~seen)
        assert not hit[2] and reward["landing"][2] == 0 and reward["causal_return"][2] == 0
        expected.append(.02 * sum(reward.values()))
        seen = seen | hit
    torch.testing.assert_close(actual, torch.stack(expected))
    assert actual[0, 0] > 0 and actual[0, 1] == 0 and actual[1, 0] == 0 and actual[3, 1] > 0
    grad = torch.autograd.grad(actual.sum(), offset)[0]
    assert torch.isfinite(grad).all() and grad[2] < 0
