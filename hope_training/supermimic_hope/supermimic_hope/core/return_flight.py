"""Fixed-shape CUDA flight solve with an on-device launch mask and an exact Warp adjoint."""

import torch
import warp as wp

# Warp must retain every integration step for reverse-mode differentiation.
wp.set_module_options({"max_unroll": 36, "fast_math": False})


@wp.func
def _acceleration(v: wp.vec3, spin: wp.vec3, magnus: float):
    return (
        wp.vec3(0.0, 0.0, -9.81)
        - 0.12453915600992894 * wp.length(v) * v
        + magnus * wp.cross(spin, v)
    )


@wp.kernel
def _land(
    origins: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    spins: wp.array(dtype=wp.vec3),
    active: wp.array(dtype=wp.bool),
    magnus: float,
    check_net: bool,
    results: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    if active[i]:
        p = origins[i]
        v = velocities[i]
        spin = spins[i]
        clearance = float(-1.0)
        landed = bool(False)
        for step in range(36):
            if not landed:
                half = v + 0.015 * _acceleration(v, spin, magnus)
                a = _acceleration(half, spin, magnus)
                v_next = v + 0.03 * a
                p_next = p + 0.015 * (v + v_next)
                if check_net and p[0] < 1.95 and p_next[0] >= 1.95:
                    frac = wp.clamp(
                        (1.95 - p[0]) / wp.max(p_next[0] - p[0], 1e-6), 0.0, 1.0
                    )
                    clearance = wp.lerp(p[2], p_next[2], frac) - 0.9325
                if p_next[2] <= 0.78 and v_next[2] < 0.0:
                    h = wp.max(p[2] - 0.78, 0.0)
                    if wp.abs(a[2]) > 1e-8:
                        root = wp.sqrt(wp.max(v[2] * v[2] - 2.0 * a[2] * h, 1e-12))
                        tau = (-v[2] - root) / a[2]
                    else:
                        tau = h / wp.max(-v[2], 1e-8)
                    tau = wp.clamp(tau, 0.0, 0.03)
                    p_next = p + v * tau + 0.5 * a * (tau * tau)
                    landed = True
                p = p_next
                v = v_next
        results[i] = wp.vec4(p[0], p[1], clearance, float(landed))
    else:
        results[i] = wp.vec4(0.0, 0.0, -1.0, 0.0)


def _vec(tensor):
    return wp.from_torch(tensor, dtype=wp.vec3, requires_grad=False)


class MaskedLanding(torch.autograd.Function):
    """Return landing XY, net clearance and the arrival flag in one contiguous tensor."""

    @staticmethod
    def forward(ctx, origin, velocity, spin, active, magnus, check_net):
        wp.init()
        result = origin.new_empty((len(origin), 4))
        ctx.save_for_backward(origin, velocity, spin, active, result)
        ctx.options = (magnus, check_net)
        wp.launch(
            _land,
            len(origin),
            inputs=[
                _vec(origin),
                _vec(velocity),
                _vec(spin),
                wp.from_torch(active, requires_grad=False),
                magnus,
                check_net,
            ],
            outputs=[wp.from_torch(result, dtype=wp.vec4, requires_grad=False)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(origin.device)),
        )
        return result

    @staticmethod
    def backward(ctx, adj_result):
        origin, velocity, spin, active, result = ctx.saved_tensors
        grads = [torch.zeros_like(t) for t in (origin, velocity, spin)]
        wp.launch(
            _land,
            len(origin),
            inputs=[
                _vec(origin),
                _vec(velocity),
                _vec(spin),
                wp.from_torch(active, requires_grad=False),
                *ctx.options,
            ],
            outputs=[wp.from_torch(result, dtype=wp.vec4, requires_grad=False)],
            adj_inputs=[*map(_vec, grads), None, None, None],
            adj_outputs=[
                wp.from_torch(
                    adj_result.contiguous(), dtype=wp.vec4, requires_grad=False
                )
            ],
            adjoint=True,
            stream=wp.stream_from_torch(torch.cuda.current_stream(origin.device)),
        )
        return (*grads, None, None, None)
