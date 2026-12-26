"""Causal correction of a Streaming Planner output, exactly once per visible packet.
No lookup tables indexed by flight, training labels, time, future frames or state.
The fixed coefficients are a train-only low-order fit to paired bank commands.
"""
import torch

PROFILE = 'public_velocity_v1'
COEFF = (
    (-0.13490504456789257, -0.00846479305806595, -0.0011771445442983403, -0.06362361156834745),
    (-0.026632365387016493, 0.007296955264889206, -0.0012778398023410946, -0.0470254005473006),
    (-0.03469259046054404, 0.0016982392240219868, -0.008517103776161475, -0.026330570608013068),
    (0.019683853481988776, -0.0035301697605509864, -0.0008113651518503588, 0.016017364785079452),
    (0.02570690488683904, 0.02825624657455696, -0.0034050835378388643, -0.050933851054969885),
    (-0.04938355524839155, 0.003063489630800336, -0.015121824641339187, -0.03450525081283762),
    (0.0434336983748912, -0.0015656692156102356, -0.00015326546612202024, 0.027514620065206566),
    (0.004139701399531428, 0.001355653413905223, 0.0005094737808771431, -0.0011991843616888812),
    (-0.006539110494107019, 0.004916469785065142, 0.00016764731337736593, -0.02009688430106058),
    (0.04766191393431432, -0.009205404785038097, -0.0002131324023737275, 0.03063631069039897),
    (0.0032688024553755852, -0.0005881333568067824, 0.003076583413495556, 0.0007689550676004836),
    (0.02184883516672902, 0.0008219831774542945, -0.0014461680953041752, 0.01415748254900438),
    (-0.016243770471581848, 0.0020696301329518195, -0.008240532238489811, -0.01330622297993316),
    (0.022889788841388873, 0.0017149558876127385, 0.011171463410708972, 0.01399954675224665),
    (0.027481698513472434, -0.002930021143095691, -0.002364163000730119, 0.03272377299794181),
    (0.02141855474944943, 0.0013251884933273936, -0.0010231046327488042, 0.007991490315782963),
    (-0.027661018764039726, 0.0008685730026450513, 0.0014817616276201959, 0.0020483814222246196),
    (-0.00023000814749897644, 0.0031649783140364116, -0.013742024468634212, -0.0016201883645222401),
    (0.04837965467208309, -0.006663043033068683, 0.005037982113466176, 0.0272589307413392),
    (0.028176502412254147, -0.004733717051002984, 0.024767039297197244, 0.0241874417969155),
    (0.014874084062305332, -0.0024066874449583395, -0.0019747044771103884, 0.020401338677398236),
)

def coefficients(like):
    # Call at setup, outside the captured step.
    return like.new_tensor(COEFF)

def apply(position, velocity, table_y, visible_stream, weights, *, speed=True, face=True):
    """Shapes [N,3], [N,3], [N], [N], [21,4]. Inputs in HOME, metres and m/s."""
    norm = velocity.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
    normal = velocity / norm
    h = position[:, 2]
    features = torch.stack(((h - 1.10) / .25, (position[:, 1] - table_y) / .55,
                            (norm[:, 0] - 2.) / .55, velocity[:, 2] / .75, velocity[:, 1] / .55), 1)
    v = features.clamp(-2.5, 2.5).unbind(1)
    polynomial = torch.stack((torch.ones_like(h), *v, *(a*b for j,a in enumerate(v) for b in v[j:])), dim=1)
    correction = (polynomial[:, :, None] * weights).sum(1)
    # Only a tangent update can rotate the face. Normalisation preserves the separately chosen speed.
    tilt = correction[:, 1:]
    tilt = tilt - normal * (normal * tilt).sum(-1, keepdim=True)
    tilt = tilt * (.18 / tilt.norm(dim=-1, keepdim=True).clamp_min(.18))
    t = ((h - 1.) / .20).clamp(0., 1.)
    blend = (t.square() * (3. - 2. * t))[:, None]
    new_normal = torch.nn.functional.normalize(normal + blend * tilt, dim=1) if face else normal
    new_speed = norm + blend * correction[:, :1].clamp(-.30, .10) if speed else norm
    use = visible_stream & (h > 1.) & (norm[:, 0] > .55) & (norm[:, 0] < 3.20) & (velocity[:, 0] > .5)
    return torch.where(use[:, None], new_speed * new_normal, velocity)
