"""Forced-backhand zone: the selector's forehands near the split at head height become backhands.

Training (StrokeSelector.predict, packet routes, timeline) and the Runner (VerifiedStrokeSelector::code)
must make the same choice for the same public command.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from supermimic_hope.core import mixed_six, verified_strokes
from supermimic_hope.core.causal_stream import FIRST_PACKET_POSITION_MARGIN_M, timeline
from supermimic_hope.core.expanded_flights import ExpandedFlights, file_sha

ZONE = (-0.475, -0.275, 1.0)
HEADER = (Path(__file__).resolve().parents[3] / "a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include")


def selectors():
    digest = mixed_six.sha(verified_strokes.TREE)
    return verified_strokes.StrokeSelector(digest), verified_strokes.StrokeSelector(digest, ZONE)


def public_commands():
    with np.load(mixed_six.FT48) as bank:
        x = np.column_stack((bank["target_position_offset"][:, 1:], bank["target_velocity"])).astype(np.float32)
    rng = np.random.default_rng(17)
    # Dense probes on and around the zone edges, including the exact float32 boundaries.
    probe = x[rng.integers(len(x), size=40000)].copy()
    probe[:, 0] = rng.uniform(-0.60, 0.05, len(probe)).astype(np.float32)
    probe[:, 1] = rng.uniform(0.85, 1.45, len(probe)).astype(np.float32)
    edges = probe[:600].copy()
    edges[:200, 0], edges[200:400, 0], edges[400:, 1] = np.float32(ZONE[0]), np.float32(ZONE[1]), np.float32(ZONE[2])
    return np.concatenate((x, probe, edges))


def in_zone(x):
    lo, hi, z = (np.float32(v) for v in ZONE)
    return (x[:, 0] >= lo) & (x[:, 0] <= hi) & (x[:, 1] >= z)


def test_zone_only_turns_forehands_into_backhands():
    plain, zoned = selectors()
    x = public_commands()
    before, after = plain.predict(x), zoned.predict(x)
    inside = in_zone(x)
    np.testing.assert_array_equal(after[~inside], before[~inside])
    np.testing.assert_array_equal(after[inside & (before % 2 == 1)], before[inside & (before % 2 == 1)])
    assert (after[inside] % 2 == 1).all()
    np.testing.assert_array_equal(zoned.predict(x, zone=False), before)
    changed = np.flatnonzero(after != before)
    assert len(changed) > 1000
    mirrored = x[changed].copy()
    mirrored[:, 0] = np.float32(2 * ZONE[1]) - mirrored[:, 0]
    expected = plain.predict(mirrored)
    np.testing.assert_array_equal(after[changed], np.where(expected % 2 == 0, 1, expected))
    assert set(np.unique(after[changed])) <= {1, 3, 5}


@pytest.mark.parametrize("zone", [(0.1, 0.0, 1.0), (0.0, 1.0), (0.0, float("nan"), 1.0), (0.0, 0.1, 1.0, 2.0)])
def test_invalid_zone_is_rejected(zone):
    with pytest.raises(ValueError, match="verified_backhand_zone"):
        verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.TREE), zone)


def test_streamed_flight_in_zone_locks_a_backhand():
    plain, zoned = selectors()
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    x = public_commands()
    target = np.flatnonzero(in_zone(x) & (plain.predict(x) % 2 == 0) & (x[:, 0] < -0.30))[0]
    events = np.zeros((6, 17))
    events[:, 0], events[:, 4], events[:, 13] = np.arange(6) * .04, .60, 1
    events[:, 6:8] = x[target, :2] + [cfg["home_y"], -cfg["table_z"]]
    events[:, 14:17] = x[target, 2:]
    for selector, hand in ((plain, 1), (zoned, -1)):
        seq = timeline(events, cfg, ticks=40, early_prepare=True, routes=selector.packet_routes(events, cfg))
        locked = seq[seq[:, 8] != 0]
        assert len(locked) and (locked[:, 8] == hand).all()
        code = int(seq[-1, 10])
        assert code and (code % 2 == 1) == (hand > 0)


def test_expanded_bank_must_match_zone(tmp_path, monkeypatch):
    meta = dict(version=2, coherent_two_packet=False, first_packet_position_margin_m=FIRST_PACKET_POSITION_MARGIN_M,
                selector_sha256="tree", calibration=mixed_six.sha(mixed_six.ASSETS / "contract_v2.json"),
                clock=mixed_six.sha(mixed_six.ASSETS / "contract_v3.json"),
                motion=mixed_six.sha(mixed_six.ASSETS / "manifest.json"), backhand_zone=list(ZONE))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(meta))
    monkeypatch.setenv("HOPE_EXPANDED_PLANNER_BANK", str(tmp_path))
    monkeypatch.delenv("HOPE_COHERENT_TWO_PACKET", raising=False)
    with pytest.raises(ValueError, match="forced-backhand zone"):
        ExpandedFlights(file_sha(manifest), "tree")
    with pytest.raises(ValueError, match="forced-backhand zone"):
        ExpandedFlights(file_sha(manifest), "tree", (-0.5, -0.275, 1.0))
    with pytest.raises((FileNotFoundError, KeyError)):  # zone accepted: the loader goes on to the absent arrays
        ExpandedFlights(file_sha(manifest), "tree", ZONE)


PROBE = r"""
#include <cstdio>
#include <vector>
#include "a3_pingpong/pp_verified_stroke_selector.hpp"
int main(int argc, char** argv) {
  std::FILE* f = std::fopen(argv[1], "rb");
  long n, m; double zone[3];
  std::fread(&n, sizeof n, 1, f); std::fread(&m, sizeof m, 1, f); std::fread(zone, sizeof zone, 1, f);
  std::vector<double> nodes(n), x(5 * m);
  std::fread(nodes.data(), sizeof(double), n, f); std::fread(x.data(), sizeof(double), 5 * m, f);
  std::fclose(f);
  a3_pingpong::VerifiedStrokeSelector s;
  s.load(nodes);
  if (argc > 3 && argv[3][0] == 'v') s.set_adaptive(true);
  else if (argc > 3) s.load_backhand_zone(std::vector<double>(zone, zone + 3));
  if (argc > 3 && argv[3][0] == 'v' && argv[3][1] == '8') s.set_reachable(true);
  std::FILE* out = std::fopen(argv[2], "wb");
  for (long i = 0; i < m; ++i) {
    const int c = s.code(x[5*i], x[5*i+1], x[5*i+2], x[5*i+3], x[5*i+4]);
    std::fwrite(&c, sizeof c, 1, out);
  }
  std::fclose(out);
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("zoned", [False, True, "v6", "v8"])
def test_runner_selector_matches_training(tmp_path, zoned):
    plain, zone_selector = selectors()
    selector = zone_selector if zoned else plain
    if zoned == "v6":
        selector = verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.ADAPTIVE_TREE))
    if zoned == "v8":
        selector = verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.REACHABLE_TREE))
    # The Runner receives the values that the ONNX metadata strings carry.
    nodes = np.array(selector.metadata_nodes().split(","), dtype=np.float64)
    zone = np.array(zone_selector.metadata_zone().split(","), dtype=np.float64)
    x = public_commands()
    source, binary, data, result = (tmp_path / n for n in ("probe.cpp", "probe", "in.bin", "out.bin"))
    source.write_text(PROBE)
    subprocess.run(["g++", "-std=c++17", "-O2", f"-I{HEADER}", str(source), "-o", str(binary)], check=True)
    with data.open("wb") as f:
        np.array([len(nodes), len(x)], np.int64).tofile(f)
        zone.tofile(f)
        nodes.tofile(f)
        x.astype(np.float64).tofile(f)
    subprocess.run([str(binary), str(data), str(result)] + ([zoned if isinstance(zoned, str) else "zone"] if zoned else []), check=True)
    np.testing.assert_array_equal(np.fromfile(result, np.int32), selector.predict(x) + 1)


def test_adaptive_boundaries():
    selector = verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.ADAPTIVE_TREE))
    x = public_commands()
    high, low = verified_strokes.preferred_zones(x)
    family = selector.predict(x)
    assert high.any() and low.any()
    assert (family[high] % 2 == 1).all()
    assert (family[low] % 2 == 0).all()
    with pytest.raises(ValueError):
        verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.ADAPTIVE_TREE), ZONE)


def adaptive_timeline(codes, deadline, gap=False):
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    events = np.zeros((len(codes), 17))
    events[:, 0] = np.arange(len(codes)) * .02
    events[:, 4] = deadline
    events[:, 6] = cfg["home_y"] - .41
    events[:, 7] = 1.15 - cfg["table_z"] + .001*np.arange(len(codes))
    events[:, 14] = 1.7
    routes = np.tile(np.array(codes)[:, None, None] - 1, (1, len(cfg["radius_m"]), 5))
    routes[:, :, -1] = 1  # vertical ambiguity
    ids = np.arange(len(codes)) + 1
    if gap:
        ids[-1] += 1
    return timeline(events, cfg, ticks=65, early_prepare=True, routes=routes, revision_ids=ids)


def test_adaptive_holds_stroke_but_updates_point_and_resets_on_gap():
    codes = [1, 2, 1, 2, 2, 2]
    seq = adaptive_timeline(codes, .95)
    assert seq[2:8, 11].tolist() == [1, 1, 1, 1, 1, 2]
    assert np.all(np.diff(seq[2:8, 2]) > 0)
    assert (seq[2:8, 8] == 0).all()
    assert adaptive_timeline(codes, .95, gap=True)[7, 11] == 1
    assert seq[-1, 10] == 2


@pytest.mark.parametrize("start,expected", [(4, 2), (5, 1), (3, 3), (6, 6)])
def test_adaptive_late_first_packet_commits_immediately(start, expected):
    seq = adaptive_timeline([start], .28)
    assert seq[1, 9] == 0
    assert seq[2, 10] == expected
    assert (seq[2:, 10] == expected).all()


def smooth_timeline(codes, lead, narrow=True, wide=True, ambiguous=True):
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    cfg["smooth_forehands"] = True
    events = np.zeros((len(codes), 17))
    events[:, 0] = np.arange(len(codes)) * .02
    events[:, 4] = lead + .04
    events[:, 6] = cfg["home_y"] - .41
    events[:, 7] = .27 + .001*np.arange(len(codes))
    events[:, 14] = 1.7
    routes = np.tile(np.array(codes)[:, None, None] - 1, (1, len(cfg["radius_m"]), 7))
    if ambiguous:
        routes[:, :, 4] = (routes[:, :, 0]+1) % 2
    routes[:, :, 5] = narrow
    routes[:, :, 6] = wide
    return timeline(events, cfg, ticks=55, early_prepare=True, routes=routes)


def test_spatial_band_rejects_persistent_jitter_without_freezing_position():
    seq = smooth_timeline([1]+[2]*7, .58, False, False)
    assert (seq[2:10, 11] == 1).all()
    assert np.all(np.diff(seq[2:10, 2]) > 0)
    assert smooth_timeline([1, 2, 2, 2], .58, True, False)[5, 11] == 2


def test_prepared_stroke_needs_wider_crossing_and_an_extra_vote():
    codes = [1]*6+[2]*4
    assert smooth_timeline(codes, .60, True, False)[11, 11] == 1
    assert smooth_timeline(codes, .60)[8:12, 11].tolist() == [1, 1, 1, 2]
    assert smooth_timeline([1]*6+[3]*4, .60, False, False)[8:12, 11].tolist() == [1, 1, 1, 3]


def test_v7_early_clear_and_late_first():
    clear = smooth_timeline([1]*3, .85, ambiguous=False)
    assert clear[3, 8] == 1 and clear[4, 10] == 1
    assert smooth_timeline([5], .24)[2, 10] == 1
    assert smooth_timeline([1], .36)[2, 10] == 1


def test_v7_bank_rejects_v6_tables(tmp_path, monkeypatch):
    manifest = tmp_path/"manifest.json"
    manifest.write_text('{"stages": {}}')
    monkeypatch.setenv("HOPE_EXPANDED_PLANNER_BANK", str(tmp_path))
    with pytest.raises(ValueError, match="receiver"):
        ExpandedFlights(file_sha(manifest), "tree", smooth_forehands=True)


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_cpp_preparation_vote_and_spatial_band(tmp_path):
    source = tmp_path/"vote.cpp"
    binary = tmp_path/"vote"
    source.write_text(r"""
#include <cassert>
#include "a3_pingpong/pp_verified_stroke_selector.hpp"
using a3_pingpong::StrokeVote;
int main() {
  const auto split = [](double y, double z) { return (y > 0 || z > 1.15) ? 2 : 1; };
  assert(StrokeVote::clears_band(2,.03,1.,.025,split));
  assert(!StrokeVote::clears_band(2,.03,1.,.05,split));
  assert(!StrokeVote::clears_band(1,-.10,1.14,.025,split));
  for (bool wide : {false, true}) {
    StrokeVote v;
    int current = 0;
    for (int i=0; i<10; ++i) {
      current = v.update(i<6 ? 1 : 2, current, .6-.02*i, -.41, 1.03+.001*i,
                         i+1, .02*i, true, true, wide);
      assert(current == ((i == 9 && wide) ? 2 : 1));
    }
  }
}
""")
    subprocess.run(["g++", "-std=c++17", f"-I{HEADER}", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_reachable_votes_separate_public_hand_and_style_and_break_on_deadline_jump():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    cfg.update(smooth_forehands=True, reachable=True)
    events = np.zeros((6, 17))
    events[:, 0] = np.arange(6)*.02
    events[:, 4] = [.95, .98, .98, .98, .98, .98]
    events[:, 6] = cfg["home_y"]-.41
    events[:, 7] = .27
    events[:, 14] = 1.7
    routes = np.full((6, len(cfg["radius_m"]), 7), 4)
    seq = timeline(events, cfg, ticks=9, early_prepare=True, routes=routes)
    assert not seq[:4, 8].any()
    assert seq[4, 8] == 1 and seq[4, 11] == 1 and seq[4, 10] == 0
    assert seq[5, 10] == 5
    assert (seq[5:, 10] == 5).all()


def test_reachable_learns_both_hands_inside_old_override():
    x = public_commands()
    selector = verified_strokes.StrokeSelector(mixed_six.sha(verified_strokes.REACHABLE_TREE))
    _, low = verified_strokes.preferred_zones(x)
    assert set(selector.predict(x[low]) % 2) == {0, 1}
