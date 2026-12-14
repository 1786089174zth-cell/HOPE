"""Read a hash-pinned, train-only expansion of the public six-stroke flight recordings."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import mixed_six
from .causal_stream import FIRST_PACKET_POSITION_MARGIN_M, coherent_two_packet_enabled


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ExpandedFlights:
    def __init__(self, digest, selector_digest, zone=(), smooth_forehands=False, reachable=False, v11_delta=""):
        base = Path(os.environ.get("HOPE_EXPANDED_PLANNER_BANK", Path.home() / ".cache/hope/planner-flights"))
        path = base / "manifest.json"
        if file_sha(path) != digest:
            raise ValueError(f"Expanded flight manifest differs from the training recipe: {path}")
        meta = json.loads(path.read_text())
        if meta.get("stages", {}).get("receiver") != ("reachable-v8" if reachable else "smooth-v7" if smooth_forehands else None):
            raise ValueError("Expanded flight receiver differs from the recipe")
        if meta.get("coherent_two_packet", False) != coherent_two_packet_enabled():
            raise ValueError("Expanded flight tables use different two-packet rules; rebuild with package_six_flights.py")
        if meta.get("first_packet_position_margin_m") != FIRST_PACKET_POSITION_MARGIN_M:
            raise ValueError("Expanded receiver tables must be rebuilt for the first-packet position margin")
        if (meta["version"] != 2 or meta["selector_sha256"] != selector_digest
                or meta["calibration"] != mixed_six.sha(mixed_six.ASSETS / "contract_v2.json")
                or meta["clock"] != mixed_six.sha(mixed_six.ASSETS / "contract_v3.json")
                or meta["motion"] != mixed_six.sha(mixed_six.ASSETS / "manifest.json")):
            raise ValueError("Expanded flights use a different motion, selector or timing contract")
        if [float(v) for v in meta.get("backhand_zone", [])] != [float(v) for v in zone]:
            raise ValueError("Expanded flights were packed with a different forced-backhand zone; "
                             "rebuild with package_six_flights.py --backhand-zone")
        fields = ("row", "parent", "pos", "cmd", "incoming", "arrival", "parameters", "codes", "tables",
                  "start", "notice", "locks", "contact_offset", "first_side", "revision")
        self.data = {}
        for key in fields:
            path = base / (key + ".npy")
            if file_sha(path) != meta["sha256"][key]:
                raise ValueError(f"Expanded flight data failed verification: {path}")
            self.data[key] = np.load(path, mmap_mode="c", allow_pickle=False)
        if v11_delta:
            from .ft48_v11 import apply_packets
            apply_packets(self.data, digest, v11_delta)
        d = self.data
        rows, parents, codes = d["row"], d["parent"], d["codes"]
        n = len(rows)
        totals = dict(added=164763, parents=67496) if v11_delta else meta["totals"]
        if (n != totals["added"] or len(np.unique(parents)) != totals["parents"]
                or len(np.unique(rows)) != n
                or any(len(x) != n for x in d.values()) or ((parents * 2654435761 % 2**32) % 5 == 0).any()
                or codes.ndim != 2 or ((codes < 0) | (codes > 5)).any() or d["parameters"].shape != (n, 6, 17)):
            raise ValueError("Invalid expanded row identities, split or action labels")
        self.available = np.isfinite(d["parameters"]).all(2)
        if not self.available[np.arange(n)[:, None], codes].all():
            raise ValueError("A public stroke is missing its paired IK teacher")

    def merge_questions(self, bank, raw, family, pairs, params, eligible):
        d = self.data
        if np.intersect1d(raw, d["row"]).size:
            raise ValueError("Expanded training would duplicate an original question")
        combined = np.concatenate((raw, d["row"]))
        order = np.argsort(combined)
        sources = dict(target_position_offset=d["pos"], target_velocity=d["cmd"],
                       incoming_velocity=d["incoming"][:, :3], incoming_spin=d["incoming"][:, 3:],
                       time_to_strike=d["arrival"])
        bank = {k: np.concatenate((v, sources[k].astype(v.dtype, copy=False)))[order] for k, v in bank.items()}
        new_pairs = np.zeros(self.available.shape, dtype=pairs.dtype)
        new_pairs[self.available] = np.arange(len(params), len(params) + self.available.sum())
        params = np.concatenate((params, d["parameters"][self.available]))
        pairs = np.concatenate((pairs, new_pairs))[order]
        family = np.concatenate((family, d["codes"][:, 0]))[order]
        eligible = np.concatenate((eligible, np.ones(len(new_pairs), bool)))[order]
        return bank, combined[order], family, pairs, params, eligible

    def append_replays(self, causal, raw, dt):
        d = self.data
        device = causal.rows.device
        first, n = len(causal.rows), len(d["row"])
        poses, _, ticks, columns = causal.pose_tables.shape
        if d["tables"].shape != (n, poses, ticks, columns):
            raise ValueError("Expanded public packet table differs from the training clock")
        tensor = lambda x: torch.as_tensor(x, device=device)
        ids = np.searchsorted(raw, d["row"])
        np.testing.assert_array_equal(raw[ids], d["row"])
        tables = torch.empty((poses, first+n, ticks, columns), device=device, dtype=causal.pose_tables.dtype)
        tables[:, :first] = causal.pose_tables
        style_leads = torch.empty((poses, first+n), device=device)
        style_leads[:, :first] = causal.style_leads
        ticks_t = torch.arange(ticks, device=device)
        for start in range(0, n, 1024):
            sl = slice(start, min(n, start + 1024))
            dest = slice(first+sl.start, first+sl.stop)
            arr = d["tables"][sl].transpose(1, 0, 2, 3)
            if not np.array_equal(arr[:, :, 0, 10].T, d["codes"][sl] + 1):
                raise ValueError("Expanded packet table and certified stroke differ")
            tables[:, dest] = tensor(arr)
            earliest = torch.where(tables[:, dest, :, 10] > 0, ticks_t, -1).amax(-1)
            style_leads[:, dest] = torch.where(earliest >= 0, earliest*dt + tensor(d["contact_offset"][sl]), 0.)
        causal.pose_tables, causal.tables, causal.style_leads = tables, tables[0], style_leads
        causal.raw_rows = np.concatenate((causal.raw_rows, d["row"]))
        causal.pose_lock_leads = torch.cat((causal.pose_lock_leads, tensor(d["locks"].T)), dim=1)
        causal.lock_lead = causal.pose_lock_leads[0]
        extras = dict(rows=ids, notice_lead=d["notice"], contact_offset=d["contact_offset"], start=d["start"],
                      incoming=d["incoming"], intercept=d["pos"], first_side=d["first_side"])
        for key, value in extras.items():
            old = getattr(causal, key)
            setattr(causal, key, torch.cat((old, tensor(value).to(old.dtype))))
        for f in range(6):
            group = d["codes"][:, 0] == f
            causal.pools[f] = torch.cat((causal.pools[f], tensor(first + np.flatnonzero(group))))
            causal.revisions[f] = torch.cat((causal.revisions[f], tensor(first + np.flatnonzero(group & d["revision"]))))
