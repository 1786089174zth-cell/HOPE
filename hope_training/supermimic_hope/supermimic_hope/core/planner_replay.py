"""Replay measured FT48 packet changes on top of a sampled four-stroke question."""

import csv
import hashlib
import math
from collections import defaultdict

import numpy as np
import torch


def packet_table(events, dt, max_ticks):
    """Events are (publication time, xyz, requested velocity, strike time), in revision order."""
    first, last = events[0], events[-1]
    # The training question supplies the physical target. Transfer only the changes
    # relative to the last applied field command, which is an estimate, not ball truth.
    target = last[1:]
    first_tick = math.floor((target[-1] - first[0]) / dt + 1e-6)
    if not 1 <= first_tick <= max_ticks:
        return None
    table = np.empty((max_ticks + 1, 7), dtype=np.float32)
    accepted = first[1:].copy()
    table[:] = accepted - target
    next_revision = 1
    for ticks in range(first_tick, -1, -1):
        now = target[-1] - ticks * dt
        end = next_revision
        while end < len(events) and events[end][0] <= now + 1e-7:
            end += 1
        # Runner samples the latest available revision once per control tick.
        if end > next_revision and accepted[-1] - now >= .04 - 1e-7:
            candidate = events[end - 1][1:].copy()
            candidate[-1] = accepted[-1] + np.clip(candidate[-1] - accepted[-1], -.06, .06)
            accepted = candidate
        next_revision = end
        table[ticks] = accepted - target
    return first_tick, table


class PlannerReplay:
    def __init__(self, root, dt, max_ticks, split, device):
        def read(name):
            with (root / name).open(newline='') as handle:
                return list(csv.DictReader(handle))

        def key(row):
            return row['session'], row['id'], int(row['revision'])

        if split not in ('train', 'heldout'):
            raise ValueError(f'Unknown planner replay split: {split}')
        times = {(r['id'], int(r['revision'])): float(r['publish_lead_ms']) * .001
                 for r in read('validation/revision_steps.csv') if r['policy'] == 'FT48'}
        ft48 = {flight for flight, _ in times}
        # FT48 flights with a single packet also belong to this session.
        velocities = {key(r): [float(r[n]) for n in ('vx', 'vy', 'vz')]
                      for r in read('validation/command_changes.csv') if r['valid'] == '1'}
        packets = defaultdict(dict)
        for r in read('replay/replay.csv'):
            k = key(r)
            if k in velocities:
                packets[k[:2]][k[2]] = ([float(r[n]) for n in ('px', 'py', 'pz')]
                                        + velocities[k] + [float(r['clock'])])
        sessions = {s for s, f in packets if f in ft48}
        tables = [np.zeros((max_ticks + 1, 7), dtype=np.float32)]
        notices = [0]
        first_packets = [np.zeros(7, dtype=np.float32)]
        sides = {1: [], -1: []}
        self.flights = []
        for r in read('validation/execution.csv'):
            session, flight = r['session'], r['flight_id']
            if session not in sessions:
                continue
            heldout = hashlib.sha256(f'{session}/{flight}'.encode()).digest()[0] < 51
            if heldout != (split == 'heldout'):
                continue
            first, last = int(r['first_rev']), int(r['last_applied_rev'])
            source = packets[session, flight]
            if first not in source or last not in source:
                continue
            events = []
            for revision in sorted(source):
                if not first <= revision <= last:
                    continue
                lead = (float(r['first_lead_ms']) * .001 if revision == first
                        else times[flight, revision])
                item = source[revision]
                events.append([item[-1] - lead, *item])
            events = np.asarray(events, dtype=np.float64)
            if not np.isfinite(events).all() or np.any(np.diff(events[:, 0]) < 0):
                continue
            result = packet_table(events, dt, max_ticks)
            if result is None:
                continue
            ticks, table = result
            sides[int(float(r['side']))].append(len(tables))
            self.flights.append((session, flight))
            tables.append(table)
            first_packets.append(events[0, 1:] - events[-1, 1:])
            notices.append(ticks)
        if not all(sides.values()):
            raise ValueError(f'Missing FT48 forecasts for one or both swing sides in {split}')
        self.tables = torch.tensor(np.stack(tables), device=device)
        self.first_tick = torch.tensor(notices, device=device)
        self.notice = self.first_tick * dt
        self.first_packet = torch.tensor(np.stack(first_packets), device=device, dtype=torch.float32)
        self.min_y = torch.minimum(self.tables[:, :, 1].amin(1), self.first_packet[:, 1])
        self.max_y = torch.maximum(self.tables[:, :, 1].amax(1), self.first_packet[:, 1])
        self.sides = {k: torch.tensor(v, device=device) for k, v in sides.items()}

    def draw(self, family, draw, use):
        def index(sign):
            pool = self.sides[sign]
            return pool[(draw * len(pool)).long()]
        selected = torch.where(family % 2 == 0, index(1), index(-1))
        return torch.where(use, selected, 0)
