"""Four-stroke ping-pong rally task, standalone (no Isaac).

The exogenous side of the HOPE task is reproduced from its data assets and
clocks (``docs/spec`` references are to the Isaac task this mirrors):

* questions: rows of the physical tuple bank whose arm teacher is qualified,
  25% per family (stand/step x forehand/backhand), 35% from the deploy-plane slab;
* reference: the family clip under the preparation time-warp, with the row's
  right-arm adapter blended in around contact; HOLD pose between balls;
* rally clock: startup HOLD, announcement, strike at clip frame 60, recovery,
  next ball from +0.5 s on;
* observation: the deployed 110-D ``hitter_pure`` frame (mocap base pose and the
  announced racket target with their noise models).

Reward and termination follow the paper: BeyondMimic tracking of the reference
(Table A.2) plus the interface's own task reward, here the racket strike terms.
Everything the policy can influence is a differentiable function of the state;
everything else (references, clocks, ball commands) is logged on the tape.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import a3
from .dynamics import NJ, represent
from .fk import Kinematics
from .rotations import quat_exp, quat_from_yaw, quat_mul, quat_to_matrix
from .stroke_window import projected_range_excess
from .tracking import TRACK_WEIGHTS, soft_termination, termination_error, tracking_terms

WBT = Path(__file__).resolve().parents[3] / "whole_body_tracking"
FAMILIES = ("stand_forehand", "stand_backhand", "step_forehand", "step_backhand")
RIGHT_ARM = (13, 18, 22, 24, 26, 28, 30)  # shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw
LEFT_ARM = tuple(a3.JOINTS.index(a3.JOINTS[i].replace("right_", "left_")) for i in RIGHT_ARM)
HEAD = (11, 16)
UPPER_REWARD_TERMS = ("racket_normal", "left_arm", "direct_face")
LOWER_REWARD_TERMS = ("feet_pos", "feet_height", "feet_ori", "root_xy", "feet_station",
                      "root_heading", "feet_heading", "feet_slip", "stance_command",
                      "waist_rest", "direct_waist_roll")
TRACKED = ("pelvis_link", "left_hip_roll_Link", "left_knee_Link", "left_ankle_roll_Link", "right_hip_roll_Link",
           "right_knee_Link", "right_ankle_roll_Link", "torso_Link", "left_shoulder_roll_Link", "left_elbow_Link",
           "left_wrist_yaw_Link", "right_shoulder_roll_Link", "right_elbow_Link", "right_wrist_yaw_Link")
STRIKE_FRAME, LAST_FRAME, NEXT_BALL_FRAME = 60, 139, 85
IDLE_POS, IDLE_VEL, IDLE_TTS, HOLD_TTS = (0.465, -0.5975, 1.11), (1.925, 0.0, 0.65), 1.2, -1.58


@dataclass
class TaskCfg:
    assets: str = "assets/wide_stroke_v26_urdf2_plane058_20261110"
    episode_steps: int = 2000  # 40 s
    # preparation leads per family (minimum T, complete L), seconds
    minimum_lead: tuple[float, ...] = (0.50, 0.60, 0.58, 0.64)
    complete_lead: tuple[float, ...] = (0.58, 0.72, 0.86, 0.96)
    # The deploy plane the bank is named after (strike 0.58 m ahead of the station, 8 cm over the table
    # edge) gets most of the questions since 2026-11-19: at the 0.465 m plane every standard Gate3 ball
    # is struck millimetres from the table edge (docs/returns_20261119.md). Until then 0.35 of (0.50, 0.58).
    plane_probability: float = 0.6
    plane_x: tuple[float, float] = (0.555, 0.58)
    # Late announcements. The bank has no backhand or step question announced less than 0.56 s
    # before the strike, while Gate3 commits about 0.5 s ahead (docs/gate3_20261118.md). With this
    # probability per family a drawn question is announced U(short_notice_min_s, T) before its
    # strike instead; the reference then starts inside the preparation warp.
    short_notice_probability: tuple[float, ...] = (0.0, 0.3, 0.3, 0.3)
    short_notice_min_s: float = 0.46
    # Fast balls. Gate3's Planner commits about 0.1 s after the bounce, so a ball that bounces close
    # to the robot or comes in fast is announced 0.23-0.39 s ahead (tools/gate3/make_scenario.py:
    # fast serves 21/36 legal against 72/72 for slow and medium ones). With this probability, in
    # every family, a question is announced U(rush_notice_s) before its strike.
    # Off by default: 9000 iterations with 0.2 (model_51000) lost returns on slow balls in Gate3 and did not
    # gain any on fast ones (docs/ball_paths_20261118.md); 3000 with 0.3 on U(0.30, 0.46) at the 0.58 plane
    # (model_52000) again returned fewer fast balls than the checkpoint it started from (docs/returns_20261119.md).
    rush_probability: float = 0.0
    rush_notice_s: tuple[float, float] = (0.24, 0.46)
    # Supergate questions. Supergate's offline Planner asks for strokes the bank does not have: announced
    # 0.22-0.40 s ahead (bank: 0.50 s at least), flat and slower (racket 0.8-2.4 m/s within -16..+25 deg of
    # level; bank 1.7-3.2 m/s climbing 18-46 deg), up to 1.42 m high, for balls of 1.8-5.1 m/s that are mostly
    # still rising. ``extra_bank`` is a file of such questions in the bank's format, made by
    # tools/supergate/build_questions.py from the Planner's own targets for launches that are not in the
    # frozen suites (path relative to this package's root). With ``extra_probability`` a question is drawn
    # from it, with its own notice and side (docs/supergate_20261119.md).
    # Their reference is a direct stroke, not a clip: there is no time for a clip's backswing (announced
    # 0.25 s ahead, a forehand's racket was still going back at the strike: 0.2 m/s forward for 1.5 commanded),
    # and with the torso where the stand clips have it the backhand targets are out of the arm's reach. The
    # file carries a strike pose per row, solved from the HOLD pose with the waist and the right arm; the
    # reference goes from HOLD to it on a cubic over the notice, arriving with the strike velocity, and back
    # to HOLD over ``extra_recovery_s``. Legs and root stay in the HOLD reference.
    extra_bank: str = ""
    extra_probability: float = 0.0
    extra_recovery_s: float = 0.6
    # Direct reference where the pose is clamped at a soft joint limit: True = the joint's reference rate is zero
    # there (added with the landing-window teacher), False = it keeps the unclamped path's rate, as ft48_137000
    # was trained (train_ft48.sh sets it).
    direct_rate_zero_at_limit: bool = True
    # Half of these questions are drawn cell by cell: the stroke as the rows have it (a ball's stroke is where it
    # is), then one of its nine cells of incoming speed (slow < 2.5, medium, fast >= 4.0 m/s at the strike) x
    # strike height (low < 1.0, middle, high >= 1.2 m), each as likely as the others, then a row of the cell.
    # Rows alone follow what the launches give: a slow low ball is 1 row in 130 of the stand forehands and a fast
    # one 1 in 4, whatever the size of the bank (main_urdf_2's stationary_reach_v5_coverage does the same).
    # This share of the direct questions is asked without a pose: the world's question alone (target position,
    # racket velocity along the face normal, announcement time). The reference keeps waist and right arm at HOLD,
    # and from the announcement until ``extra_free_after_s`` after the strike nothing scores the upper body
    # against it (body and trunk kernels over pelvis and legs only; ``direct_arm``, ``direct_action``,
    # ``direct_waist_roll`` off): the stroke is the policy's, judged by the strike terms. Afterwards the HOLD
    # reference counts again. Legs, root and left arm of a step row still follow the step clip. A pose is one
    # answer among many, and ours was wrong where it mattered: on the high crossover backhands it asked for a
    # shoulder the joint cannot reach in the time and for none of the trunk roll that does the job (ft30-ft39).
    extra_free: float = 0.0
    extra_free_after_s: float = 0.25
    extra_balance: float = 0.5
    extra_speed_edges: tuple[float, float] = (2.5, 4.0)
    extra_height_edges: tuple[float, float] = (1.0, 1.2)
    # Step strokes among them (rows of family 2 or 3: ``build_questions.py --step-beyond``, the balls beyond
    # the stand strokes' reach). The Planner cannot announce a rally ball earlier than about 0.42 s (it is
    # 0.40-0.53 s from the net to the strike plane; the step clips' legs start 0.56 s before the strike), so the
    # step has to fit the notice: root, legs and left arm follow the step clip with its last
    # ``extra_step_lead_s`` compressed into the notice (the clips' own preparation warp), waist and right arm
    # go from HOLD to the row's strike pose, solved with the pelvis where the clip has it at the strike.
    extra_step_lead_s: float = 0.56
    # With this probability a direct question is announced up to this much earlier than the Planner did.
    # The stroke of a ball is decided by where it is, not by how early it is announced (the actor is told
    # neither): before this, direct questions ended at 0.40 s and clip questions began at 0.46 s, and
    # model_74000 stepped for 0% of the balls left of +0.10 m at 0.44 s, 53% at 0.51 s and 100% at 0.60 s.
    extra_notice_stretch: tuple[float, float] = (0.3, 0.30)
    # (probability, lo, hi): with this probability a direct question announced later than U(lo, hi) seconds before
    # its strike is announced then instead. The bank's notice is main's Planner gated at the net: min(0.405 s,
    # net -> strike plane), 0.22-0.30 s for balls faster than 4 m/s. With the packetizer's commit gate ahead of the
    # net (tools/gate3/planner_main81e_commit_gate.patch) the same balls are announced 0.30-0.40 s ahead; the rest
    # of the probability keeps the bank's notice (a ball hit from close to the net cannot be announced earlier).
    extra_notice_floor: tuple[float, float, float] = (0.0, 0.30, 0.40)
    # (probability, lo, hi): with this probability a direct stand question (not a step) is announced U(lo, hi)
    # seconds before its strike, if that is later than its own notice. Main's Planner predicts the bounce of a ball
    # whose spin it does not know as that of a ball without spin; a served ball keeps its speed there, arrives
    # 0.2-0.3 s before the prediction, and the command leaves after the bounce: on the robot (2026-11-21 and
    # 2026-11-23, 705 strokes) 8% had 0.07-0.30 s of notice and landed 20-38% against 73%, the racket 9-23 cm
    # from the target below 0.24 s. The bank ends at 0.22 s (0.04% of its rows below 0.20 s), and ft48 137000
    # with the commit made later in Supergate returns 79 / 68 / 27 / 1% at 0.30 / 0.25 / 0.19 / 0.15 s with the
    # motors at their limit for under 1% of the control steps (tools/real/serves.py).
    extra_notice_late: tuple[float, float, float] = (0.0, 0.12, 0.26)
    # Three terms originally trained on these extra questions. After 1000 iterations with the reference alone (ft19) the racket was
    # in place (15 -> 6 cm) but neither moving (0.4-1.1 m/s along the commanded 1.4-2.2) nor facing the ball
    # (46-66 deg off on forehands): the paper's tracking kernels are 0.3 m / 0.4 rad wide and averaged over 14
    # bodies, so they hardly see the arm, and the strike kernels for velocity and face are flat that far out.
    # ``direct_arm``: the waist and right-arm joints against the reference, two scales (0.5 and 0.15 rad).
    # ``direct_face``: (1 + cos) / 2 of the face against the commanded normal, a slope at any angle (model_59000
    # met 60% of these forehand targets with the other side of the blade). ``direct_drive``: the share of the
    # commanded speed the racket has along the commanded direction, capped at 1 (as ``racket_drive``).
    # Six-stroke v3 also uses face and drive on public strike commands. Its drive score
    # tracks the full velocity vector and supplies a correcting slope while moving backward.
    direct_arm: float = 2.0
    direct_arm_std: tuple[float, float] = (0.5, 0.15)
    direct_face: float = 1.0
    direct_drive: float = 1.0
    # ``direct_action``: the commanded waist and arm targets against the reference a little ahead of it. The only
    # term with a gradient straight into the action, not through the learned dynamics. With the three terms above
    # alone (ft20) the racket still reached the strike 21-55 deg off after 1000 iterations and every test suite was
    # below model_59000.
    # How far ahead: a PD joint following a moving target lags it by kd / kp (0.035 s at the waist yaw, 0.067-0.075 s
    # at shoulder and elbow, 0.10 s at the wrist pitch and yaw), and the command acts a control step after the frame
    # it answers. ``direct_action_joint_lag`` adds kd / kp per joint to ``direct_action_lead_s``. With a flat 0.04 s
    # (up to ft27) the arm stayed behind its reference in proportion to how fast it had to travel: at the strike
    # each shoulder joint was short by 0.08-0.11 s of its mean speed over the notice (model_78000, 9400 strokes),
    # and on the high backhands 0.15-0.34 m right of the centre line, whose pose is 1.8 rad of shoulder roll from
    # HOLD, the racket arrived 5 cm under a reference that was itself on the target: 65-127 of 170 field balls of
    # that kind returned, getting worse by the checkpoint, against 310-318 of 319 of the lower ones beside them.
    direct_action: float = 1.0
    direct_action_std: float = 0.35
    direct_action_lead_s: float = 0.02
    direct_action_joint_lag: bool = True
    # ... and past it by what gravity takes: a PD joint under a steady load sits load / kp short of its command.
    # The bank carries that offset per strike pose (``strike_load``, build_questions.py: 0.25 rad at the shoulder
    # roll with the arm raised) and for HOLD; the command target moves between the two with the pose. Without it
    # the term asked for the command at the pose itself: the policy split the difference, the trunk pitch stayed
    # 0.12-0.13 rad and the raised shoulder 0.06-0.09 rad short in every checkpoint, and the high backhands
    # 0.15-0.34 m right of the centre line were struck with the blade's upper rim, 5.6-6.0 cm low (162 of 170
    # field balls of that kind returned by model_85000, 81 by ft34's model_90000, 0.4 cm apart).
    direct_action_gravity: bool = True
    # A joint whose strike pose is close to its commanded-position limit goes there ahead of the cubic. Close to
    # the limit a PD joint has little left to pull with (kp times what is left of the command range, less gravity
    # and damping), so the last of the way is slow whatever is commanded: on the high crossover backhands (shoulder
    # roll to -2.20 of -2.48, 1.6 rad from HOLD in 0.4 s) every checkpoint followed the cubic, ran into the limit
    # halfway (command at -2.48 for 80% of these strokes 0.12 s before the strike) and struck at -2.04, the racket
    # 6 cm low. With the command at the limit from the announcement on, the same policy (ft35 model_95000) has the
    # joint at -1.94 halfway and -2.25 at the strike, the racket 3.7 cm low. The time of the right shoulder roll
    # is warped, s -> s + c s (1 - s)^2 (same pose and velocity at the strike, 1 + c times the speed at the
    # start), with c growing from 0 at ``extra_front_margin[0]`` rad from the limit to ``extra_front_load`` at
    # ``extra_front_margin[1]``, when it travels more than 0.4-0.8 rad: 16% of the stand backhands of the bank,
    # 4% of the forehands. Only that joint: elbow and wrist yaw end as close to a limit on most forehands and
    # arrive within 0.02 rad of the cubic. 0 switches it off.
    extra_front_load: float = 1.5
    extra_front_margin: tuple[float, float] = (0.50, 0.25)
    # ... and its command is allowed to jump there: before the strike the smoothness terms (``action_rate``,
    # ``action_accel``) count that joint's action at this share, in proportion to the warp. With the warp alone
    # (ft36, 2000 iterations) the command still took half of the notice to reach the limit, its step growing
    # by 0.07 rad a tick (0.07, 0.15, 0.22, 0.27, 0.29 rad): the second difference of a 1.8 rad jump costs
    # two hundred times what that ramp does, and the joint struck at -2.08 for -2.04 before.
    extra_front_smooth: float = 0.1
    # A stroke announced late is urgent for every joint of it. The Planner commits after the net, so a fast ball
    # (4-5.5 m/s) is announced 0.22-0.30 s ahead, and those are most of what Supergate's suites lose: of the
    # forehands announced under 0.30 s 17 of 119 came back, of the backhands 158 of 260, against 93% and 85% from
    # 0.35 s on (ft42 model_119000, main). Not the ball's speed: the same fast balls announced 0.42 s ahead are
    # struck as well as slow ones (85-94% inside 4 cm, 0.8 m/s, 10 deg; 6-24% at 0.26-0.31 s). At the strike the
    # wrist yaw is 0.21-0.26 rad behind its reference (12-14 deg of face), shoulder pitch 0.12, elbow 0.10, and
    # no arm command was at a limit at any tick: the commands ramp, as the shoulder roll's did (the cubic starts
    # from rest, the smoothness terms price a jump). ``extra_urgent_load`` is the time warp of
    # ``extra_front_load`` for waist and right arm, and the same relief from the smoothness terms, growing from
    # nothing at ``extra_urgent_notice[1]`` seconds of notice to full at ``extra_urgent_notice[0]``. 0 is off.
    extra_urgent_load: float = 1.5
    extra_urgent_notice: tuple[float, float] = (0.30, 0.40)
    # ... and the share of the smoothness terms an urgent stroke's joints keep. The terms count raw actions, and
    # an action unit is 0.075 rad at the wrists, 0.2 at the elbow, 0.375 at the shoulder: a 0.8 rad jump of the
    # wrist yaw is 10.7 units, 25 times the price of the same jump at the shoulder. With the relief at 0.4 (ft46,
    # notice 0.28 s) the policy's command for wrist yaw, elbow and shoulder pitch still followed the reference
    # itself tick for tick, not the reference ahead by the joint's lag that ``direct_action`` asks for (wanted
    # -0.63, -0.93, -1.08 rad in the first three ticks; commanded -0.14, -0.22, -0.34), and the joints arrived
    # 0.1 s late.
    extra_urgent_smooth: float = 0.02
    # With the motors' torque capped (``torque_limit``) the cubic HOLD -> strike reference of an urgent stroke is
    # not something the arm can follow: it asks for its largest acceleration on the first tick (1.5 times what
    # a constant push over the same time needs, more with the warp above), and the pose terms then pay the
    # policy for being where the cubic is at every tick of the approach. This share of them (``direct_arm``,
    # ``direct_action``, ``direct_waist_roll``, and the upper bodies in the tracking means) is dropped, in
    # proportion to the urgency, until ``extra_urgent_free_window_s`` before the strike: how the arm gets to
    # the strike pose in the time it has is left to the strike terms and the torque limit. 0 keeps them.
    # Cruise through the strike. The cubic above arrives at the strike still accelerating and the recovery starts
    # braking in the same instant: the strike sits on a cusp of every joint's speed, while the racket terms ask for
    # the commanded velocity along the contact path during ``strike_window_s`` on both sides of it. The policy rounds
    # the cusp: its joint speed at the strike differs from the reference by -(15..25 ms) x the reference's
    # acceleration there (forced-notice probes of ft66 141000 and ft68 145000: old forehand, new forehand and
    # backhand, R2 0.5-0.74 per joint with one constant per joint). That is the steep swing of the old forehand
    # (waist roll / pitch 0.33 / 0.63 rad/s short) and the flat one of ft68's (shoulder yaw 1-3.5 rad/s short).
    # With ``extra_cruise_s`` (forehand, backhand) > 0 the reference of a direct stroke reaches the strike joint
    # velocity that long before the strike, with no acceleration left, keeps it until that long after the strike
    # (strike pose -+ velocity x time) and only then recovers; approach and recovery are quintics. 0 = the cubic.
    extra_cruise_s: tuple[float, float] = (0.0, 0.0)
    # Share of the cruise time the step strokes get (ft69: the forehand's cruise also went to the step forehand, whose
    # waist roll then spent 127 ticks beyond its stop against 77). 0 = stand strokes only.
    extra_cruise_step: float = 1.0
    # Straight through the strike (2026-11-28). A joint velocity that is held carries the racket along an arc: the
    # velocity of the bank's steep stand backhands (commanded elevation above 20 deg) turns up 1.8 deg per 10 ms, 3.0 deg
    # since the steady-face re-solve (tools/supergate/strike_arc.py), and the policies follow: Gate3, real-session balls,
    # ft48 137000 / ft89 159000 0.9-1.5 deg per 10 ms through the strike, main's model14200best 0.0-0.2. The robot's
    # racket is 13-19 ms ahead of its schedule; on the steep commands it is 6-8 deg steeper and 26-37% faster than
    # commanded and the returns fly long (tools/real/elevation_bins.py), which is what the operator's hit scale chases.
    # A bank with ``strike_ddq`` (tools/supergate/strike_straight.py: the joint acceleration that cancels the arc,
    # J ddq = -d/dt(J) dq) makes the cruise a straight line at a constant speed: inside it the reference is
    # strike pose + dq t + ddq t^2 / 2, and the quintics on both sides meet it in position, velocity and acceleration.
    # Used whenever the cruise is on and the bank has it.
    # ft92 (that reference as first built: the acceleration constant over the whole cruise, plain quintic recovery) looked
    # odd to the user, 2026-11-29: the reference's elbow is still accelerating when the cruise ends and the quintic
    # brakes late, so it carries on 0.79 rad past the strike pose against the cubic's 0.23 (the policy: 0.48 against
    # 0.17, elbow peak 4.4 against 3.1 rad/s). ``extra_cruise_taper``: the acceleration is ddq (1 - (t / tc)^4)^2, full
    # at the strike and zero where the cruise ends (the velocity still turns 2.5% of what a held joint velocity gives
    # within 20 ms of the strike, 12% within 30 ms). ``extra_cruise_brake`` c: the recovery is run on the warped clock
    # s + c s (1 - s)^2, 1 + c times as fast at its start, with the same velocity where it joins the cruise: what the
    # joint travels past that point falls by 1 / (1 + c) (0.109 s x its speed for the plain quintic; the cubic had 0.089).
    extra_cruise_taper: bool = False
    extra_cruise_brake: float = 0.0
    extra_urgent_free: float = 0.0
    extra_urgent_free_window_s: float = 0.06
    # The waist roll joint against the reference during a direct stroke, on its own and at a tight scale. A
    # racket 0.55 m from that axis moves 5.5 cm for 0.1 rad of it, and the swinging arm's reaction turns the trunk
    # the other way: the reference asked for -0.06 rad on the high crossover backhands, the joint stayed at +0.01
    # (3.8 of the 5.4 cm the racket was low, ft37 model_99000), the command at its limit for a few ticks only.
    # ``direct_arm`` averages ten joints at 0.15 rad and hardly sees it; the strike terms see it for 0.12 s around
    # the strike, after the command that would have mattered. Bank ``..._roll.npz`` asks for -0.09..-0.23 rad there.
    direct_waist_roll: float = 1.0
    direct_waist_roll_std: float = 0.05
    # The left arm at its reference and at the reference's speed, outside the stroke itself (from
    # ``left_arm_after_s`` after the strike to ``left_arm_before_s`` before the next one, and in every hold).
    # Nothing held its joints: the body terms see where the hand is, which the wrist hardly moves, and a slow
    # drift costs no action rate. With the hand's mass randomized (0.25-1.25 kg) the policy took to trimming
    # with it: over the second after a strike the left wrist bent 30-37 deg and the elbow 10 deg and came back
    # (model_68000, model_74000; 3-6 deg before the randomization), seen on the robot as corrections after the
    # hit. During the stroke the arm stays free to counter the swing (it moves 10-20 deg there, as before).
    # Kernels over the seven joints' rms error (rad) and rms speed error (rad/s).
    # The feet at the reference's own speed (zero in HOLD and in the stand strokes, the clip's in a step), from
    # ``feet_slip_after_stand_s`` after an entry from the official stand (0.265 m between the feet; the policy's
    # stance is 0.45 m, and it slides them out in the second after the 3 s handoff). The position terms let a
    # planted foot creep: on main's stack model_85000 kept sliding the right foot by a centimetre about once a
    # second while it stood (43 cm of path in 17 s for 2.6 cm net; model_59000 17 cm, all of it the stance
    # change), and did the last 2 cm forward of its stance change during the first stroke instead of at the entry.
    # 4 s: the 3 s handoff and the second the stance change takes. With 6 s the first ball of most training
    # episodes (announced 4-6 s after the stand) fell outside the term, and model_91000 still moved its feet
    # 2.6-4.4 cm forward during the first stroke in Gate3.
    feet_slip: float = 1.0
    feet_slip_std: float = 0.08
    feet_slip_after_stand_s: float = 4.0
    # In a hold the two hip-roll commands sit on the joints. How hard the legs press sideways against the floor
    # is a direction no other term sees: the stance stands either way while friction holds. model_59000 held
    # its hip rolls 2-6 mrad from their commands and its feet did not move; model_74000 to model_87000 commanded
    # them 24-30 mrad inwards, and in Gate3's entry replayed (tools/entry_replica.py contact=gate3) the stance
    # crept from 0.45 to 0.41 m in 17 s; on main's stack the right foot slid about a centimetre every second
    # and the weight swung between the feet at 1.5 Hz (the feet "trembling" and the sway in the holds).
    stance_command: float = 1.0
    stance_command_std: float = 0.012
    # The trunk at rest between strokes: the three waist joints at the reference's pose and speed outside the
    # stroke (from ``waist_rest_after_s`` after a strike, when a direct stroke's recovery is over, to
    # ``left_arm_before_s`` before the next). A backhand turns the trunk 35-45 deg and leans it 6-10 deg; in
    # Gate3's holds the waist roll of model_91000 was still moving at 8 deg/s over a 6.7 deg range (model_59000:
    # 3 deg/s, 2.3 deg), seen as the upper body swaying all the time.
    waist_rest: float = 1.0
    waist_rest_std: float = 0.05
    waist_rest_speed_std: float = 0.15
    waist_rest_after_s: float = 0.7
    left_arm: float = 1.0
    left_arm_std: float = 0.2
    left_arm_speed_std: float = 0.4
    left_arm_after_s: float = 0.3
    left_arm_before_s: float = 0.5
    # The keep-out edge of these questions. Supergate's protocol HOME is 0.50 m behind the table edge (strike
    # plane 8 cm over the table); we run it, like everything else since 2026-11-19, with the robot 0.58 m
    # behind the edge (``SUPERGATE_HOME_X=-0.58``), so it is the same edge as ``table_edge_x``.
    extra_table_edge_x: float = 0.58
    # Low balls. Gate3's fixed-HOME serves all arrive 0.82-0.84 m high, below the first percentile
    # of the bank's backhand questions (median 1.03 m). With this probability a question is drawn
    # from the family's rows no higher than ``low_z_max`` (the deploy-plane slab otherwise).
    low_probability: float = 0.25
    low_z_max: float = 0.88
    # ... and this share of them is moved onto the deploy plane (``plane_x``): the bank has no question
    # below 0.98 m there, and Gate3's short low balls at the 0.58 m plane were returned 27 times of 72.
    low_on_plane: float = 0.5
    # The same for the other questions: this share of those not drawn from the plane pool is moved onto
    # the deploy plane. With the station 0.58 m behind the table edge the strike is on the edge (x = 0)
    # and Gate3's standard ball arrives there 0.90-0.92 m high; the plane pool starts at 0.98 m.
    plane_shift: float = 0.5
    # High balls: 8% of the bank's questions are above 1.12 m and they are the weakest height in
    # the simulator (0.95-0.97 against 0.98-0.99). Drawn like the low balls.
    # (0.12 raised that to 0.99 in the simulator, but only in the run that also had the fast balls; off by default.)
    high_probability: float = 0.0
    high_z_min: float = 1.12
    # Wider ball paths: each question's target is moved by U(+-jitter) per axis, so the policy
    # also meets targets between and slightly outside the bank rows (the family boundaries are
    # thin in the bank and Gate3 serves land on them). The teacher's arm adapter is not re-solved.
    target_jitter_pos: float = 0.02
    target_jitter_vel: float = 0.10
    # Side boundaries. Gate3 serves a ball 0.26 m to the right of the station, which the Planner gives
    # to the backhand: the very edge of the backhand questions (first percentile -0.27 m), and with the
    # pelvis still off to the left from the previous step it is 0.30-0.35 m from the robot. Those returns
    # left the table sideways (11 of the 14 lost returns in two 100-ball runs, azimuth off by 12-24 deg).
    # With this probability a question comes from the outer tenth of its family's lateral range and is
    # moved up to ``edge_overreach`` further out, across the boundary to the neighbouring stroke.
    # (0.15 with questions pushed across the boundary did not work; with ``side_consistent`` below it does.)
    edge_probability: float = 0.15
    edge_overreach: float = 0.06
    # Only the forehand/backhand split: stand-forehand questions pushed left across it and stand-backhand
    # ones pushed right (the Planner switches sides at -0.25 m with a 0.04 m hysteresis, so either stroke
    # can be asked for a ball up to 6.5 cm on the other side of the policy's own -0.275 m boundary).
    edge_split_only: bool = True
    # Keep jittered and edge questions inside their own stroke's lateral range (2 mm short of each
    # boundary between neighbouring strokes): step forehand | -0.58 | stand forehand | -0.275 | stand
    # backhand | 0.10 | step backhand. Without it a +-2 cm jitter labelled the same position with both
    # strokes near every boundary, which is where the returns left the table sideways.
    side_consistent: bool = True
    side_bounds: tuple[float, ...] = (-0.58, -0.275, 0.10)
    # rally clock
    immediate_probability: float = 0.35
    next_ball_steps: tuple[int, int] = (0, 80)
    dwell_probability: float = 0.5
    dwell_steps: tuple[int, int] = (125, 275)
    # resets
    stand_probability: float = 0.25
    stand_hold_steps: tuple[int, int] = (200, 300)
    long_hold_probability: float = 0.15
    long_hold_steps: tuple[int, int] = (500, 1000)
    stand_x: tuple[float, float] = (0.03, 0.10)
    stand_yaw: float = 0.3
    # Entry stance. Gate3 enters from the 0.265 m official stand and the feet were found stuck at
    # 0.35 m, a width between the stand and the 0.47 m HOLD reference that a default-stand start
    # never shows. With this probability a stand start begins at a random blend of the two poses.
    stance_blend_probability: float = 0.5
    # Entry handoff. On entering MOTION the Runner cross-fades the official stand controller into
    # the policy over 3 s (PpCommandTransition::BeginImpedance, smootherstep on the two PD torque
    # laws). Without it a stand start hands the policy full authority at once and it learned to
    # throw the feet apart in half a second; under the handoff that became a slow push the floor
    # resisted, and Gate3 was left 0.33 m wide with the trunk rolled 3.5 deg until the first ball.
    # With this probability a stand start runs the handoff (docs/entry_20261118.md).
    entry_handoff_s: float = 3.0
    entry_handoff_probability: float = 0.8
    midstroke_probability: float = 0.5  # reference-state starts placed inside the stroke
    rsi_xy: float = 0.03
    rsi_yaw: float = 0.1
    rsi_joint: float = 0.03
    rsi_lift: float = 0.005
    # Random pushes: at this rate per second an environment's root velocity is kicked by up to these
    # amounts (m/s in x/y and z, rad/s about the vertical). The kick is not something the learned
    # dynamics can predict, so the replay treats it as a window boundary (core/trainer.py).
    push_rate: float = 0.12
    push_xy: float = 0.4
    push_z: float = 0.1
    push_yaw: float = 0.3
    # sensing (uniform half-widths / gaussian std), HOPE recipe
    joint_offset: float = 0.01  # per-env encoder offset: shifts observation and action zero
    noise_gyro: float = 0.2
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5
    mocap_bias: tuple[float, ...] = (0.005, 0.005, 0.003)
    mocap_noise: tuple[float, ...] = (0.003, 0.003, 0.005)
    mocap_rpy_bias: tuple[float, ...] = (0.005236, 0.005236, 0.008727)
    mocap_rpy_noise: tuple[float, ...] = (0.003491, 0.003491, 0.005236)
    # Mocap dropouts. On the robot the motion-capture link occasionally drops, for up to about a second.
    # The Runner then holds the last base pose it applied (position and attitude: in the 110-D contract both
    # come from mocap), so gravity, heading, base position and the target relative to the base all freeze in
    # the observation while gyro, joints and the strike clock stay live. On main (81e606a0c,
    # pp_planner_input.hpp: kBasePoseHoldAfterS 0.02, kBasePoseRescueAfterS 0.5; PpBasePoseHold) the hold
    # lasts until the sample is 0.5 s old, then the Runner leaves MOTION for the PD stand
    # (pp_runner_control.hpp, ObserveMocap) and MOTION is entered again through the entry handoff; the Runner
    # our Gate3 binaries were built from (7990f18c2) held for 1.0 s. The range covers both.
    # At this rate per second an environment's mocap pose freezes for U(mocap_dropout_s).
    mocap_dropout_rate: float = 0.05
    mocap_dropout_s: tuple[float, float] = (0.06, 1.0)
    target_bias: float = 0.003
    target_noise: float = 0.003
    # The Planner's prediction of the strike is off. On the real sessions of 2026-11-21 (tools/real/commit_replay.py)
    # the command sent 0.40 s ahead missed the real ball at the strike plane by 30 ms / 3.3 cm (y) / 3.5 cm (z)
    # (spread; the miss is 6.8 cm in the median), 19 ms / 2.8 / 2.5 cm at 0.25 s, 11-13 ms / 2 / 1.6 cm at
    # 0.10-0.15 s: it predicts through the bounce. Strokes whose contact was 30 ms or more from the commanded
    # time landed 48% (86% within 15 ms). ``target_error`` = (s, m, m) at 0.40 s of notice, scaled by
    # 0.3 + 0.7 * notice / 0.40: what the actor is told (strike time, target y and z) is off by a draw of it for
    # the whole stroke, the rewards keep the true strike. Alone it can only teach the actor to hedge.
    target_error: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # ... unless the command is refined: at U(lo, hi) seconds before the true strike the error is replaced by a
    # draw of ``target_refine_error`` (a Planner that sends the stroke again once it has seen the bounce; the
    # Runner would have to accept it mid-swing: today the target is frozen at engage). (0, 0) = never.
    target_refine_tts: tuple[float, float] = (0.0, 0.0)
    target_refine_error: tuple[float, float, float] = (0.012, 0.020, 0.018)
    # ... or streamed (SMASH, arXiv 2604.01158, Eq. 14: the strike command is observed every step with Gaussian noise
    # whose size shrinks with the time to the strike). ``target_stream_s`` > 0: the error the actor is told is
    # ``target_error`` * s(tts) * z, s(tts) = 0.1 + 0.9 * tts / 0.35 (capped at 0.45 s; the measured sizes: 1 at
    # 0.33-0.40 s, 0.7 at 0.25 s, 0.5 at 0.15 s, 0.4 at 0.10 s, which still holds the 1 cm floor of the measurement)
    # and z a unit Gaussian per stroke and axis that wanders with this correlation time (successive fits share
    # most of their samples: the Planner's error does not jump from tick to tick), plus ``target_stream_white`` of
    # the size as white noise per tick. Needs a Planner that keeps sending the stroke and a Runner that keeps
    # taking it (position, time): today one command is frozen at engage. 0 = one error for the whole stroke.
    target_stream_s: float = 0.0
    target_stream_white: float = 0.2
    # Replace this fraction of questions' announcement clocks and public targets with
    # FT48 field revision sequences. The nominal task and reward retain the sampled ball.
    causal_stream_probability: float = 0.0
    causal_lock_mode: str = "delayed"
    motion_manifest_sha256: str = ""
    mixed_six_revised: bool = False
    # v3 adds provisional strokes, public face/drive targets and high-forehand demonstrations.
    mixed_six_early_prepare: bool = False
    # Relative draw weight of each six-stroke family. Empty keeps the uniform draw and its random stream.
    mixed_six_family_weights: tuple[float, ...] = ()
    # A pinned per-question index restricts the training split to rows with any verified stroke.
    mixed_six_ik_sha256: str = ""
    verified_selector_sha256: str = ""  # v4; empty keeps historical checkpoint behavior
    # (y_lo, y_hi, z_min) in public HOME y / world z: the selector's forehands there become backhands.
    # Shipped to the Runner with the tree. Empty keeps the plain tree.
    verified_backhand_zone: tuple[float, ...] = ()
    # v6 only: five fixed-command notice caps, longest to shortest, plus a face curriculum.
    fixed_notice_weights: tuple[float, ...] = ()
    face_final_std: float = 0.
    face_decay_steps: int = 30000
    adaptive_teacher_sha256: str = ""
    compact_notice_s: float = 0.
    reachable: bool = False
    refined_ik_sha256: str = ""
    short_ready_sha256: str = ""
    timing_ik_sha256: str = ""
    v13_index: str = ""
    v13_region_sha256: str = ""  # public command router, supersedes the coarse V13 cell table
    v13_refit: str = ""
    v13_refit_sha256: str = ""
    v13_fixed_forehand_sha256: str = ""  # training only, fixed full-notice supervised commands
    v13_s3_preview: str = ""  # offline CPU diagnostic only
    teacher_p0_sha256: str = ""
    p0_fixed_velocity: bool = False
    right_bh_trial: str = ""
    step_reach: float = 0.0
    step_reach_std: float = 0.15
    v14_sha256: str = ""  # Offline high backhand and causal public replay bundle
    v13_d_sha256: str = ""  # Opt-in D replay distribution and reference clips
    v13_c_sha256: str = ""  # Opt-in, training reference only
    v13_c_recovery: bool = False
    v13_b_sha256: str = ""  # HOME-plane B certificate set, optional
    v13_right_sha256: str = ""  # right-step and reviewed six-motion overlay
    v13_shadow_sha256: str = ""  # optional, training references only
    v13_whole_preview: bool = False
    v13_mask_actor_radius: bool = False  # Keep the receiver uncertainty, hide it from motor observations only.
    v13_tracking: bool = False
    v13_grip: bool = False
    v13_center: bool = False
    v12_bank: str = ""
    v12_home: str = "mixed"  # Streaming only. Legacy FT48 commands stay in their recorded frame.
    v12_actor_phase_ms: int = 0
    v12_tracking: bool = False
    v12_contact: bool = False
    v12_rally: bool = False
    v11_packets: str = ""
    v11_targets: str = ""
    contact_face_weight: float = 0.
    professor_timing: bool = False  # v10, ordinary forehand clock for 3 and 5
    shared_ik_sha256: str = ""
    shared_forehands: bool = False  # v9 short-clock 3/5 preparation
    smooth_forehands: bool = False  # v7 motion and receiver are a single training contract
    waist_overspeed: float = 0.  # signed reward weight for excess normal speed on a central backhand
    expanded_planner_sha256: str = ""  # train-only, hash of the external verified flight manifest
    ball_proximity: float = 6.0
    stroke_imitation: float = 3.0
    stroke_waist_imitation: float = 0.0  # verified, locked pre-strike yaw/roll/pitch tracking
    ft48_angle_and_action: bool = False  # fixed, certified strokes: angle-only arm imitation and PD target tracking
    causal_contract_sha256: str = ""
    causal_return_weight: float = 3.0
    causal_revision_share: float = 0.15
    planner_replay_probability: float = 0.0
    planner_replay_split: str = "train"
    planner_first_packet_only: bool = False
    # The strike time MOVES during the stroke (2026-11-29). With the Planner's stream the Runner takes every revision of
    # the flight until 0.04 s before the strike. Gate3, the full Monday pipeline, 636 real-session balls (ft48 137000 and
    # ft89 159000 alike): the strike time moves by 20-24 ms (sd) during the last 0.2 s; the final command is within
    # 1-2 cm of the ball, and every remaining loss has the racket 7-13 cm off it. The racket ends 1.4-1.5 cm behind per
    # 10 ms of late shift, along the commanded velocity (2.3 cm would be no reaction at all: the policy absorbs about
    # 37%), and strokes moved earlier by more than 20 ms land 86-87% against 93-95%. A noisy clock over a strike that
    # stays where it was (``target_stream_s``, ft64) leaves that lag unchanged: nothing there has to be caught up with.
    # ``retime_probability`` > 0: with this probability a stroke's strike moves once, ``retime_tts`` (lo, hi) seconds
    # before the NEW strike, by a draw of N(0, ``retime_shift_s``) rounded to control ticks (+ = later), at most
    # ``retime_max_s``. Clock, strike terms and what the actor is told jump to the new time on that tick. The reference
    # does not jump: its phase stays where it was and closes the gap along a smoothstep that ends ``retime_settle_s``
    # before the strike (phase = tts - shift * w(x), w = 3 x^2 - 2 x^3, x from 1 at the revision to 0), so the stroke
    # runs faster (or slower) for a while and arrives with the bank's strike pose and velocity at the new time. The
    # shift is cut so that the phase never runs faster than ``retime_rate`` (1.5 |shift| / span <= rate - 1): a later
    # one is not something a reference can show.
    retime_probability: float = 0.0
    retime_tts: tuple[float, float] = (0.08, 0.24)
    retime_shift_s: float = 0.022
    retime_max_s: float = 0.04
    retime_settle_s: float = 0.02
    retime_rate: float = 1.6
    delay_probability: float = 0.5  # odd environments: one-tick q_des FIFO for the episode
    # reward (per second; Table A.2 plus the strike interface)
    action_rate: float = -0.1
    joint_limit: float = -2.0
    # Command smoothness beyond the paper's rate term (which at -0.1 leaves a 20 Hz, 7 mrad idle
    # chatter free): the second difference of the raw action separates chatter from a fast but
    # smooth swing, and in HOLD the command has no reason to move at all.
    action_accel: float = -5.0
    hold_action_rate: float = -10.0
    # Tighter posture terms (core/tracking.py): feet against the teacher, pelvis height.
    feet_position: float = 1.0
    feet_position_std: float = 0.06
    feet_height: float = 0.5  # the lift of a step: 2 cm short is invisible at the 6 cm position scale
    feet_height_std: float = 0.025
    root_height: float = 0.5
    root_height_std: float = 0.04
    # Flat feet. Nothing scored a foot's orientation at a useful scale (the paper's 0.4 rad kernel over
    # 14 bodies), and in Gate3 the left foot came back from every backhand step toes-up by 12-16 deg,
    # 2 cm off the floor with the heel dragging; the teacher lifts it 4 cm with the sole level.
    # 0.5 removes it (largest toe-up 16 -> 5 deg). At the 0.465 m plane it cost table-edge contacts in Gate3's
    # rapid rally (docs/rally_20261118.md); at the 0.58 m plane there are none.
    feet_flat: float = 0.5
    feet_flat_std: float = 0.15
    # Station keeping. Over a 100-ball Gate3 rally (115 s without a reset; a training episode is 40 s)
    # the feet crept 5-8 cm towards the table and the robot turned 4-6 deg; the racket then clipped
    # the table edge before the ball on backhands (one run: 17 of 100 returns lost). The pelvis and the
    # feet are scored against the reference's world position, and the pelvis against its heading.
    # With them the pelvis stays within 1 cm over 100 balls and the turn drops to 2.6 deg on average (max 6).
    station: float = 0.5
    station_std: float = 0.04
    feet_station: float = 0.5
    feet_station_std: float = 0.05
    heading: float = 0.5
    heading_std: float = 0.08
    # The turn is carried by the feet: after 100 balls both soles pointed 4-5 deg left with the pelvis
    # (model_54000: pelvis 5.4 deg on average, 8 deg at most). The feet's world orientation is scored too.
    feet_heading: float = 0.5
    feet_heading_std: float = 0.10
    strike_window_s: float = 0.12
    racket_position: float = 3.0
    racket_position_std: float = 0.10
    racket_velocity: float = 2.0
    racket_velocity_std: float = 0.6
    racket_normal: float = 1.0
    racket_normal_std: float = 0.2
    # The racket point on the contact path at the scale of the blade (radius 8.5 cm). Between the two position
    # kernels (10 cm and 2 cm) a racket 3-7 cm off earns almost the same wherever it is: the narrow one is gone
    # (0.1 at 3 cm), the wide one changes by 0.17. On the high crossover backhands, where the pose is at the end
    # of the reach, every checkpoint from ft30 to ft38 struck 5.4-6.2 cm low whatever was changed underneath
    # (limit margin, gravity offset, shoulder ahead of its cubic, trunk roll in the pose): with one joint brought
    # up, elbow and pelvis gave the height back for velocity and face. At that distance the ball meets the rim:
    # 81-162 of 170 field balls of that kind returned, on differences of 2 cm.
    racket_blade: float = 2.0
    racket_blade_std: float = 0.045
    # Two-scale strike kernels: this share of each strike weight sits on a narrow Gaussian. The wide
    # one alone is flat near the target (0.95 of its maximum at 2.3 cm), so nothing pulled the
    # racket from "inside the hit tolerance" to the centre of the blade.
    strike_fine_share: float = 0.5
    racket_position_fine_std: float = 0.02
    racket_velocity_fine_std: float = 0.2
    racket_normal_fine_std: float = 0.06
    # Drive: the share of the commanded speed the racket has along the commanded direction, capped
    # at 1. The velocity kernels are flat beyond about 1 m/s of error, which is where a ball announced
    # 0.3 s ahead leaves the racket: it arrived in place (position within 7.5 cm for 67%) but nearly
    # at rest (velocity error 1.9 m/s), a block instead of a stroke. This term has a slope everywhere.
    # Only matters with the fast balls above; off with them.
    racket_drive: float = 0.0
    # Return: where the ball goes. The executed racket velocity and face normal are pushed through the
    # simulator's paddle model with the question's own incoming ball, and the outgoing ball velocity is
    # scored against the one the commanded stroke would give (two scales, like the strike kernels). The
    # separate velocity and normal kernels leave the face 4-13 deg off (0.3-0.5 m at the landing point)
    # nearly free; this term weighs every error by what it does to the ball (docs/returns_20261119.md).
    return_velocity: float = 1.0
    return_velocity_std: float = 0.5
    return_velocity_fine_std: float = 0.15
    # Landing: the same executed stroke flown to table height (``flight_landing``) against the landing
    # of the commanded stroke, which is the Planner's landing target up to its own 0.1 m residual. Two
    # scales again: the wide one pulls a ball that would leave the table back, the narrow one centres it.
    professor_window_landing: bool = False
    legal_virtual_returns: bool = False
    calibrate_streaming_planner: bool = False
    ft166_virtual_landing: bool = False  # Distinct from physical, swept-contact returns.

    landing: float = 2.0
    landing_timing_weight: float = 0.0  # event cost on the executed early/nominal/late trajectory
    mesh_drift_calibration: str = ""
    recovery_weight: float = 0.0  # sustained braking and waist return after the contact window
    landing_timing_drift_m: float = 0.10
    landing_timing_aim_m: float = 0.30
    landing_timing_direct_aim_xy: tuple = ()  # optional station-relative landing for extra banks
    landing_std: float = 0.40
    landing_fine_std: float = 0.12
    # Steady face (2026-11-27). The racket's face direction should not be turning while the ball can arrive. A stroke
    # that swings the forearm about the elbow with a still wrist turns the face at the forearm's rate: ft48 137000 in
    # Gate3 on the real sessions' balls 220 deg/s at the strike (its bank's strike_dq: 230), main's model14200best
    # 65 deg/s (its wrist turns against the arm). A ball 10 ms early or late then meets a face 2.2 deg off against
    # 0.65; the Planner's arrival time is off by 30 ms on the robot. Reward on the rate of the face normal,
    # |omega x n|, inside ``racket_steady_window_s`` of the strike (0 = off; a bank whose strike_dq keeps the face is
    # made by tools/supergate/wrist_velocity.py --steady).
    racket_steady: float = 0.0
    racket_steady_std: float = 2.0  # rad/s
    racket_steady_window_s: float = 0.06
    # Share of the term the step strokes get. ft73 (the term on every stroke and the step backhand's strike_dq re-solved
    # as well) lost the far suite's backhands, 70.2 -> 59.7%, on well-announced balls too; 0 leaves the step strokes
    # as they were.
    racket_steady_step: float = 1.0
    # Table keep-out. The table is not simulated; in Gate3 the blade rim clipped its near edge on
    # the upswing to low balls. Station-relative edge and top (Gate3: station x -0.50, edge 0, top 0.76).
    # ``table_edge_x`` is how far the station is behind the table edge: 0.50 in Gate3's own profile, 0.58 when
    # the robot is placed so that the 0.58 m deploy plane is the table edge (the user's set-up, 2026-11-19).
    table_edge_x: float = 0.58
    table_top_z: float = 0.76
    table_clearance: float = 0.005
    table_keepout: float = -6.0
    table_keepout_std: float = 0.015
    blade_radius: float = 0.085
    # Actuator and joint-range keep-outs: what a stroke may not buy its return with (the user, 2026-11-21:
    # "不要把 reversal 等超限带回来").
    # ``torque_limit``: the PD torque the command asks for at the start of a tick, kp (q_des - q) - kd qd, as a
    # share of the motor's limit; the square of what is above ``torque_limit_margin``, summed over joints. The
    # simulators clamp the torque, so a command far beyond the limit costs nothing there, and the short-notice
    # urgency of ft46/ft47 (smoothness relief on waist and arm) bought its returns that way: in Supergate main
    # 69-75% of the strokes announced under 0.30 s then asked for more than a motor has (median peak 1.17 of
    # the limit, wrist yaw 6 N m and elbow 24 N m first), against 0-7% before. A command riding at the limit
    # moves the joint as fast as one beyond it.
    torque_limit: float = 0.0
    torque_limit_margin: float = 0.8
    # Share of the term the step strokes get (2026-11-27). With the term on every stroke ft83 (-10, margin 0.8) kept the
    # stand strokes and Supergate's far suite but lost Gate3's step scene, 84 -> 64 of 100 (step forehand 22 -> 9 of 30):
    # a step in the rapid sequence needs the torque. 0 prices the stand strokes only.
    torque_limit_step: float = 1.0
    # ``range_keepout``: joints within ``range_keepout_margin`` of their hard range or beyond it (MJCF joint
    # range; the q_des limits are 0.9 of it and ``joint_limit`` is linear and weak past them). Since the bank's
    # poses use the trunk's roll (ft39) the waist roll of every step forehand swung to 0.365 rad against the
    # 0.349 rad stop, the command already at the opposite limit.
    # ``range_keepout_joints``: joint-name fragments the keep-out is confined to (empty: every joint). A margin wider
    # than the q_des limits' own 0.035 rad on every joint (ft53: -12, 0.04) also pushed the ankle rolls off their
    # command limit, where the stance foot of a step rides (344 ticks per 100-ball step scene, inside the range):
    # the left step stopped lifting the foot (30 -> 12 of 31) and far balls fell 73.6 -> 70.0%.
    range_keepout: float = 0.0
    range_keepout_margin: float = 0.02
    range_keepout_lookahead_s: float = 0.0  # project joint travel before scoring the reserve
    range_keepout_std: float = 0.02
    range_keepout_joints: tuple[str, ...] = ()
    # Trunk (pelvis and torso) orientation against the teacher, at a tight scale.
    trunk_upright: float = 0.5
    trunk_upright_std: float = 0.12
    termination_softness: float = 0.05
    direct_window_adapter: str = ""  # direct-bank corrections at specific notice ticks
    window_adapter: str = ""  # optional clip-bank trajectory corrections from build_window_adapter.py


# Official ground-stand PD gains by joint (a3_policy_parameters.hpp, a3_pd_stand_kps / a3_pd_stand_kds; neck 40 / 2).
STAND_KP = dict(waist_yaw=400, waist_roll=500, waist_pitch=500, shoulder_pitch=200, shoulder_roll=200, shoulder_yaw=100,
                elbow=200, wrist_roll=100, wrist_pitch=50, wrist_yaw=50, hip_pitch=1500, hip_roll=400, hip_yaw=300,
                knee=2000, ankle_pitch=500, ankle_roll=500, head_yaw=40, head_pitch=40)
STAND_KD = dict(waist_yaw=4, waist_roll=4, waist_pitch=4, shoulder_pitch=2, shoulder_roll=2, shoulder_yaw=1,
                elbow=1, wrist_roll=1, wrist_pitch=1, wrist_yaw=1, hip_pitch=8, hip_roll=7, hip_yaw=7,
                knee=8, ankle_pitch=5, ankle_roll=5, head_yaw=2, head_pitch=2)


def stand_gains(joints=a3.JOINTS):
    """Official stand ``kp``, ``kd`` in the order of ``joints``."""
    key = lambda n: n.removesuffix("_joint").removeprefix("left_").removeprefix("right_")  # noqa: E731
    return [float(STAND_KP[key(n)]) for n in joints], [float(STAND_KD[key(n)]) for n in joints]


def handoff_weight(elapsed, duration):
    """Weight of the stand controller ``elapsed`` seconds into the entry: 1 -> 0 on a smootherstep."""
    u = (elapsed / max(duration, 1e-9)).clamp(0.0, 1.0)
    return 1 - 10 * u ** 3 + 15 * u ** 4 - 6 * u ** 5


def paddle_contact(v_in, v_racket, normal, spin, radius=0.02, with_spin=False):
    """Outgoing ball velocity of the simulator's paddle model (``PredictPaddleContact`` in
    gate3_ball_contact_model.h, the same model the bank's ``outgoing_velocity`` comes from), batched."""
    n = normal / (normal.norm(dim=-1, keepdim=True) + 1e-9)
    n = torch.where(((v_in - v_racket) * n).sum(-1, keepdim=True) > 0, -n, n)
    rel = v_in + torch.cross(spin, -radius * n, dim=-1) - v_racket
    ns = (rel * n).sum(-1, keepdim=True)
    tan = rel - ns * n
    ts, nsp = tan.norm(dim=-1, keepdim=True), ns.abs()
    e = (0.759 * torch.exp(-0.0441 * nsp)).clamp(0.05, 0.95)
    impulse = torch.minimum(0.52 * ts, 0.5 * (1 + e) * nsp)
    d_tan = -tan * impulse / (ts + 1e-9)
    v_out = v_in - (1 + e) * ns * n + d_tan
    if not with_spin:
        return v_out
    return v_out, spin - torch.cross(n, d_tan, dim=-1) / (2.0 / 3.0 * radius)


def flight_landing(p0, v, w, table_z=0.78, steps=36, dt=0.03, drag=0.12453915600992894, magnus=0.00379260504480258, net_x=None):
    """Where a ball launched from ``p0`` with velocity ``v`` and spin ``w`` comes down to table height
    (ball centre ``table_z``): (B, 2), station-relative like ``p0``. The simulator's flight model
    (quadratic drag, Magnus) on a fixed 30 ms grid with the crossing solved inside its step: accurate to
    about a centimetre, differentiable, and the same error for the two landings a reward compares. The net is
    not modelled: a ball that would hit it just lands short. A ball still in the air after ``steps``
    is taken where it is."""
    g = torch.zeros_like(p0)  # built on the device: nothing may be copied from the host inside a captured update
    g[:, 2] = -9.81
    p, landed, where = p0, torch.zeros_like(p0[:, 0], dtype=torch.bool), p0[:, :2]
    if net_x is not None:
        clearance = torch.full_like(p[:,0], -1.)
    for _ in range(steps):
        half = v + 0.5 * dt * (g - drag * v.norm(dim=-1, keepdim=True) * v + magnus * torch.cross(w, v, dim=-1))
        a = g - drag * half.norm(dim=-1, keepdim=True) * half + magnus * torch.cross(w, half, dim=-1)  # midpoint rule
        v_next = v + a * dt
        p_next = p + 0.5 * (v + v_next) * dt
        if net_x is not None:
            passed = ~landed & (p[:,0] < net_x) & (p_next[:,0] >= net_x)
            frac = ((net_x-p[:,0])/(p_next[:,0]-p[:,0]).clamp_min(1e-6)).clamp(0,1)
            height = torch.lerp(p[:,2],p_next[:,2],frac) - (0.76 + 0.1525 + 0.02)
            clearance = torch.where(passed,height,clearance)
        cross = (~landed) & (p_next[:, 2] <= table_z) & (v_next[:, 2] < 0)
        # inside the step the ball follows p + v tau + a tau^2 / 2: solve its height for the table
        h = (p[:, 2] - table_z).clamp_min(0.0)
        # Bound the inactive square-root derivative for backpropagation through flight,
        # and use the linear solution in a step with negligible vertical acceleration.
        root = (v[:, 2].square() - 2 * a[:, 2] * h).clamp_min(1e-12).sqrt()
        curved = a[:, 2].abs() > 1e-8
        tau = torch.where(curved, (-v[:, 2] - root) / torch.where(curved, a[:, 2], 1.),
                          h / (-v[:, 2]).clamp_min(1e-8)).clamp(0.0, dt)
        where = torch.where(cross[:, None], p[:, :2] + v[:, :2] * tau[:, None] + 0.5 * a[:, :2] * tau[:, None].square(), where)
        landed = landed | cross
        p, v = p_next, v_next
    xy = torch.where(landed[:, None], where, p[:, :2])
    if net_x is not None:
        return xy, clearance, landed
    return xy


def _masked_landing(point, velocity, spin, active, *, check_net):
    """Integrate only active launches. Inactive rows have zero derivative."""
    magnus = 0.003992791 if check_net else 0.00379260504480258
    if point.is_cuda and point.dtype == torch.float32:
        from .return_flight import MaskedLanding

        result = MaskedLanding.apply(point.contiguous(), velocity.contiguous(), spin.contiguous(), active, magnus, check_net)
        return result[:, :2], result[:, 2], result[:, 3] > 0

    rows = active.nonzero().flatten()
    zero = (point[:, :1] + velocity[:, :1] + spin[:, :1]) * 0
    xy = zero.expand(-1, 2)
    clearance = point.new_full((len(point),), -1.)
    landed = torch.zeros_like(active)
    if len(rows):
        inputs = (point[rows], velocity[rows], spin[rows])
        landing, height, arrived = flight_landing(*inputs, magnus=magnus, net_x=1.95)
        if check_net:
            clearance = clearance.index_copy(0, rows, height)
        landed = landed.index_copy(0, rows, arrived)
        xy = xy.index_copy(0, rows, landing)
    return xy, clearance, landed


def contacted_return(ball, incoming, spin, tts, previous, current, dt, *, physical_details=False,
                     impact=None, table_y=-.34, angular=(), landing_info=None):
    """Swept disc contact within one control step and its PPQ004 outgoing flight.
    A smooth legal-landing margin supplies gradient only after a physical face crossing.
    """
    r0, _, n0 = previous
    r1, rv, n1 = current
    accel = -0.124539156 * incoming.norm(dim=-1,keepdim=True)*incoming + 0.003992791 * torch.cross(spin,incoming,dim=-1)
    accel = accel.clone()
    accel[:,2] -= 9.81
    age = (-tts).clamp(-.12,.12)[:,None]
    b0 = ball + incoming*(age-dt) + .5*accel*(age-dt).square()
    b1 = ball + incoming*age + .5*accel*age.square()
    sign = torch.where(((b0-r0)*n0).sum(-1,keepdim=True) < 0,-1.,1.)
    n0, n1 = n0*sign, n1*sign
    d0 = ((b0-r0)*n0).sum(-1)-.02
    d1 = ((b1-r1)*n1).sum(-1)-.02
    alpha = (d0/(d0-d1).clamp_min(1e-6)).clamp(0,1)[:,None]
    if angular:
        # Split the control interval at 10 ms. Use the first crossing and
        # retain differentiable interpolation within the selected half.
        bm = (b0+b1)*.5 - (.125*dt*dt)*accel
        rm = (r0+r1)*.5 + (.125*dt)*(previous[1]-rv)
        nm = torch.nn.functional.normalize(n0+n1,dim=-1)
        dm = ((bm-rm)*nm).sum(-1)-.02
        first = (d0>=0) & (dm<0)
        alpha = torch.where(first, .5*(d0/(d0-dm).clamp_min(1e-6)).clamp(0,1),
                            .5+.5*(dm/(dm-d1).clamp_min(1e-6)).clamp(0,1))
        alpha = alpha[:,None]
        d0, d1 = torch.where(first,d0,dm), torch.where(first,dm,d1)
    normal = torch.nn.functional.normalize(torch.lerp(n0,n1,alpha),dim=-1)
    point = torch.lerp(b0,b1,alpha)
    if angular:
        point = point - .5*dt*dt*alpha*(1-alpha)*accel
    rel = point-torch.lerp(r0,r1,alpha)
    if angular:
        rel = rel - dt*alpha*(1-alpha)*((1-alpha)*previous[1]-alpha*rv+(2*alpha-1)*(r1-r0)/dt)
    tangent = rel-normal*(normal*rel).sum(-1,keepdim=True)
    radial = tangent.norm(dim=-1)
    hit = (d0 >= 0) & (d1 < 0) & (radial <= .085) & (tts.abs() <= .10)
    omega = torch.cross(normal,(n1-n0)/dt,dim=-1)
    if angular:
        # Full wrist angular velocity includes rotation around the face normal.
        omega = torch.lerp(angular[0],angular[1],alpha)
    surface = torch.lerp(previous[1],rv,alpha) + torch.cross(omega,tangent,dim=-1)
    if impact is not None:
        impact.extend((normal, surface))
    vo, wo = paddle_contact(incoming+accel*(age-dt+alpha*dt),surface,normal,spin,with_spin=True)
    net = .58+1.37
    xy, clearance, landed = _masked_landing(point, vo, wo, hit, check_net=True)
    margin = torch.minimum(torch.minimum(xy[:,0]-net,net+1.37-xy[:,0]),.7625-(xy[:,1]-table_y).abs())
    if landing_info is not None:
        landing_info.extend((point, incoming+accel*(age-dt+alpha*dt), spin, surface, normal, clearance, landed, table_y))
    quality = torch.sigmoid(clearance/.025) * torch.sigmoid(margin/.04) * landed
    legal = hit & landed & (clearance>0) & (margin>0)
    if physical_details:
        # Distance to the swept blade (ball radius included). The relative segment
        # closes spatial and temporal misses and supplies gradients before first contact.
        start, end = b0 - r0, b1 - r1
        travel = end - start
        u = (-(start * travel).sum(-1) / travel.square().sum(-1).clamp_min(1e-9)).clamp(0, 1)[:, None]
        relative = start + u * travel
        face = torch.nn.functional.normalize(torch.lerp(n0, n1, u), dim=-1)
        axial = (relative * face).sum(-1)
        rim = ((relative - axial[:, None] * face).norm(dim=-1) - .085).clamp_min(0)
        gap = ((axial.square() + rim.square() + 1e-10).sqrt() - .02).clamp_min(0)
        return hit, legal, xy, gap
    return hit, legal, hit.float()*(.25+.75*quality)


def unplayed_steps(hit, serial, prior):
    """Ticks through the first imagined contact per flight (T,B), seeded by preceding real history."""
    before = hit.long().cumsum(0) - hit.long()
    changed = torch.cat((torch.ones_like(hit[:1]), serial[1:] != serial[:-1]))
    start_count = torch.where(changed, before, 0).cummax(0).values
    already_hit = (serial == serial[:1]) & prior.bool()[None]
    return (before == start_count) & ~already_hit


def physical_strike_terms(cfg, hit, legal, xy, aim, gap, tts, visible):
    error = (xy - aim).square().sum(-1)
    aim_score = torch.exp(-error / cfg.landing_std**2)
    landing = cfg.landing * (legal & hit) * (.5 + .5 * aim_score)
    near = (tts.abs() <= .10) * visible
    proximity = cfg.ball_proximity * near / (1 + (gap / .16).square())
    return dict(landing=landing, causal_return=cfg.causal_return_weight * hit.float(),
                ball_proximity=proximity)


def professor_window_landing(cfg, public_point, v_exe, w_exe, v_cmd, w_cmd, gate, *, table_y=None):
    """NoHOPE's two-width landing similarity, evaluated on the same visible command.

    Both virtual shots leave the public intercept, even if no physical crossing
    occurred. The public strike gate is independent of the physical scorer. Use
    the native fixed-shape GPU path for graph capture and its CPU equivalent.
    """
    active = gate > 0
    point = torch.cat((public_point, public_point))
    guarded = cfg.legal_virtual_returns
    both, clearance, arrived = _masked_landing(
        point, torch.cat((v_exe, v_cmd)), torch.cat((w_exe, w_cmd)),
        torch.cat((active, active)), check_net=guarded)
    if guarded:
        if table_y is None or table_y.shape != gate.shape:
            raise ValueError("Guarded landing requires the actual HOME table centre per row")
        # Same net, Magnus coefficient and open boundaries as contacted_return.
        # Keep virtual rewards separate from the physical scorer and the observation.
        y = torch.cat((table_y, table_y))
        net = .58 + 1.37
        valid = arrived & (clearance > 0) & (both[:, 0] > net) & (both[:, 0] < net + 1.37)
        valid = valid & ((both[:, 1] - y).abs() < .7625)
        exe_ok, cmd_ok = valid.chunk(2)
        gate = gate * (exe_ok & cmd_ok)
    pred, goal = both.chunk(2)
    error = (pred - goal).square().sum(-1)
    fine = cfg.strike_fine_share
    if cfg.ft166_virtual_landing:
        return 4.0 * gate * (0.5 * torch.exp(-error / .40**2) + 0.5 * torch.exp(-error / .07**2))
    value = ((1 - fine) * torch.exp(-error / cfg.landing_std ** 2)
             + fine * torch.exp(-error / cfg.landing_fine_std ** 2))
    return cfg.landing * gate * value


def probe_landing(cfg, original, hit, xy, info, cmd, visible):
    point, vi, spin, surface, normal, clearance, landed, table_y = info
    eligible = hit & (visible > 0)
    # First visible tick with a real contact. Professor dual-width landing kernel
    # adapted to the swept impact point and the previous public velocity.
    # No fly-through credit. No change to any physical counters.
    tn = cmd / (cmd.norm(dim=-1, keepdim=True) + 1e-6)
    ve, we = paddle_contact(vi, surface, normal, spin, with_spin=True)
    vc, wc = paddle_contact(vi, cmd, tn, spin, with_spin=True)
    act = eligible & (cmd.square().sum(-1) > 1e-6)
    both = _masked_landing(torch.cat((point, point)), torch.cat((ve, vc)), torch.cat((we, wc)),
                           torch.cat((act, act)), check_net=False)[0]
    pred, goal = both.chunk(2)
    squared = (pred - goal).square().sum(-1)
    share = cfg.strike_fine_share
    value = (1-share)*torch.exp(-squared / cfg.landing_std**2) + share*torch.exp(-squared / cfg.landing_fine_std**2)
    return torch.where(act, .75 * original + .25 * cfg.landing * value, original)


def _envelope(t, T):
    """Cubic Hermite bump of the arm adapter: value/slope weights of (delta_q, delta_dq)."""
    pre = t < 0
    u = torch.where(pre, (t + T) / T, t).clamp(0.0, 1.0)
    a = torch.where(pre, 3 * u * u - 2 * u ** 3, 1 - 3 * u * u + 2 * u ** 3)
    b = torch.where(pre, (u ** 3 - u * u) * T, u ** 3 - 2 * u * u + u)
    da = torch.where(pre, (6 * u - 6 * u * u) / T, 6 * u * u - 6 * u)
    db = torch.where(pre, 3 * u * u - 2 * u, 3 * u * u - 4 * u + 1)
    inside = (t > -T) & (t < 1.0)
    return [torch.where(inside, x, torch.zeros_like(x)) for x in (a, b, da, db)]


class FourStrokeTask:
    dt = 0.02

    def __init__(self, sim, cfg: TaskCfg | None = None, seed: int = 0):
        self.sim, self.cfg = sim, cfg or TaskCfg()
        cfg, dev, N = self.cfg, sim.device, sim.N
        self.N, self.device = N, dev
        f32 = dict(dtype=torch.float32, device=dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed + 1)
        self.causal = None
        if not 0 <= cfg.causal_revision_share <= 1:
            raise ValueError("causal_revision_share must be in [0,1]")
        if not 0 <= cfg.causal_stream_probability <= 1:
            raise ValueError("causal_stream_probability must be in [0,1]")
        if cfg.causal_stream_probability and (cfg.planner_replay_probability or cfg.extra_probability
                                               or max(cfg.target_error) or cfg.retime_probability):
            raise ValueError("Causal native replay owns its target, bank row and clock")
        self.planner_replay = None
        if not 0 <= cfg.planner_replay_probability <= 1:
            raise ValueError("planner_replay_probability must be in [0, 1]")
        if cfg.planner_replay_probability:
            from .planner_replay import PlannerReplay
            if max(cfg.target_error) or cfg.retime_probability:
                raise ValueError("FT48 replay supplies its own position and deadline changes")
            self.planner_replay = PlannerReplay(a3.REPO / "research/return_planner/20261130-spin",
                                                self.dt, STRIKE_FRAME, cfg.planner_replay_split, dev)
            self.planner_trace = torch.zeros(N, device=dev, dtype=torch.long)
        self.kin = Kinematics(sim.model, a3.JOINTS).to(dev)
        self.track = torch.tensor(self.kin.index(TRACKED), device=dev)  # device index: capture-safe
        self.feet = torch.tensor([TRACKED.index(n) for n in a3.FEET], device=dev)  # positions inside ``track``
        self.trunk = torch.tensor([TRACKED.index("pelvis_link"), TRACKED.index("torso_Link")], device=dev)
        # tracked bodies above the waist (1) and below (0): what a stroke without a pose leaves unscored
        self.upper = torch.tensor([float(n == "torso_Link" or "shoulder" in n or "elbow" in n or "wrist" in n) for n in TRACKED], device=dev)
        self.wrist = self.kin.names.index("right_wrist_yaw_Link")
        site = sim.model.site(a3.RACKET_SITE)
        if sim.model.body(int(site.bodyid[0])).name != "right_wrist_yaw_Link":
            raise ValueError("racket site must be mounted on right_wrist_yaw_Link")
        self.racket_offset = torch.tensor(site.pos, **f32)
        # Points that must stay clear of the table, in the wrist frame: eight on the blade rim (the
        # blade lies in the wrist x-z plane, its normal is +-y), the handle end and the hand.
        angle = torch.arange(8, **f32) * (math.pi / 4)
        rim = torch.stack((torch.cos(angle), torch.zeros(8, **f32), torch.sin(angle)), -1) * cfg.blade_radius
        self.keepout_local = torch.cat((self.racket_offset[None] + rim, torch.tensor(
            [[0.060, 0.019, -0.095], [0.0, 0.0, 0.0]], **f32)))
        # --- action contract -------------------------------------------------------------
        self.default_q = torch.tensor(a3.DEFAULT_Q, **f32)
        self.scale = torch.tensor(a3.ACTION_SCALE, **f32)
        self.soft_lo, self.soft_hi = torch.tensor(a3.QDES_LO, **f32), torch.tensor(a3.QDES_HI, **f32)
        # motor torque limits and hard joint ranges, deploy joint order (TaskCfg.torque_limit, range_keepout)
        self.effort = torch.tensor([float(sim.model.actuator(n + "_pd").forcerange[1]) for n in a3.JOINTS], **f32)
        hard = [sim.model.joint(n).range for n in a3.JOINTS]
        self.hard_lo, self.hard_hi = torch.tensor([float(r[0]) for r in hard], **f32), torch.tensor([float(r[1]) for r in hard], **f32)
        self.active = torch.ones(NJ, **f32)
        self.active[list(HEAD)] = 0.0
        self.keepout = self.active * torch.tensor(
            [float(not cfg.range_keepout_joints or any(k in n for k in cfg.range_keepout_joints)) for n in a3.JOINTS], **f32)
        self.arm = torch.tensor(RIGHT_ARM, device=dev)
        self.left_arm = torch.tensor(LEFT_ARM, device=dev)
        self.hip_roll = torch.tensor([a3.JOINTS.index(f"{side}_hip_roll_joint") for side in ("left", "right")], device=dev)
        self._stroke_cols = torch.zeros(13 + 2 * NJ, dtype=torch.bool, device=dev)  # state columns of the stroke joints
        for j in (2, 5, 8) + RIGHT_ARM:
            self._stroke_cols[13 + j] = self._stroke_cols[13 + NJ + j] = True
        self.stroke_joints = torch.tensor((2, 5, 8) + RIGHT_ARM, device=dev)  # waist yaw/roll/pitch and the right arm
        offset = (torch.rand(N, NJ, generator=self.gen, **f32) * 2 - 1) * cfg.joint_offset
        self.q0 = self.default_q[None] + offset  # per-env action zero and joint_pos observation origin
        # --- clips -> reference states ----------------------------------------------------
        from . import mixed_six
        assets = WBT / cfg.assets
        self.mixed_six = assets.resolve() == mixed_six.ASSETS
        self.revised = cfg.mixed_six_revised
        self.early_prepare = cfg.mixed_six_early_prepare
        if self.early_prepare and not self.revised:
            raise ValueError("Early preparation requires the revised six-stroke task")
        if self.revised and not self.mixed_six:
            raise ValueError("The revised six-stroke contract requires the mixed FT48 assets")
        if cfg.mixed_six_ik_sha256 and not self.mixed_six:
            raise ValueError("Six-stroke IK eligibility requires the mixed FT48 assets")
        self.family_names = mixed_six.NAMES if self.mixed_six else FAMILIES
        self.family_count = len(self.family_names)
        if self.mixed_six and (not cfg.causal_stream_probability or cfg.window_adapter or cfg.extra_probability):
            raise ValueError("The mixed six-stroke recipe uses FT48 source rows and native Planner replay")
        if any(len(x) != self.family_count for x in (cfg.minimum_lead,cfg.complete_lead,cfg.short_notice_probability)):
            raise ValueError("Need preparation and notice settings for each stroke")
        self.family_weights = None
        if cfg.mixed_six_family_weights:
            weights = [float(w) for w in cfg.mixed_six_family_weights]
            if not self.mixed_six or len(weights) != self.family_count:
                raise ValueError("Family weights need the six-stroke task and one weight per stroke")
            if not all(math.isfinite(w) and w > 0 for w in weights):
                raise ValueError("Family weights must be positive and finite")
            self.family_weights = torch.tensor(weights, **f32) / sum(weights)
        manifest = json.loads((assets / "manifest.json").read_text())
        if list(manifest["joint_order"]) != list(a3.JOINTS) or int(manifest["strike_frame"]) != STRIKE_FRAME:
            raise ValueError("clip manifest does not match the A3 joint order / strike frame")
        clips = []
        for name in self.family_names:
            directory = mixed_six.BASE if self.mixed_six and name in FAMILIES else assets
            clip_file = directory / f"{name}.npz"
            if self.mixed_six and mixed_six.sha(clip_file) != manifest["strokes"][name]:
                raise ValueError(f"Wrong six-stroke motion file: {name}")
            z = np.load(clip_file)
            if z["joint_pos"].shape != (LAST_FRAME + 1, NJ):
                raise ValueError(f"unexpected clip shape in {name}")
            quat = torch.tensor(z["body_quat_w"][:, 0])
            w_b = (quat_to_matrix(quat).transpose(-1, -2) @ torch.tensor(z["body_ang_vel_w"][:, 0])[..., None])[..., 0]
            clips.append(torch.cat((torch.tensor(z["body_pos_w"][:, 0]), quat, torch.tensor(z["body_lin_vel_w"][:, 0]),
                                    w_b, torch.tensor(z["joint_pos"]), torch.tensor(z["joint_vel"])), -1))
        self.clip = torch.stack(clips).to(**f32)  # (4, 140, 75)
        self.hold_ref = self.clip[1, 0].clone()
        self.hold_ref[7:13] = 0.0
        self.hold_ref[13 + NJ:] = 0.0
        self.short_ready_rows = None
        self.notice_mix = 0.  # offline verifiers can disable the fixed notice curriculum
        self.certified_mix = self.rally_mix = 0.
        if getattr(cfg, 'v13_whole_preview', False) and (
                cfg.v13_s3_preview or not cfg.v13_shadow_sha256 or
                cfg.planner_replay_split != 'train' or cfg.retime_probability):
            raise ValueError("The whole-bank inspection requires the original V13 training clock")
        if cfg.v13_s3_preview and not cfg.v13_shadow_sha256:
            raise ValueError("S3 needs the matching shadow task")
        if cfg.v13_shadow_sha256 and (not cfg.v13_mask_actor_radius or not cfg.v13_region_sha256):
            raise ValueError("Shadow references require masked V13")
        if (type(cfg.legal_virtual_returns) is not bool or type(cfg.calibrate_streaming_planner) is not bool
                or (cfg.legal_virtual_returns and not cfg.ft166_virtual_landing)
                or (cfg.calibrate_streaming_planner and not cfg.legal_virtual_returns)):
            raise ValueError("Use guarded FT166 for the Streaming Planner calibration")
        if type(cfg.ft166_virtual_landing) is not bool or (cfg.ft166_virtual_landing and not
                (cfg.professor_window_landing and cfg.teacher_p0_sha256 and not cfg.p0_fixed_velocity)):
            raise ValueError("FT166 virtual landing requires the fixed P0 window baseline")
        if type(cfg.professor_window_landing) is not bool:
            raise ValueError("Expected a boolean professor_window_landing")
        if cfg.professor_window_landing and not (
                cfg.v14_sha256 and cfg.v11_packets and cfg.v12_tracking and self.early_prepare and self.revised
                and (cfg.strike_window_s, cfg.landing, cfg.strike_fine_share, cfg.landing_std,
                     cfg.landing_fine_std) == (.12, 2., .5, .4, .12)):
            raise ValueError("Expected V14 visible commands and the FT48 137k landing parameters")
        if cfg.teacher_p0_sha256 and not (cfg.v14_sha256 and cfg.professor_window_landing and cfg.ft48_angle_and_action):
            raise ValueError("P0 requires the approved single-MLP landing parent")
        if cfg.right_bh_trial:
            if cfg.planner_replay_split == "train":
                from .ft48_step_bh import verify as verify_bh
                verify_bh(cfg)
        elif cfg.step_reach != 0.:
            raise ValueError("Step reach requires its own right-backhand pilot")
        if type(cfg.p0_fixed_velocity) is not bool or (cfg.p0_fixed_velocity and not cfg.teacher_p0_sha256):
            raise ValueError("Unbound P0 velocity control")
        if cfg.v14_sha256 and not cfg.v13_d_sha256:
            raise ValueError("V14 requires the D clock and receiver")
        if cfg.v13_d_sha256 and not (cfg.v13_c_sha256 and cfg.v13_c_recovery and cfg.v12_home=="mixed"):
            raise ValueError("D requires C rally and mixed HOME")
        if (type(cfg.v13_c_recovery) is not bool or (cfg.v13_c_recovery and not cfg.v13_c_sha256)
                or (cfg.v13_c_sha256 and not (cfg.v13_b_sha256 and cfg.v13_right_sha256))):
            raise ValueError("C needs B and the right-step receiver")
        if type(cfg.v13_mask_actor_radius) is not bool or (cfg.v13_mask_actor_radius and not cfg.v13_region_sha256):
            raise ValueError("Actor radius masking requires a V13 regional model")
        if cfg.v13_region_sha256 and (not cfg.v13_index or cfg.v13_fixed_forehand_sha256
                or cfg.v13_refit != "professor" or not cfg.shared_forehands or cfg.compact_notice_s
                or cfg.target_jitter_pos or cfg.target_jitter_vel or cfg.v12_actor_phase_ms):
            raise ValueError("Regional routing requires the V13 candidate bank and original V12 clock")
        if cfg.v13_fixed_forehand_sha256 and (cfg.v13_refit != "professor" or
                cfg.planner_replay_split not in ("train", "heldout") or cfg.compact_notice_s or
                not cfg.shared_forehands or cfg.target_jitter_pos or cfg.target_jitter_vel):
            raise ValueError("V13 fixed forehands need the unchanged professor reference clock")
        if (bool(cfg.v13_refit) != bool(cfg.v13_refit_sha256) or
                (cfg.v13_refit and (not cfg.v12_bank or cfg.v13_refit not in ("approach","wrist","sequence","professor")))):
            raise ValueError("V13 teacher experiment requires the exact mode, checksum and V12 base")
        if cfg.v13_refit=="professor" and not (cfg.v11_packets and cfg.mixed_six_revised
                and cfg.professor_timing and cfg.causal_stream_probability and cfg.retime_probability==0
                and cfg.reachable and cfg.mixed_six_early_prepare):
            raise ValueError("Professor labels require the original V12 six-action clock")
        if cfg.v13_index and not (cfg.v12_bank and cfg.reachable and cfg.causal_stream_probability):
            raise ValueError("V13 needs the calibrated V12 receiver")
        if cfg.v13_center and not (cfg.v12_bank and cfg.mixed_six_revised and cfg.v11_packets
                                   and cfg.mixed_six_early_prepare):
            raise ValueError("V13 site tracking requires a visible six-action command")
        if cfg.v13_grip and not (cfg.v12_bank and cfg.mixed_six_revised and cfg.v12_contact):
            raise ValueError("Grip tracking requires certified V12 contacts")
        if cfg.v13_tracking and not cfg.v12_tracking:
            raise ValueError("V13 shaping requires V12 tracking")
        if cfg.v12_actor_phase_ms and (not cfg.v12_bank or cfg.v12_actor_phase_ms not in range(-60,61,10)):
            raise ValueError("Invalid V12 phase probe")
        if cfg.v12_bank and not (cfg.v11_packets and cfg.expanded_planner_sha256 and cfg.shared_ik_sha256):
            raise ValueError("V12 requires the V11 receiver, verified IK and expansion")
        if (cfg.v12_contact or cfg.v12_tracking or cfg.v12_rally) and not cfg.v12_bank:
            raise ValueError("V12 options require a verified replay manifest")
        if cfg.v11_packets or cfg.v11_targets or cfg.contact_face_weight:
            if not (cfg.v11_packets and cfg.v11_targets and cfg.professor_timing and cfg.reachable
                    and self.early_prepare and not cfg.fixed_notice_weights and 0 < cfg.contact_face_weight <= 5):
                raise ValueError("V11 requires the V10 references, both V11 patches and contact shaping")
        if cfg.professor_timing and (not cfg.shared_forehands or not self.mixed_six
                                     or any(cfg.minimum_lead[f] != .50 for f in (2, 4))):
            raise ValueError("Standing timing needs V9 teachers and the ordinary forehand clock")
        if cfg.shared_forehands and (not cfg.reachable or cfg.fixed_notice_weights):
            raise ValueError("Shared forehands require V8 selection and original fixed notices")
        if cfg.reachable and not cfg.smooth_forehands:
            raise ValueError("v8 requires the smooth six-stroke clock")
        if cfg.smooth_forehands:
            if not (self.revised and self.early_prepare and cfg.verified_selector_sha256
                    and not cfg.compact_notice_s and not cfg.retime_probability
                    and all(cfg.minimum_lead[i] == cfg.complete_lead[i] for i in (2, 4))):
                raise ValueError("v7 needs the original six-stroke clocks without extra compression")
            self.original_clip = self.clip.clone()
            self.original_ready = mixed_six.side_preparation(self.original_clip, self.hold_ref, per_stroke=True)
            if cfg.professor_timing:
                from .professor_timing import design
                shaped, weights = design(self.original_clip.cpu().numpy(), cfg.minimum_lead, cfg.complete_lead)
                self.clip = torch.as_tensor(shaped, **f32)
                self.forehand_weights = torch.as_tensor(weights, **f32)
                # Preserve the original arithmetic on the entire ±100 ms contact stencil.
                ticks = torch.arange(-5, 6, device=dev, dtype=torch.float32)*self.dt
                self.forehand_weights[55:66] = torch.stack(_envelope(ticks, .50), dim=1)
            else:
                mixed_six.shape_forehands(self.clip, self.hold_ref)
            if cfg.shared_forehands and not cfg.professor_timing:
                self.fast_clip = mixed_six.shared_forehands(self.original_clip, self.hold_ref)
                self.shared_base = self.original_clip.clone()
                mixed_six.shape_forehands(self.shared_base, self.hold_ref, yaw=(-.06, -.06))
        if self.revised:
            self.side_ready = mixed_six.side_preparation(self.clip, self.hold_ref, per_stroke=self.early_prepare and not cfg.reachable)
        self.T = torch.tensor(cfg.minimum_lead, **f32)
        self.L = torch.tensor(cfg.complete_lead, **f32)
        self.short_p = torch.tensor(cfg.short_notice_probability, **f32)
        self.short_any = bool(self.short_p.max() > 0)
        # --- question bank ----------------------------------------------------------------
        self.mixed_offset = None
        self.selector = None
        self.adaptive = False
        self.face_width = cfg.racket_normal_std
        if cfg.face_final_std:
            if not 0 < cfg.face_final_std <= cfg.racket_normal_std or cfg.face_decay_steps <= 0:
                raise ValueError("Invalid face curriculum")
            # Update a device scalar in place so captured policy graphs see the annealing.
            self.face_width = torch.tensor(cfg.racket_normal_std, **f32)
        if cfg.stroke_waist_imitation and not (self.revised and cfg.verified_selector_sha256
                                              and 0 < cfg.stroke_waist_imitation < float("inf")):
            raise ValueError("Waist imitation requires a positive finite weight and verified revised stroke teachers")
        if cfg.ft48_angle_and_action:
            if not (self.revised and cfg.verified_selector_sha256 and cfg.direct_action > 0):
                raise ValueError("FT48 motor imitation requires verified six-stroke references and direct_action")
            if cfg.direct_action_gravity:
                from .fk import StaticJointLoad
                self.stroke_load = StaticJointLoad(sim.model, self.kin.names,
                    [a3.JOINTS[j] for j in (2, 5, 8) + RIGHT_ARM]).to(dev)
        train_eligible = None
        expansion = extra_flights = None
        self.v12_sampler = None
        if cfg.expanded_planner_sha256 and cfg.planner_replay_split == "train" and (
                not cfg.verified_selector_sha256 or cfg.causal_lock_mode != "delayed" or cfg.planner_first_packet_only):
            raise ValueError("Expanded flights require the verified selector and full delayed Planner stream")
        if cfg.verified_selector_sha256 and not (self.early_prepare and cfg.mixed_six_ik_sha256 and cfg.causal_stream_probability):
            raise ValueError("Verified selection requires the v3 mixed-six clock and eligibility index")
        if cfg.verified_backhand_zone and not cfg.verified_selector_sha256:
            raise ValueError("verified_backhand_zone changes the verified stroke selector; set verified_selector_sha256")
        self.heldout_ik_verified = None
        if self.mixed_six:
            bank, adapter, raw, teacher, self.professor_count, self.mixed_offset = mixed_six.load_bank(
                cfg.planner_replay_split, self.revised, self.early_prepare)
            if cfg.mixed_six_ik_sha256 or cfg.planner_replay_split == "heldout":
                verified, self.ik_index_sha256 = mixed_six.ik_eligibility(
                    cfg.planner_replay_split, raw, cfg.mixed_six_ik_sha256)
                if cfg.planner_replay_split == "train":
                    train_eligible = verified
                else:
                    self.heldout_ik_verified = torch.as_tensor(verified, device=dev)
            keep = np.arange(len(raw))
            family = adapter["family"]
            pos, lead = bank["target_position_offset"], bank["time_to_strike"]
            if cfg.verified_selector_sha256:
                from .verified_strokes import StrokeSelector, teacher_arrays

                self.selector = StrokeSelector(cfg.verified_selector_sha256, cfg.verified_backhand_zone)
                self.adaptive = self.selector.adaptive
                if cfg.reachable != self.selector.reachable:
                    raise ValueError("Selector and receiver version disagree")
                if cfg.smooth_forehands and not self.adaptive:
                    raise ValueError("v7 needs the adaptive receiver")
                if self.adaptive:
                    if not self.early_prepare or not self.revised or not np.isfinite(cfg.waist_overspeed) or cfg.waist_overspeed > 0:
                        raise ValueError("v6 requires revised early preparation and a nonpositive overspeed weight")
                    self.common_ready = (self.original_ready if cfg.smooth_forehands else self.side_ready).mean(0)
                    from .causal_stream import coherent_two_packet_enabled
                    if not coherent_two_packet_enabled():
                        raise ValueError("v6 requires coherent two-packet replay")
                features = np.column_stack((pos[:, 1:], bank["target_velocity"]))
                family = self.selector.predict(features).astype(np.int64)
                # Rows whose forced backhand has no certified teacher leave the training pool.
                if self.adaptive:
                    from .verified_strokes import TREE
                    rerouted = family != StrokeSelector(mixed_six.sha(TREE)).predict(features)
                else:
                    rerouted = family != self.selector.predict(features, zone=False)
                pairs, params = teacher_arrays(cfg.planner_replay_split, raw, verified)
                if cfg.adaptive_teacher_sha256 and cfg.planner_replay_split == "train":
                    from .verified_strokes import add_adaptive_teachers
                    # The v6 supplement is certified against the original selector.
                    from .verified_strokes import ADAPTIVE_TREE
                    old = mixed_six.sha(ADAPTIVE_TREE) if cfg.reachable else cfg.verified_selector_sha256
                    labels = StrokeSelector(old).predict(features) if cfg.reachable else family
                    params = add_adaptive_teachers(raw, labels, pairs, params, old, cfg.adaptive_teacher_sha256)
                if cfg.refined_ik_sha256 and cfg.planner_replay_split == "train":
                    from .verified_strokes import apply_refinement
                    apply_refinement(cfg, raw, family, pairs, params)
                if cfg.expanded_planner_sha256 and cfg.planner_replay_split == "train":
                    from .expanded_flights import ExpandedFlights
                    expansion = ExpandedFlights(cfg.expanded_planner_sha256, cfg.verified_selector_sha256,
                                                cfg.verified_backhand_zone, cfg.smooth_forehands, cfg.reachable,
                                                cfg.v11_packets)
                    added = len(expansion.data["row"])
                    order = np.argsort(np.concatenate((raw, expansion.data["row"])))
                    bank, raw, family, pairs, params, train_eligible = expansion.merge_questions(
                        bank, raw, family, pairs, params, train_eligible)
                    rerouted = np.concatenate((rerouted, np.zeros(added, bool)))[order]
                    keep = np.arange(len(raw))
                    pos, lead = bank["target_position_offset"], bank["time_to_strike"]
                if cfg.v12_bank:
                    from .ft48_v12 import Flights
                    extra_flights = Flights(cfg.v12_bank, cfg.planner_replay_split, cfg.v12_home)
                    if cfg.v13_index:
                        from .ft48_v13 import attach
                        attach(extra_flights, cfg.v13_index, cfg.v12_bank)
                    if cfg.v13_refit and cfg.v13_refit!="professor":
                        from .ft48_v13 import attach_refit
                        attach_refit(extra_flights, cfg.v13_refit_sha256, cfg.v12_bank, cfg.v13_refit)
                    if cfg.v13_d_sha256:
                        from .ft48_d import extend
                        extend(extra_flights,cfg)
                    if raw.max() >= extra_flights.data["row"].min():
                        raise ValueError("Reserved V12 row range overlaps a legacy bank")
                    mask = train_eligible if train_eligible is not None else np.ones(len(raw),bool)
                    bank, raw, family, pairs, params, current = extra_flights.merge_questions(
                        bank, raw, family, pairs, params, mask)
                    rerouted = np.pad(rerouted, (0, len(raw)-len(rerouted)))
                    if train_eligible is not None:
                        train_eligible = current
                    else:
                        self.heldout_ik_verified = torch.cat((self.heldout_ik_verified,
                            torch.ones(len(extra_flights.data["row"]),dtype=torch.bool,device=dev)))
                    keep = np.arange(len(raw))
                    pos, lead = bank["target_position_offset"], bank["time_to_strike"]
                chosen = pairs[keep, family]
                teacher = chosen != 0
                if train_eligible is not None:
                    lost = train_eligible & ~teacher
                    if np.any(lost & ~rerouted) or np.any(teacher & ~train_eligible):
                        raise ValueError("Public fixed-command selection lost a certified training teacher")
                    if lost.any():
                        print(f"[stroke routing] {int(lost.sum())} of {int(rerouted.sum())} rerouted training "
                              "questions have no matching certified teacher and leave the pool", flush=True)
                        train_eligible = train_eligible & teacher
                if cfg.short_ready_sha256 and cfg.planner_replay_split == "train":
                    from .verified_strokes import short_ready_pairs
                    pools = short_ready_pairs(cfg, raw, family, pairs, self.professor_count, lead)
                    self.short_ready_rows = [torch.as_tensor(v, device=dev) for v in pools]
                    self.short_ready_mask = torch.zeros(len(raw), device=dev, dtype=torch.bool)
                    self.short_ready_mask[torch.cat(self.short_ready_rows)] = True
                self.forehand_lift = None
                if cfg.shared_ik_sha256 and cfg.planner_replay_split == "train":
                    from .verified_strokes import apply_shared_ik
                    lifts, rejected = apply_shared_ik(cfg, raw, family, pairs, params, self.professor_count)
                    if cfg.professor_timing and cfg.timing_ik_sha256:
                        from .verified_strokes import apply_timing_ik
                        apply_timing_ik(cfg, raw, pairs, params, lifts)
                    self.forehand_lift = torch.as_tensor(lifts, device=dev)
                    if len(rejected):
                        print(f"[V9 IK] excluding {len(rejected)} fixed draws from training", flush=True)
                        train_eligible[rejected] = False
                if cfg.v11_packets:
                    from .ft48_v11 import fixed_targets
                    # Apply the hash-bound V10 patches in their original order first.
                    self.selector.v11 = True
                    nfix = self.professor_count
                    family[:nfix], trust, original = fixed_targets(
                        cfg, raw, bank, nfix, self.selector, train_eligible, pairs)
                    if cfg.v12_bank:
                        supported = np.ones(len(raw),dtype=bool)
                        if cfg.planner_replay_split == "train":
                            from .ft48_v12 import repair_fixed
                            unsupported = repair_fixed(raw, family, pairs, params, lifts)
                            supported[unsupported] = False
                            self.forehand_lift = torch.as_tensor(lifts, device=dev)
                        self.ik_supported = torch.as_tensor(supported,device=dev)
                    self.direction_trust = torch.tensor(trust, **f32)
                    chosen = pairs[keep, family]
                    teacher = chosen != 0
                    if self.short_ready_rows is not None:
                        self.short_ready_rows = [
                            rows[torch.as_tensor((family == f) & train_eligible & original, device=dev)[rows]]
                            for f, rows in enumerate(self.short_ready_rows)]
                        if not all(len(rows) for rows in self.short_ready_rows):
                            raise ValueError("V11 lost a certified short pool")
                        self.short_ready_mask.zero_()
                        self.short_ready_mask[torch.cat(self.short_ready_rows)] = True
                self.teacher_pairs = torch.as_tensor(pairs, device=dev)
                self.teacher_params = torch.as_tensor(params, device=dev)
                adapter.update(waist=params[chosen, :3], delta_q=params[chosen, 3:10], delta_dq=params[chosen, 10:])
            self.has_teacher = torch.tensor(teacher, device=dev)
            if self.revised:
                self.waist_adapter = torch.tensor(adapter["waist"], **f32)
                self.waist_joints = self.stroke_joints[:3]
            self.motion_sha256 = mixed_six.sha(assets / "manifest.json")
            if cfg.motion_manifest_sha256 and cfg.motion_manifest_sha256 != self.motion_sha256:
                raise ValueError("Six-stroke motion set differs from checkpoint")
            cfg.motion_manifest_sha256 = self.motion_sha256
        else:
            bank = np.load(assets / "physical_tuple_bank.npz")
            adapter = np.load(assets / "reference_adapter.npz")
            keep = np.flatnonzero(adapter["qualified"])
            family = adapter["family"][keep].astype(np.int64)
            pos = bank["target_position_offset"][keep]
            lead = np.ceil(np.minimum(bank["time_to_strike"][keep], 1.2 - 1e-5) / self.dt) * self.dt
            ok = lead + 1e-6 >= np.asarray(cfg.minimum_lead)[family]
            # Rows on the other side of the forehand | backhand split than their stroke are not asked: with
            # ``side_consistent`` they would be moved to the split, away from the target their reference was solved
            # for (none at the bank's own split, -0.275; a fifth of the stand forehands when it is moved to -0.34).
            right, split, left = cfg.side_bounds
            ok &= ~((family == 0) & (pos[:, 1] > split)) & ~((family == 1) & (pos[:, 1] < split))
            # ... and the same at the stand | step boundaries when those are moved (step forehand | -0.58 | stand
            # ... | +0.10 | step backhand in the bank; -0.68 and +0.44 with the step strokes of the extra bank).
            ok &= ~((family == 0) & (pos[:, 1] < right)) & ~((family == 2) & (pos[:, 1] > right))
            ok &= ~((family == 1) & (pos[:, 1] > left)) & ~((family == 3) & (pos[:, 1] < left))
            if cfg.causal_stream_probability and cfg.planner_replay_split == "train":
                # Action-only questions must respect the same physical parent split.
                parent = bank["physics_parent_row"][keep]
                ok &= (parent < 0) | ((parent * 2654435761 % 4294967296) % 5 != 0)
            keep, family, pos, lead = keep[ok], family[ok], pos[ok], lead[ok]
        if cfg.causal_stream_probability:
            from .causal_stream import CausalBank, contract_sha256
            digest = contract_sha256(assets, self.revised, self.early_prepare) if self.mixed_six else contract_sha256()
            if cfg.causal_contract_sha256 and cfg.causal_contract_sha256 != digest:
                raise ValueError("Causal schedule differs from checkpoint calibration")
            cfg.causal_contract_sha256 = digest
            self.raw_bank_rows = raw if self.mixed_six else keep
            self.causal = CausalBank(cfg.planner_replay_split, cfg.causal_lock_mode,
                                     cfg.planner_first_packet_only, self.raw_bank_rows, dev, self.dt, STRIKE_FRAME,
                                     mixed_offset=self.mixed_offset, revised=self.revised, early_prepare=self.early_prepare,
                                     enrich=cfg.planner_replay_split=="train" and cfg.causal_revision_share>0,
                                     train_eligible=train_eligible, selector=self.selector, row_families=family,
                                     smooth_forehands=cfg.smooth_forehands)
            if expansion is not None:
                expansion.append_replays(self.causal, self.raw_bank_rows, self.dt)
            if extra_flights is not None:
                extra_flights.append_replays(self.causal,self.raw_bank_rows,self.dt)
                self.v12_sampler = extra_flights.sampler
                if cfg.v13_d_sha256 and cfg.planner_replay_split == "train":
                    from .ft48_d import rebalance
                    rebalance(self.v12_sampler,self.causal.raw_rows)
                del extra_flights
            if cfg.smooth_forehands:
                # Tables run backwards from impact. Recover only the first public countdown,
                # never the true notice or a later revision. Before visibility all clips are masked.
                tables = self.causal.tables
                ticks = torch.arange(tables.shape[1], device=dev)
                first = torch.where(tables[:, :, 9] > 0, ticks, 0).amax(1)
                self.first_forecast = tables[torch.arange(len(first), device=dev), first, 6] + first*self.dt
            self.causal_id = torch.zeros(N, dtype=torch.long, device=dev)
            self.causal_pose = torch.full_like(self.causal_id, -1)
            self.causal_active = torch.zeros(N, dtype=torch.bool, device=dev)
        self.q_pos = torch.tensor(pos, **f32)
        self.q_vel = torch.tensor(bank["target_velocity"][keep], **f32)
        self.q_vin = torch.tensor(bank["incoming_velocity"][keep], **f32)  # the ball just before contact
        self.q_spin = torch.tensor(bank["incoming_spin"][keep], **f32)
        self.q_lead = torch.tensor(lead, **f32)
        if cfg.fixed_notice_weights:
            weights = np.asarray(cfg.fixed_notice_weights, dtype=np.float64)
            if (not self.adaptive or weights.shape != (5,) or not np.isfinite(weights).all()
                    or (weights < 0).any() or not np.isclose(weights.sum(), 1.)):
                raise ValueError("Expected five normalized v6 notice weights")
            self.notice_cdf = torch.tensor(weights.cumsum()[:-1], **f32)
            self.notice_lower = torch.tensor([20, 16, 13, 11, 9], device=dev)
            self.notice_span = torch.tensor([41, 4, 3, 2, 2], device=dev)
        self.q_dq = torch.tensor(adapter["delta_q"][keep], **f32)
        self.q_ddq = torch.tensor(adapter["delta_dq"][keep], **f32)
        self.q_family = torch.tensor(family, device=dev)
        if cfg.v13_refit=="professor":
            from .ft48_direct import load_labels
            self.professor_labels = load_labels(self,cfg.v13_refit_sha256)
        if cfg.v13_fixed_forehand_sha256:
            from .ft48_forehand import attach as attach_forehands
            attach_forehands(self, cfg.v13_fixed_forehand_sha256)
        from .landing_timing import load_drift_calibration
        from .stroke_window import STROKE_SPEED

        self.mesh_drift = None
        if cfg.mesh_drift_calibration:
            self.mesh_drift = torch.tensor(load_drift_calibration(cfg.mesh_drift_calibration), **f32)
        if not math.isfinite(cfg.recovery_weight) or cfg.recovery_weight < 0:
            raise ValueError("recovery_weight must be finite and nonnegative")
        self.stroke_speed = torch.tensor(STROKE_SPEED, **f32)
        if self.revised:
            # The command defines an aim for the scorer. An actual ball must hit, clear
            # the net and land legally before distance to this aim earns any reward.
            normal = torch.nn.functional.normalize(self.q_vel, dim=-1)
            v, w = paddle_contact(self.q_vin, self.q_vel, normal, self.q_spin, with_spin=True)
            self.physical_aim = _masked_landing(self.q_pos, v, w, torch.ones_like(v[:,0], dtype=torch.bool),
                                                check_net=True)[0]
            if cfg.v11_packets:
                # Unresolved demonstrations retain their incoming ball and legal test.
                # Their invalid nominal landing must not attract the policy off the table.
                center = self.physical_aim.new_tensor([2.635, -.34])
                self.physical_aim = torch.where(self.direction_trust[:, None] > 0, self.physical_aim, center)
        self.timing_aim = None
        if not math.isfinite(cfg.range_keepout_lookahead_s) or cfg.range_keepout_lookahead_s < 0:
            raise ValueError("range_keepout_lookahead_s must be finite and nonnegative")
        if not math.isfinite(cfg.landing_timing_weight) or cfg.landing_timing_weight < 0:
            raise ValueError("landing_timing_weight must be finite and nonnegative")
        if cfg.landing_timing_weight > 0:
            if not all(math.isfinite(v) and v > 0 for v in (cfg.landing_timing_aim_m, cfg.landing_timing_drift_m)):
                raise ValueError("landing timing cost scales must be finite and positive")
            if cfg.landing_timing_direct_aim_xy and (len(cfg.landing_timing_direct_aim_xy) != 2
                    or not all(map(math.isfinite, cfg.landing_timing_direct_aim_xy))):
                raise ValueError("landing_timing_direct_aim_xy must contain two finite coordinates")
            aim = bank["intended_landing_xy"][keep] if "intended_landing_xy" in bank else np.full((len(keep), 2), np.nan)
            self.timing_aim = torch.tensor(aim, **f32)
        plane = (pos[:, 0] >= cfg.plane_x[0]) & (pos[:, 0] <= cfg.plane_x[1])
        low = pos[:, 2] <= cfg.low_z_max
        high = pos[:, 2] >= cfg.high_z_min
        self.pools, self.planes, self.lows, self.highs, self.edges = [], [], [], [], []
        if self.mixed_six:
            self.teacher_pools = []
            self.teacher_share = 1.0
            self.stream_teacher_pools = []
            self.bin_pools = []
        for f in range(self.family_count):
            rows, slab = np.flatnonzero(family == f), np.flatnonzero((family == f) & plane)
            floor, top = np.flatnonzero((family == f) & low), np.flatnonzero((family == f) & high)
            if self.mixed_six:
                rows = rows[rows < self.professor_count]
                if train_eligible is not None:
                    rows = rows[train_eligible[rows]]
                # For P0, wait until final routing and all overlays are loaded to test teacher eligibility.
                final_route = cfg.teacher_p0_sha256 and cfg.planner_replay_split == "train"
                taught = rows if final_route else rows[teacher[rows]]
                self.teacher_pools.append(torch.tensor(taught, device=dev))
                if self.revised and cfg.planner_replay_split == "train":
                    # Only the teacher component is conditioned on a usable public forecast.
                    # Eligible traces without a teacher remain available in the other draws.
                    pool = self.causal.pools[f]
                    public = self.causal.pose_tables[:, pool, 0, 10]
                    paired = self.has_teacher[self.causal.rows[pool]] & (public == f + 1).all(dim=0)
                    usable = pool[paired]
                    if not len(usable) or not len(taught):
                        raise ValueError(f"No usable static/continuous teachers for {self.family_names[f]}")
                    self.stream_teacher_pools.append(usable)
                # Cycle populated 10 cm x 16 cm cells uniformly, then choose a physical ball.
                yz = np.floor((pos[rows,1:] - [-1.,.8]) / [.1,.16]).astype(int)
                _, group = np.unique(yz, axis=0, return_inverse=True)
                order = np.argsort(group,kind="stable")
                counts = np.bincount(group)
                self.bin_pools.append(tuple(torch.tensor(v,device=dev) for v in
                        (rows[order], np.cumsum(counts)-counts, counts)))
                continue
            if len(rows) < 64:
                raise ValueError(f"question pool of {self.family_names[f]} is too small")
            # a sub-pool that the moved boundaries (side_bounds) leave nearly empty falls back to the stroke's rows
            self.pools.append(torch.tensor(rows, device=dev))
            self.planes.append(torch.tensor(slab if len(slab) >= 64 else rows, device=dev))
            self.lows.append(torch.tensor(floor if len(floor) >= 64 else rows, device=dev))
            self.highs.append(torch.tensor(top if len(top) >= 64 else rows, device=dev))
            y = pos[rows, 1]
            lo, hi = np.quantile(y, [0.1, 0.9])
            self.edges.append((torch.tensor(rows[y <= lo], device=dev), torch.tensor(rows[y >= hi], device=dev)))
        self.window_coeff = None
        if cfg.window_adapter:
            from .stroke_window import CENTERS, STROKE_JOINTS
            import hashlib
            with np.load(cfg.window_adapter, allow_pickle=False) as window:
                for key, filename in (("bank_hash", "physical_tuple_bank.npz"), ("adapter_hash", "reference_adapter.npz")):
                    if str(window[key]) != hashlib.sha256((assets / filename).read_bytes()).hexdigest():
                        raise ValueError(f"window adapter does not match {filename}")
                if not (np.allclose(window["minimum_lead"], cfg.minimum_lead) and
                        np.allclose(window["complete_lead"], cfg.complete_lead)):
                    raise ValueError("window adapter was fitted to a different clip clock")
                ids, coeff = window["ids"], window["coeff"]
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids) or
                        np.any(ids < 0) or np.any(ids >= len(adapter["qualified"])) or
                        coeff.shape != (len(ids), len(CENTERS), len(STROKE_JOINTS)) or not np.isfinite(coeff).all()):
                    raise ValueError("invalid window adapter rows")
                index = np.zeros(len(adapter["qualified"]), dtype=np.int64)
                index[ids] = 1 + np.arange(len(ids))
                self.window_index = torch.tensor(index[keep], device=dev)
                self.window_coeff = torch.tensor(np.concatenate([np.zeros((1, *coeff.shape[1:]), dtype=coeff.dtype), coeff]), **f32)
            self.window_centers = torch.tensor(CENTERS, **f32)
            self.window_joints = torch.tensor(STROKE_JOINTS, device=dev)
        self.bank_rows = int(len(keep))
        self.extra, self.extra_steps = None, False
        if cfg.extra_bank and cfg.extra_probability > 0:
            files = [np.load(p if p.is_absolute() else Path(__file__).resolve().parents[2] / p)
                     for p in map(Path, cfg.extra_bank.split(","))]  # several files: comma-separated
            x = {k: np.concatenate([f[k] for f in files]) for k in (
                "qualified", "target_position_offset", "target_velocity", "incoming_velocity", "incoming_spin",
                "strike_q", "strike_dq", "time_to_strike", "family")}
            rows = np.flatnonzero(x["qualified"])
            if len(rows) < 64:
                raise ValueError("extra question bank is too small")
            cat = lambda t, v: torch.cat((t, torch.tensor(v[rows], **f32)))  # noqa: E731
            self.extra = torch.arange(len(self.q_pos), len(self.q_pos) + len(rows), device=dev)
            if self.timing_aim is not None:
                aims = []
                for f in files:
                    size = len(f["qualified"])
                    if cfg.landing_timing_direct_aim_xy:
                        aims.append(np.broadcast_to(cfg.landing_timing_direct_aim_xy, (size, 2)))
                    elif "intended_landing_xy" in f:
                        aims.append(f["intended_landing_xy"])
                    else:
                        aims.append(np.full((size, 2), np.nan))
                self.timing_aim = cat(self.timing_aim, np.concatenate(aims))
            self.q_pos, self.q_vel = cat(self.q_pos, x["target_position_offset"]), cat(self.q_vel, x["target_velocity"])
            self.q_vin, self.q_spin = cat(self.q_vin, x["incoming_velocity"]), cat(self.q_spin, x["incoming_spin"])
            pad = torch.zeros(len(rows), self.q_dq.shape[1], **f32)  # no clip adapter: these rows have a strike pose
            self.q_dq, self.q_ddq = torch.cat((self.q_dq, pad)), torch.cat((self.q_ddq, pad))
            has_load = all("strike_load" in f.files for f in files) and cfg.direct_action_gravity
            self.hold_load = torch.tensor(files[0]["hold_load"] if has_load else np.zeros(NJ), **f32)
            # A bank without poses (build_questions.py --no-poses, for ``extra_free``): one row of zeros stands for
            # all of them (two million rows of three (31,) tables are 0.7 GB on the device).
            self.extra_posed = bool(np.any(x["strike_q"][rows]))
            self.extra_ddq = None  # strike joint acceleration: see TaskCfg.extra_cruise_step
            if self.extra_posed and max(cfg.extra_cruise_s) > 0 and all("strike_ddq" in f.files for f in files):
                self.extra_ddq = torch.tensor(np.concatenate([f["strike_ddq"] for f in files])[rows], **f32)
            if self.extra_posed:
                self.extra_q, self.extra_dq = torch.tensor(x["strike_q"][rows], **f32), torch.tensor(x["strike_dq"][rows], **f32)
                load = np.concatenate([f["strike_load"] for f in files])[rows] if has_load else np.zeros_like(x["strike_q"][rows])
                self.extra_load = torch.tensor(load, **f32)
            else:
                self.extra_q, self.extra_dq = torch.zeros(1, NJ, **f32), torch.zeros(1, NJ, **f32)
                self.extra_load = self.hold_load[None].clone()
            self.extra_front = self._front_load(self.extra_q)
            self.direct_window = None
            if cfg.direct_window_adapter:
                from .stroke_window import CENTERS, direct_clock
                import hashlib
                with np.load(cfg.direct_window_adapter, allow_pickle=False) as fit:
                    hashes = [hashlib.sha256(Path(f.zip.filename).read_bytes()).hexdigest() for f in files]
                    if hashes != fit["bank_hashes"].tolist() or str(fit["clock"]) != direct_clock(cfg):
                        raise ValueError("direct window adapter does not match the source bank or clock")
                    ids, ticks, coeff = fit["ids"], fit["ticks"], fit["coeff"]
                    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or len(np.unique(ids)) != len(ids)
                            or np.any(ids < 0) or np.any(ids >= len(x["qualified"]))
                            or ticks.ndim != 1 or ticks.dtype.kind not in "iu" or not len(ticks)
                            or ticks.min() < 1 or ticks.max() > LAST_FRAME or len(np.unique(ticks)) != len(ticks)
                            or coeff.shape != (len(ids),len(ticks),len(CENTERS),len(self.stroke_joints)) or not np.isfinite(coeff).all()):
                        raise ValueError("invalid direct window adapter rows or timing")
                    lookup = np.zeros(len(x["qualified"]), dtype=np.int64)
                    lookup[ids] = np.arange(len(ids)) + 1
                    self.direct_window_rows = torch.tensor(lookup[rows], device=dev)
                    accepted = fit["accepted"]
                    if accepted.dtype != np.bool_ or accepted.shape != coeff.shape[:2]:
                        raise ValueError("invalid direct window acceptance table")
                    self.direct_window_accepted = torch.tensor(np.pad(accepted, ((1, 0), (0, 0))), device=dev)
                    self.direct_window_max_tick = int(ticks.max())
                    phases = np.full(self.direct_window_max_tick + 1, -1, dtype=np.int64)
                    phases[ticks] = np.arange(len(ticks))
                    self.direct_window_phases = torch.tensor(phases, device=dev)
                    self.direct_window_centers = torch.tensor(CENTERS, **f32)
                    self.direct_window = torch.tensor(np.concatenate([np.zeros((1,*coeff.shape[1:]), dtype=coeff.dtype),coeff]), **f32)
            # The Planner's lead is taken when it commits; the policy sees the target on its next 50 Hz tick.
            self.q_lead = torch.cat((self.q_lead, torch.tensor(
                np.maximum(np.floor(x["time_to_strike"][rows] / self.dt), 5) * self.dt, **f32)))
            self.q_family = torch.cat((self.q_family, torch.tensor(x["family"][rows].astype(np.int64), device=dev)))
            self.extra_steps = bool((x["family"][rows] >= 2).any())
            if cfg.extra_balance > 0:  # rows of the extra bank sorted by (stroke, speed bin, height bin)
                fam = torch.tensor(x["family"][rows].astype(np.int64), device=dev)
                speed = torch.bucketize(torch.tensor(np.linalg.norm(x["incoming_velocity"][rows], axis=1), **f32),
                                        torch.tensor(cfg.extra_speed_edges, **f32), right=True)
                height = torch.bucketize(torch.tensor(x["target_position_offset"][rows][:, 2], **f32),
                                         torch.tensor(cfg.extra_height_edges, **f32), right=True)
                key = fam * 9 + speed * 3 + height
                count = torch.bincount(key, minlength=36)
                self.extra_sorted = self.extra[torch.argsort(key, stable=True)]
                self.extra_cell_len, self.extra_cell_start = count, torch.cumsum(count, 0) - count
                full = (count.view(4, 9) >= 16)  # a cell needs a few rows to be a kind of ball
                self.extra_cell_count = full.sum(1)
                # per stroke its populated cells first: (4, 9) cell numbers
                self.extra_cells = torch.argsort((~full).long(), dim=1, stable=True)
        # --- per-env timeline -------------------------------------------------------------
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=dev)  # noqa: E731
        self.family, self.row = z(N, dtype=torch.long), z(N, dtype=torch.long)
        self.k, self.hold = z(N, dtype=torch.long), z(N, dtype=torch.long)
        self.wait = torch.full((N,), -1, dtype=torch.long, device=dev)  # ticks until the next ball; -1 = none scheduled
        self.ep_step = z(N, dtype=torch.long)
        self.since_stand = torch.full((N,), 10 ** 6, dtype=torch.long, device=dev)  # ticks since an entry from the stand
        self.delay = z(N, dtype=torch.bool)
        self.short = z(N, dtype=torch.bool)  # the current question was announced late
        self.rush = z(N, dtype=torch.bool)  # ... less than the shortest preparation of any clip ahead
        self.jit_pos, self.jit_vel = z(N, 3), z(N, 3)  # per-question target displacement
        self.mocap_out = z(N, dtype=torch.long)  # ticks left of the current mocap dropout
        self.mocap_pose = z(N, 7)  # the base pose held during it
        self.mocap_pose[:, 3] = 1.0
        self.direct = z(N, dtype=torch.bool)  # the current question's reference is a direct stroke (extra bank)
        self.free = z(N, dtype=torch.bool)  # ... asked without a pose (``extra_free``)
        self.notice = torch.ones(N, **f32)  # ... announced this long before its strike
        self._hold_joints = self.hold_ref[13:13 + NJ].clone()
        self.entry = torch.full((N,), -1, dtype=torch.long, device=dev)  # ticks into the entry handoff; -1 = none
        a, b, c = cfg.side_bounds  # lateral range per family: stand fh, stand bh, step fh, step bh
        self._side_lo = torch.tensor([a + 0.002, b + 0.002, -9.0, c + 0.002], **f32)
        self._side_hi = torch.tensor([b - 0.002, c - 0.002, a - 0.002, 9.0], **f32)
        kp_s, kd_s = stand_gains()
        self.stand_kp, self.stand_kd = torch.tensor(kp_s, **f32), torch.tensor(kd_s, **f32)
        self.policy_kp, self.policy_kd = torch.tensor(a3.KP, **f32), torch.tensor(a3.KD, **f32)
        self.action_lead = cfg.direct_action_lead_s + (
            (self.policy_kd / self.policy_kp)[self.stroke_joints] if cfg.direct_action_joint_lag else 0.0)
        half = 0.5 * (math.log(sim.cfg.pd_scale[1]) - math.log(sim.cfg.pd_scale[0]))
        self._pd_log = (0.5 * (math.log(sim.cfg.pd_scale[1]) + math.log(sim.cfg.pd_scale[0])), half)
        self.mocap_bias, self.mocap_rpy, self.target_bias = z(N, 3), z(N, 3), z(N, 3)
        self.target_err, self.target_err_late, self.refine_at = z(N, 3), z(N, 3), z(N)  # (time, y, z) the actor is told wrong
        self.target_z = z(N, 3)  # the streamed error's unit process (TaskCfg.target_stream_s)
        # a strike that moves during the stroke (TaskCfg.retime_probability): the frame of the old clock at which it
        # moves (-1 = it does not, or it has), by how many ticks, and since then the shift (s) and the time to the new
        # strike at which it happened (the reference's phase lag decays from the one over the other)
        self.rt_at, self.rt_ticks = torch.full((N,), -1, dtype=torch.long, device=dev), z(N, dtype=torch.long)
        self.rt_amp, self.rt_from = z(N), z(N)
        self._target_error = torch.tensor(cfg.target_error, **f32)
        self._refine_error = torch.tensor(cfg.target_refine_error, **f32)
        self._yz = torch.tensor((0.0, 1.0, 1.0), **f32)
        self._tape = None
        self._idle_pos, self._idle_vel = torch.tensor(IDLE_POS, **f32), torch.tensor(IDLE_VEL, **f32)
        if cfg.calibrate_streaming_planner:
            from .ft48_public_guard import coefficients
            self.stream_calibration = coefficients(self._idle_vel)
        # Device constants: nothing may be copied from the host inside a captured update.
        self._mocap_noise = torch.tensor(cfg.mocap_noise, **f32)
        self._mocap_rpy_noise = torch.tensor(cfg.mocap_rpy_noise, **f32)
        # --- metrics ----------------------------------------------------------------------
        self.motor_names = tuple(self.family_names)
        if cfg.v13_s3_preview:
            from .ft48_s3 import NAME
            self.motor_names += (NAME,)
        if cfg.v13_right_sha256:
            if cfg.v13_s3_preview or not cfg.v13_shadow_sha256 or len(self.family_names)!=6:
                raise ValueError("Incompatible right-step catalogue")
            # Reserve 7 for left S3. No change to the public six-style wire format.
            self.motor_names += ("step_left_video_forehand", "step_forehand")
        self.motor_count = len(self.motor_names)
        self._m = dict(strikes=z(self.motor_count), pos=z(self.motor_count), comp=z(self.motor_count), vb=z(self.motor_count), pos_err=z(self.motor_count), vel_err=z(self.motor_count), normal_err=z(self.motor_count),
                       short_strikes=z(self.motor_count), short_comp=z(self.motor_count), rush_strikes=z(self.motor_count), rush_comp=z(self.motor_count), table=z(self.motor_count),
                       return_err=z(self.motor_count), return_ok=z(self.motor_count), landing_err=z(self.motor_count), landing_ok=z(self.motor_count), face_rate=z(self.motor_count),
                       falls=z(1), resets=z(1), torque=z(1), torque_stroke=z(1), stroke_ticks=z(1), beyond=z(1), terms={})
        if self.mixed_six:
            self.flight_serial = z(N, dtype=torch.int32)
            self.ball_outcomes = z(N, 3, dtype=torch.bool)  # contact, legal return, already counted
            self._m["mixed_outcomes"] = z(3, 3)
            if cfg.v13_right_sha256:
                self._m["reviewed_health"] = z(9, 5)
            if self.heldout_ik_verified is not None:
                self._m["ik_verified_outcomes"] = z(3)
            if self.revised:
                self._m["stroke_sources"] = z(2*self.motor_count, 5)
                self._m["landing_samples"] = z(self.motor_count)
                self._m["style_locks"] = z(4)
                if self.early_prepare:
                    self._m["contact_commands"] = z(self.motor_count, 3)
                    if cfg.v11_packets:
                        if cfg.v12_bank:
                            self._m["v12"] = z(14,10)
                            self._contact_errors = z(N,5)
                        self._m["impact_angles"] = z(4)
                        self._impact_deg = z(N).fill_(-1.)
                        self._m["early_handoffs"] = z(1)
        if cfg.retime_probability > 0:  # per (earlier, unmoved, later): strikes, hits, racket along the velocity, landing, position
            self._m["retime"] = z(5, 3)
        if self.causal is not None:
            self._m["causal_counts"] = z(8)
        self._stroke_table = z(N)  # deepest table penetration since the announcement
        self.max_step_reward = self.dt * (sum(TRACK_WEIGHTS.values()) + cfg.racket_position
                                          + cfg.contact_face_weight + (1.2 if cfg.v12_tracking else 0.)
                                          + cfg.racket_velocity + cfg.racket_normal + cfg.racket_drive
                                          + (cfg.landing if cfg.professor_window_landing else 0.)
                                          + cfg.return_velocity + cfg.landing + cfg.racket_steady + (cfg.ball_proximity + cfg.stroke_imitation if self.revised else 0.)
                                          + cfg.stroke_waist_imitation + cfg.feet_position + cfg.feet_height + cfg.root_height
                                          + cfg.trunk_upright + cfg.feet_flat + cfg.station + cfg.feet_station
                                          + cfg.heading + cfg.feet_heading
                                          + cfg.direct_arm + cfg.direct_face + cfg.direct_drive + cfg.direct_action
                                          + cfg.left_arm + cfg.feet_slip + cfg.stance_command + cfg.waist_rest
                                          + cfg.direct_waist_roll + cfg.racket_blade
                                          + (cfg.causal_return_weight if self.causal is not None else 0.))

        if self.v12_sampler is not None:
            if cfg.v13_region_sha256:
                from .ft48_region import attach as attach_region, attach_stream
                region = attach_region(self)
                overlays = region.stream(self.causal.pose_tables, self.dt)
                attach_stream(self, overlays)
            elif cfg.v13_index:
                from .ft48_v13 import apply_routes, table
                apply_routes(self.causal.pose_tables, *table(), self.dt)
            if cfg.v14_sha256:
                from .ft48_v14 import revise
                revise(self)
            from .ft48_v12 import compact
            self.v12_events,self.v12_ticks = compact(self.causal.pose_tables)
            self.causal.tables = self.causal.pose_tables = None
            if getattr(self,"professor_labels",None) is not None:
                from .ft48_direct import handoff_mask
                self.professor_handoff = handoff_mask(self)
            if cfg.v13_shadow_sha256:
                from .ft48_shadow import attach, PATH as shadow_path
                if getattr(cfg, "v13_whole_preview", False):
                    if self.q_family.is_cuda:
                        raise ValueError("Offline CPU inspection only")
                    from .ft48_v13 import file_sha as preview_sha
                    screened = shadow_path.with_name("whole-screened.npz")
                    restored = shadow_path.with_name("whole-restore.npz")
                    repair = shadow_path.with_name("whole-repair.npz")
                    expanded = shadow_path.with_name("whole-next.npz")
                    reserve = shadow_path.with_name("whole-reserve.npz")
                    if reserve.is_file() and preview_sha(reserve) == cfg.v13_shadow_sha256:
                        attach(self, reserve)
                    elif expanded.is_file() and preview_sha(expanded) == cfg.v13_shadow_sha256:
                        attach(self, expanded)
                    elif repair.is_file() and preview_sha(repair) == cfg.v13_shadow_sha256:
                        attach(self, repair)
                    elif restored.is_file() and preview_sha(restored) == cfg.v13_shadow_sha256:
                        attach(self, restored)
                    elif screened.is_file() and preview_sha(screened) == cfg.v13_shadow_sha256:
                        attach(self, screened)
                    else:
                        attach(self, shadow_path.with_name("whole-preview.npz"))
                else:
                    attach(self)
            if cfg.v13_s3_preview:
                from .ft48_s3 import attach as attach_step
                attach_step(self)
            if cfg.v13_right_sha256:
                from .ft48_right import attach as attach_right
                attach_right(self)
                if cfg.v13_b_sha256:
                    from .ft48_b import attach as attach_b
                    attach_b(self)
                    if cfg.v13_c_sha256:
                        from .ft48_c import attach as attach_c
                        attach_c(self)
                        if cfg.v13_d_sha256:
                            from .ft48_d import attach as attach_d
                            attach_d(self)
                            if cfg.v14_sha256:
                                from .ft48_v14 import attach as attach_v14
                                attach_v14(self)
                                if cfg.teacher_p0_sha256 and not self.b_eval:
                                    from .ft48_teacher_p0 import attach as attach_p0
                                    attach_p0(self)
            print(f"V12 lossless replay: {len(self.causal.rows)} flights, "
                  f"{len(self.v12_events)} events for {self.v12_ticks.numel()} ticks",flush=True)

    # ------------------------------------------------------------------ random helpers
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def _randint(self, lo, hi, n):
        return torch.randint(int(lo), int(hi) + 1, (n,), generator=self.gen, device=self.device)

    # ------------------------------------------------------------------ questions and clock
    def set_training_iteration(self, iteration):
        if self.revised:
            # Establish the six swings first, then mix in the full plane and difficult
            # forecasts. This changes sampling weights only, never the original balls or clocks.
            fraction = min(1., max(0., (iteration - 1000) / 4000))
            self.teacher_share = 1. - .5 * fraction
            if self.cfg.fixed_notice_weights:
                self.notice_mix = fraction
            if self.cfg.v11_packets and self.cfg.planner_replay_split == "train":
                from .ft48_v11 import curriculum
                self.notice_mix, self.certified_mix, self.rally_mix = curriculum(iteration)
                if self.v12_sampler is not None:
                    self.v12_sampler.update(iteration)
                    # Natural short notice is supplied by the live predictor.
                    self.notice_mix = 0.
                    if self.cfg.v12_rally:
                        self.rally_mix = .40 * min(1.,max(0.,(iteration-5000)/25000))
            if self.cfg.face_final_std:
                alpha = min(1., max(0., iteration / self.cfg.face_decay_steps))
                self.face_width.fill_((1.-alpha)*self.cfg.racket_normal_std + alpha*self.cfg.face_final_std)

    def _draw_reset_start(self, n, stream):
        cfg, dev = self.cfg, self.device
        stand = self._rand(n) < cfg.stand_probability
        long = self._rand(n) < cfg.long_hold_probability
        hold = torch.where(stand, self._randint(*cfg.stand_hold_steps, n), torch.zeros(n, dtype=torch.long, device=dev))
        hold = torch.where(long, self._randint(*cfg.long_hold_steps, n), hold)
        # Reference-state starts: half begin at the announcement, half inside the stroke.
        mid = (~stand) & (hold == 0) & (self._rand(n) < cfg.midstroke_probability)
        if self.mixed_six:
            mid &= ~stream
        return stand, hold, mid

    def _new_mixed_question(self, ids, resetting=False, draw_start=False):
        """Draw FT48 commands or observed native flights with optional pose adapters."""
        n = len(ids)
        if self.family_weights is None:
            family = self._randint(0, self.family_count - 1, n)
        else:
            family = torch.multinomial(self.family_weights, n, replacement=True, generator=self.gen)
        cell_draw, ball_draw = self._rand(n), self._rand(n)
        prefer_teacher = (self._rand(n) < (self.teacher_share if self.revised else .25)) & (self.cfg.planner_replay_split == "train")
        row = torch.zeros_like(family)
        for f, (ordered, starts, counts) in enumerate(self.bin_pools):
            cell = (cell_draw * len(starts)).long()
            pick = ordered[starts[cell] + (ball_draw * counts[cell]).long()]
            teachers = self.teacher_pools[f]
            if hasattr(self, "p0_strata"):
                # Use the original draw stratum only to propose a physical slot.
                strata = self.p0_strata[f]
                pick = torch.where(prefer_teacher, strata[(ball_draw * len(strata)).long()], pick)
            elif len(teachers):
                pick = torch.where(prefer_teacher, teachers[(ball_draw * len(teachers)).long()], pick)
            row = torch.where(family == f, pick, row)
        revised = (self._rand(n) < self.cfg.causal_revision_share) & (self.cfg.planner_replay_split == "train")
        trace = self.causal.draw(family, self._rand(n), revised)
        if self.revised and self.cfg.planner_replay_split == "train":
            u = self._rand(n)
            # The V12 curriculum owns the full flight. Do not draw an obsolete
            # teacher by the prior family. Keep u above to preserve RNG alignment.
            if self.v12_sampler is None or not hasattr(self, 'p0_stream_lut'):
                for f, pool in enumerate(self.stream_teacher_pools):
                    if hasattr(self, 'p0_stream_lut'):
                        from .ft48_teacher_p0 import original_draw
                        offer = original_draw(self, f, u, stream=True)
                    else:
                        offer = pool[(u * len(pool)).long()]
                    trace = torch.where(prefer_teacher & (family == f), offer, trace)
        stream = self._rand(n) < self.cfg.causal_stream_probability
        if self.v12_sampler is not None:
            trace = self.v12_sampler.draw(self._rand(n),self._rand(n))
            # A legacy flight can end without a public stroke (wire code 0).
            # Use its real bank family until _reference_family sees a commitment.
            # Never use the last public packet to choose an earlier reference.
            family = torch.where(stream, self.q_family[self.causal.rows[trace]], family)
        row = torch.where(stream, self.causal.rows[trace], row)
        fixed = self.q_lead[row]
        if self.cfg.v11_packets and self.cfg.planner_replay_split == "train":
            from .ft48_v11 import delayed_lead
            fixed = delayed_lead(fixed, family, self._rand(n), self.notice_mix, self._randint(1, 3, n))
        if self.cfg.fixed_notice_weights and self.cfg.planner_replay_split == "train":
            # Delay a fixed announcement only. Never disclose an unavailable future prediction.
            bucket = torch.searchsorted(self.notice_cdf, self._rand(n), right=True)
            ticks = self.notice_lower[bucket] + (self._rand(n) * self.notice_span[bucket]).long()
            fixed = torch.where(self._rand(n) < self.notice_mix, torch.minimum(fixed, ticks*self.dt), fixed)
        certified = torch.zeros_like(stream)
        if getattr(self, "short_ready_rows", None) is not None:
            # Cap reuse of the small certified library. Never retime a recorded flight.
            draw = self._rand(n)
            for f, pool in enumerate(self.short_ready_rows):
                chance = self.certified_mix if self.cfg.v11_packets else .02*self.notice_mix
                short = ~stream & (family == f) & (draw < chance)
                certified = certified | short
                row = torch.where(short, pool[(ball_draw * len(pool)).long()], row)
                fixed = torch.where(short, .16, fixed)
        pose = None
        if hasattr(self, "p0_strata"):
            from .ft48_teacher_p0 import choose_fixed
            from .ft48_region import start_pose
            from .ft48_right import eligible_start
            pose = start_pose(self, ids, resetting)
            fresh = eligible_start(self, ids, resetting)
            if draw_start:
                start = self._draw_reset_start(n, stream)
                mid = start[2]
            else:
                mid = torch.zeros_like(stream)
            row, fixed = choose_fixed(self, ids, row, stream, fixed, prefer_teacher,
                                      cell_draw, pose, fresh, mid, certified)
        lead = torch.where(stream, self.causal.start[trace], fixed)
        notice = torch.where(stream, self.causal.notice_lead[trace], fixed)
        if getattr(self, "fixed_forehands", None) is not None:
            from .ft48_forehand import fixed_family
            family = fixed_family(self.fixed_forehands, row, family, stream, lead, self.q_lead[row])
        if getattr(self, "region_codes", None) is not None:
            from .ft48_region import draw
            family = draw(self, row, family, stream, lead, ids, resetting, pose=pose)
        self.causal_id[ids], self.causal_active[ids] = trace, stream
        if hasattr(self, "p0_draw_src"):
            from .ft48_teacher_p0 import drawn
            drawn(self, ids, row, stream, trace)
        if getattr(self, "s3_enabled", False):
            self.s3_fresh[ids] = resetting
        if getattr(self,"right_enabled",False):
            from .ft48_right import eligible_start
            self.right_fresh[ids] = eligible_start(self, ids, resetting)
        self.causal_pose[ids] = -1
        self.family[ids], self.row[ids], self.notice[ids] = family, row, lead
        self.short[ids] = (notice >= self.cfg.short_notice_min_s) & (notice < self.T[family])
        self.rush[ids] = (notice > 0) & (notice < self.cfg.short_notice_min_s)
        self.k[ids] = STRIKE_FRAME - torch.round(lead / self.dt).long()
        self.wait[ids] = -1
        self._stroke_table[ids] = 0.
        self.ball_outcomes[ids] = False
        if self.cfg.v11_packets:
            self._impact_deg[ids] = -1.
            if self.v12_sampler is not None:
                self._contact_errors[ids] = 0.
        if self.revised:
            self.flight_serial[ids] += 1
        if draw_start:
            return start

    def _new_question(self, ids, resetting=False):
        """Draw a bank row for ``ids`` and start its clock at the announcement frame."""
        if self.mixed_six:
            self._new_mixed_question(ids, resetting=resetting)
            return
        cfg, n = self.cfg, len(ids)
        family = self._randint(0, self.family_count - 1, n)
        row = torch.zeros(n, dtype=torch.long, device=self.device)
        use_plane = self._rand(n) < cfg.plane_probability
        u = self._rand(n)
        # Drawn only when enabled, so the question stream of earlier evaluations is unchanged.
        use_low = self._rand(n) < cfg.low_probability if cfg.low_probability > 0 else torch.zeros_like(use_plane)
        use_high = (self._rand(n) < cfg.high_probability) & ~use_low if cfg.high_probability > 0 else torch.zeros_like(use_plane)
        special = use_low | use_high
        reach = torch.zeros(n, device=self.device)  # lateral displacement of an edge question
        if cfg.edge_probability > 0:  # drawn only when enabled
            use_edge = (self._rand(n) < cfg.edge_probability) & ~special
            outer = self._rand(n) < 0.5  # the family's upper (left) edge, else its lower (right) one
            if cfg.edge_split_only:
                use_edge = use_edge & (family <= 1)
                outer = family == 0  # stand forehand moves left over the split, stand backhand right
            reach = torch.where(use_edge, self._rand(n) * cfg.edge_overreach * torch.where(outer, 1.0, -1.0), reach)
            special = special | use_edge
        for f in range(self.family_count):
            mask = family == f
            for pool, pick in ((self.planes[f], mask & use_plane & ~special), (self.pools[f], mask & ~use_plane & ~special),
                               (self.lows[f], mask & use_low), (self.highs[f], mask & use_high)):
                row = torch.where(pick, pool[(u * len(pool)).long().clamp(max=len(pool) - 1)], row)
            if cfg.edge_probability > 0:
                for pool, pick in ((self.edges[f][0], mask & use_edge & ~outer), (self.edges[f][1], mask & use_edge & outer)):
                    row = torch.where(pick, pool[(u * len(pool)).long().clamp(max=len(pool) - 1)], row)
        extra = torch.zeros_like(use_plane)
        if self.extra is not None:  # drawn only when enabled
            extra = self._rand(n) < cfg.extra_probability
            pick = self.extra[(self._rand(n) * len(self.extra)).long().clamp(max=len(self.extra) - 1)]
            if cfg.extra_balance > 0:  # drawn only when enabled
                f = self.q_family[pick]
                cells = self.extra_cell_count[f]
                j = (self._rand(n) * cells).long().clamp(max=8)
                cell = f * 9 + self.extra_cells[f, j]
                size = self.extra_cell_len[cell]
                inside = (self._rand(n) * size).long().clamp(max=len(self.extra_sorted) - 1)
                even = self.extra_sorted[(self.extra_cell_start[cell] + inside).clamp(max=len(self.extra_sorted) - 1)]
                pick = torch.where((self._rand(n) < cfg.extra_balance) & (cells > 0) & (size > 0), even, pick)
            row = torch.where(extra, pick, row)
            if cfg.extra_free > 0:  # drawn only when enabled
                self.free[ids] = extra & (self._rand(n) < cfg.extra_free)
            family = torch.where(extra, self.q_family[row], family)
            reach = torch.where(extra, torch.zeros_like(reach), reach)
            use_low, use_plane = use_low & ~extra, use_plane | extra  # no plane move: they are on the deploy plane
        self.family[ids], self.row[ids] = family, row
        lead = self.q_lead[row]
        if self.extra is not None and cfg.extra_notice_stretch[0] > 0:  # drawn only when enabled
            early = extra & (self._rand(n) < cfg.extra_notice_stretch[0])
            more = torch.round(self._rand(n) * cfg.extra_notice_stretch[1] / self.dt) * self.dt
            lead = torch.where(early, lead + more, lead)
        if self.extra is not None and cfg.extra_notice_floor[0] > 0:  # drawn only when enabled
            share, lo, hi = cfg.extra_notice_floor
            floor = torch.round((lo + self._rand(n) * (hi - lo)) / self.dt) * self.dt
            lead = torch.where(extra & (self._rand(n) < share) & (lead < floor), floor, lead)
        if self.extra is not None and cfg.extra_notice_late[0] > 0:  # drawn only when enabled
            share, lo, hi = cfg.extra_notice_late
            late = torch.round((lo + self._rand(n) * (hi - lo)) / self.dt) * self.dt
            lead = torch.where(extra & (family < 2) & (self._rand(n) < share) & (late < lead), late, lead)
        short = torch.zeros(n, dtype=torch.bool, device=self.device)
        if self.short_any:  # no draws otherwise: the question stream of earlier evaluations is unchanged
            low = cfg.short_notice_min_s
            late = torch.ceil((low + self._rand(n) * (self.T[family] - low).clamp_min(0.0)) / self.dt - 1e-4) * self.dt
            short = (self._rand(n) < self.short_p[family]) & (late < lead - 1e-6) & ~extra
            lead = torch.where(short, late, lead)
        rush = torch.zeros(n, dtype=torch.bool, device=self.device)
        if cfg.rush_probability > 0:  # drawn only when enabled
            a, b = cfg.rush_notice_s
            late = torch.ceil((a + self._rand(n) * (b - a)) / self.dt - 1e-4) * self.dt
            rush = (self._rand(n) < cfg.rush_probability) & (late < lead - 1e-6) & ~extra
            lead = torch.where(rush, late, lead)
        self.direct[ids], self.notice[ids] = extra, lead
        self.short[ids] = short & ~rush & ~extra
        self.rush[ids] = rush | extra  # scored together: questions announced less than any clip's preparation ahead
        if cfg.target_jitter_pos > 0 or cfg.target_jitter_vel > 0:  # drawn only when enabled
            self.jit_pos[ids] = (self._rand(n, 3) * 2 - 1) * cfg.target_jitter_pos
            self.jit_vel[ids] = (self._rand(n, 3) * 2 - 1) * cfg.target_jitter_vel
        elif cfg.edge_probability > 0:
            self.jit_pos[ids] = 0.0
        if cfg.edge_probability > 0:
            self.jit_pos[ids, 1] += reach
        if cfg.low_on_plane > 0 and cfg.low_probability > 0:  # drawn only when enabled
            move = use_low & (self._rand(n) < cfg.low_on_plane)
            x = cfg.plane_x[0] + self._rand(n) * (cfg.plane_x[1] - cfg.plane_x[0])
            self.jit_pos[ids, 0] = torch.where(move, x - self.q_pos[row, 0], self.jit_pos[ids, 0])
        if cfg.plane_shift > 0:  # drawn only when enabled
            move = ~use_plane & ~use_low & (self._rand(n) < cfg.plane_shift)
            x = cfg.plane_x[0] + self._rand(n) * (cfg.plane_x[1] - cfg.plane_x[0])
            self.jit_pos[ids, 0] = torch.where(move, x - self.q_pos[row, 0], self.jit_pos[ids, 0])
        if cfg.side_consistent:
            # The policy is not told which stroke is meant: it can only read it from where the ball is.
            # A displaced target must therefore stay on its own stroke's side of the lateral boundaries,
            # or the same position is asked as a forehand and as a backhand and the policy learns a blend.
            y = self.q_pos[row, 1] + self.jit_pos[ids, 1]
            lo, hi = self._side_lo[family], self._side_hi[family]
            if self.extra is not None and not self.extra_steps:  # all stand strokes over the whole side: only the split binds
                split = cfg.side_bounds[1]
                lo = torch.where(extra, torch.where(family % 2 == 0, -9.0, split + 0.002), lo)
                hi = torch.where(extra, torch.where(family % 2 == 0, split - 0.002, 9.0), hi)
            self.jit_pos[ids, 1] += (y.clamp(lo, hi) - y)
        if self.planner_replay is not None:
            replay = self.planner_replay
            trace = replay.draw(family, self._rand(n), self._rand(n) < cfg.planner_replay_probability)
            # A transferred revision may move a new ball across its committed hand boundary.
            # Keep the original question in that case; do not teach an unexecutable hand switch.
            y = self.q_pos[row, 1] + self.jit_pos[ids, 1]
            split = cfg.side_bounds[1]
            supported = torch.where(family % 2 == 0, y + replay.max_y[trace] <= split,
                                    y + replay.min_y[trace] >= split)
            trace = torch.where(supported, trace, 0)
            self.planner_trace[ids] = trace
            lead = torch.where(trace > 0, replay.notice[trace], lead)
            self.notice[ids] = lead
            self.short[ids] = torch.where(trace > 0, (lead >= cfg.short_notice_min_s) & (lead < self.T[family]), self.short[ids])
            self.rush[ids] = torch.where(trace > 0, lead < cfg.short_notice_min_s, self.rush[ids])
        if self.causal is not None:
            trace = self.causal.draw(family, self._rand(n), (self._rand(n) < cfg.causal_revision_share) & (cfg.planner_replay_split == "train"))
            active = self._rand(n) < cfg.causal_stream_probability
            chosen = self.causal.rows[trace]
            self.causal_id[ids], self.causal_active[ids] = trace, active
            self.row[ids] = torch.where(active, chosen, row)
            self.jit_pos[ids] = torch.where(active[:,None], self.causal.intercept[trace]-self.q_pos[chosen], self.jit_pos[ids])
            self.jit_vel[ids] = torch.where(active[:,None], 0., self.jit_vel[ids])
            lead = torch.where(active, self.causal.start[trace], lead)
            self.notice[ids] = lead
        self._stroke_table[ids] = 0.0
        self.k[ids] = STRIKE_FRAME - torch.round(lead / self.dt).long()
        self.wait[ids] = -1
        self.target_bias[ids] = self._randn(n, 3) * cfg.target_bias
        if max(cfg.target_error) > 0 and cfg.target_stream_s > 0:  # drawn only when enabled
            self.target_z[ids] = self._randn(n, 3)
        elif max(cfg.target_error) > 0:  # drawn only when enabled
            horizon = 0.3 + 0.7 * lead.clamp(max=0.6) / 0.40
            self.target_err[ids] = self._randn(n, 3) * self._target_error * horizon[:, None]
            lo, hi = cfg.target_refine_tts
            self.refine_at[ids] = lo + self._rand(n) * (hi - lo)
            self.target_err_late[ids] = self._randn(n, 3) * self._refine_error
        if cfg.retime_probability > 0:  # drawn only when enabled
            lo, hi = cfg.retime_tts
            new = torch.round((lo + self._rand(n) * (hi - lo)) / self.dt)  # ticks to the new strike when it moves
            most = round(cfg.retime_max_s / self.dt)
            ticks = torch.round(self._randn(n) * cfg.retime_shift_s / self.dt).clamp(-most, most)
            cap = torch.floor((cfg.retime_rate - 1) / 1.5 * (new - cfg.retime_settle_s / self.dt) + 1e-4).clamp_min(0.0)
            ticks = torch.minimum(torch.maximum(ticks, -cap), cap)
            old = new - ticks  # ticks to the old strike on that tick: after the announcement, before the strike
            on = (self._rand(n) < cfg.retime_probability) & (ticks != 0) & (old >= 1) & (old <= torch.round(lead / self.dt) - 1)
            self.rt_at[ids] = torch.where(on, STRIKE_FRAME - old.long(), torch.full_like(self.k[ids], -1))
            self.rt_ticks[ids] = torch.where(on, ticks.long(), torch.zeros_like(self.k[ids]))
            self.rt_amp[ids], self.rt_from[ids] = 0.0, 0.0

    def advance(self):
        """One control tick of the exogenous rally clock."""
        c_link = getattr(self, "c_recovery", None)
        preceding = self.tape() if c_link is not None else None
        cfg = self.cfg
        held = self.hold > 0
        self.hold = (self.hold - 1).clamp(min=0)
        self.k = self.k + (~held).long()
        self.ep_step += 1
        self.since_stand += 1
        self.entry = torch.where(self.entry >= 0, self.entry + 1, self.entry)
        self.entry = torch.where(self.entry.float() * self.dt >= cfg.entry_handoff_s, torch.full_like(self.entry, -1), self.entry)
        # From +0.5 s after the strike the next ball is scheduled once.
        schedule = (self.k >= NEXT_BALL_FRAME) & (self.wait < 0) & ~held
        n = int(self.N)
        arrival = self._randint(*cfg.next_ball_steps, n)
        arrival = torch.where(self._rand(n) < cfg.immediate_probability, torch.zeros_like(arrival), arrival)
        arrival = torch.where(self._rand(n) < cfg.dwell_probability, self._randint(*cfg.dwell_steps, n), arrival)
        self.wait = torch.where(schedule, arrival, self.wait)
        arrived = (self.wait == 0) & ~held
        if self.rally_mix:
            # Keep the body state, policy history and actuation queue. Only
            # replace the exogenous question, once, after the old hit window.
            if cfg.v12_rally and cfg.planner_replay_split == "train":
                # An immediate handoff or a later one during braking. Conditional
                # second draw keeps the total handoff probability unchanged.
                early = self.rally_mix * .625
                later = (self.rally_mix-early)/(1.-early)
                prob = torch.where(self.k==STRIKE_FRAME+7, early,
                                   torch.where(self.k==STRIKE_FRAME+12,later,0.))
                fast = ~held & (self._rand(n)<prob)
            else:
                fast = (self.k == STRIKE_FRAME + 7) & ~held & (self._rand(n) < self.rally_mix)
            arrived = arrived | fast
            self._m["early_handoffs"] += fast.sum()
        self.wait = torch.where(self.wait > 0, self.wait - 1, self.wait)
        self.k = self.k.clamp(max=LAST_FRAME)
        ids = arrived.nonzero().flatten()
        if c_link is not None:
            c_link.advance(ids, self.k, preceding)
        if len(ids):
            self._new_question(ids)
        if cfg.retime_probability > 0:  # the strike moves: the clock jumps, the reference's phase does not (_reference)
            move = (self.k == self.rt_at) & ~held & (self.rt_at >= 0)
            self.k = torch.where(move, self.k - self.rt_ticks, self.k)
            self.rt_amp = torch.where(move, self.rt_ticks.float() * self.dt, self.rt_amp)
            self.rt_from = torch.where(move, (STRIKE_FRAME - self.k).float() * self.dt, self.rt_from)
            self.rt_at = torch.where(move, torch.full_like(self.rt_at, -1), self.rt_at)
        if max(cfg.target_error) > 0 and cfg.target_stream_s > 0:  # drawn only when enabled
            keep = math.exp(-self.dt / cfg.target_stream_s)
            self.target_z = keep * self.target_z + math.sqrt(1 - keep * keep) * self._randn(n, 3)
        if cfg.mocap_dropout_rate > 0:  # drawn only when enabled
            a, b = cfg.mocap_dropout_s
            start = (self.mocap_out == 0) & (self._rand(n) < cfg.mocap_dropout_rate * self.dt)
            ticks = torch.round((a + self._rand(n) * (b - a)) / self.dt).long().clamp(min=1)
            self.mocap_pose = torch.where(start[:, None], self.sim.state()[:, :7], self.mocap_pose)
            self.mocap_out = torch.where(start, ticks, (self.mocap_out - 1).clamp(min=0))
        self._tape = None

    def _teacher_pair(self, row, family):
        if getattr(self,"right_enabled",False):
            # A step uses a whole trajectory, never an index into the six-style parameter table.
            external = family >= 6
            family = torch.where(external, 0, family)
        if getattr(self, "s3_enabled", False):
            from .ft48_s3 import active
            seventh = family == 6
            family = torch.where(seventh, 2, family)
        pair = self.teacher_pairs[row, family]
        if getattr(self, "region_pairs", None) is not None:
            changed = (~self.causal_active & (family != self.q_family[row])
                       & (family % 2 == 0) & (row < self.professor_count))
            candidate = self.region_pairs[row.clamp_max(self.professor_count), family//2]
            pair = torch.where(changed, candidate, pair.long())
            if getattr(self, "region_stream_pair", None) is not None:
                # Other poses and uncommitted flights keep their original supervision.
                slot = self.causal_id
                use = (self.causal_active & (self.causal_pose == 0)
                       & (self.region_stream_code[slot] == family + 1))
                pair = torch.where(use, self.region_stream_pair[slot], pair)
            if getattr(self, "shadow_enabled", False):
                from .ft48_shadow import index
                key = index(self, row, family, self._causal_tick())
                pair = torch.where((key > 0) & ~self.shadow_direct[key], self.shadow_pair[key], pair)
            if getattr(self, "s3_enabled", False):
                key = active(self, self._causal_tick())
                pair = torch.where(seventh & (row == self.row), self.s3_pair[key], pair)
            if getattr(self,"right_enabled",False):
                pair = torch.where(external,0,pair)
            return pair
        if getattr(self, "fixed_forehands", None) is not None:
            from .ft48_forehand import teacher_pair
            return teacher_pair(self.fixed_forehands, row, family, self.causal_active,
                                self.notice, self.q_lead[row], pair)
        return pair

    def _reference_family(self, public=None):
        """Use the committed public stroke, which can differ from the fixed-command choice."""
        if getattr(self, "selector", None) is None:
            return self.family
        code = (self._causal_tick() if public is None else public)[:, 10].long()
        return torch.where(self.causal_active & (code > 0), code - 1, self.family)

    def _reference(self, public=None, family=None):
        """Reference state (N, 75) and public clock for the current timeline."""
        if public is None and getattr(self, "causal", None) is not None:
            public = self._causal_tick()
        if family is None:
            family = self.family if getattr(self, "selector", None) is None else self._reference_family(public)
        f, k = family, self.k
        T, L = self.T[f], self.L[f]
        step = None
        if self.extra is not None and self.extra_steps:  # a direct step: the clip's preparation fits the notice
            step = self.direct & (f >= 2)
            T = torch.where(step, self.notice.clamp_min(self.dt), T)
            L = torch.where(step, torch.maximum(T, torch.full_like(T, self.cfg.extra_step_lead_s)), L)
        true = (STRIKE_FRAME - k).float() * self.dt  # the clock: time to the strike
        r, pace = true, None  # the reference's phase, and how fast it runs against the clock
        if self.cfg.retime_probability > 0:  # the strike moved during this stroke: the phase closes the gap smoothly
            settle = self.cfg.retime_settle_s
            span = (self.rt_from - settle).clamp_min(self.dt)
            x = ((true - settle) / span).clamp(0.0, 1.0)
            r = true - self.rt_amp * x * x * (3 - 2 * x)
            pace = 1 - self.rt_amp * 6 * x * (1 - x) / span
        u = (r / T).clamp(0.0, 1.0)
        smooth = u * u * (3 - 2 * u)
        src = r + (L - T) * smooth
        pre_frame = torch.round(STRIKE_FRAME - src / self.dt).long().clamp(min=0)
        rate = torch.where(r > 0, 1 + (L - T) / T * 6 * u * (1 - u), torch.ones_like(r))
        frame = torch.where(r > 0, pre_frame, k)
        startup = self.hold > 0
        in_hold = startup | (k >= LAST_FRAME)
        ref = self.clip[f, frame].clone()
        use_v7 = getattr(self.cfg, "smooth_forehands", False)
        if use_v7 and not getattr(self.cfg, "professor_timing", False):
            from .mixed_six import use_smooth_forehand
            lead = torch.where(self.causal_active, self.first_forecast[self.causal_id], self.notice)
            ref = torch.where(use_smooth_forehand(lead, f)[:, None], ref, self.original_clip[f, frame])
            if getattr(self.cfg, "shared_forehands", False):
                from .mixed_six import shared_forehand_weight
                # First visible notice is fixed for the stroke. Never switch on the countdown.
                weight = shared_forehand_weight(lead, f)
                shared = torch.lerp(self.shared_base[f, frame], self.fast_clip[f, frame], weight[:, None])
                ref = torch.where(weight[:, None] > 0, shared, ref)
        clip_window = getattr(self, "window_coeff", None) is not None
        direct_window = getattr(self, "direct_window", None) is not None
        fit_clip = getattr(self, "_fit_window", False)
        fit_direct = getattr(self, "_fit_direct_window", False)
        if clip_window or direct_window or fit_clip or fit_direct:
            # Time-warping rounded frames causes duplicated/skipped poses, especially on steps.
            # Interpolate the source sample before superposing the C2 correction.
            phase = (STRIKE_FRAME - src / self.dt).clamp(0, LAST_FRAME)
            left = phase.long()
            w = (phase - left)[:, None]
            first = self.clip[f, left]
            last = self.clip[f, (left + 1).clamp_max(LAST_FRAME)]
            interp = torch.lerp(first, last, w)
            quat = last[:, 3:7]
            quat = torch.where((quat * first[:, 3:7]).sum(-1, keepdim=True) < 0, -quat, quat)
            interp[:, 3:7] = torch.nn.functional.normalize(torch.lerp(first[:, 3:7], quat, w), dim=-1)
            use = torch.full_like(r, fit_clip, dtype=torch.bool)
            if clip_window:
                use |= (self.row < self.bank_rows) & (self.window_index[self.row.clamp_max(self.bank_rows - 1)] != 0)
            if direct_window:
                ix, _, fitted = self._direct_window_rows(self._extra_row(self.row))
                use |= self.direct & fitted & (ix != 0) & ~self.free
            if fit_direct:
                use |= self.direct
            ref = torch.where((use & (r > 0))[:, None], interp, ref)
        ref[:, 7:13] *= rate[:, None]
        ref[:, 13 + NJ:] *= rate[:, None]
        tts = torch.where(startup, torch.full_like(r, IDLE_TTS), true)
        adapter_t = T
        if getattr(self, "mixed_six", False):
            adapter_t = torch.where(f == 1, .60, .50)
        a, b, da, db = _envelope(-torch.where(startup, tts, r), adapter_t)
        if getattr(self.cfg, "professor_timing", False):
            use = ((f == 2) | (f == 4)) & ~startup
            a, b, da, db = (torch.where(use, value, old) for value, old in
                             zip(self.forehand_weights[frame].unbind(1), (a, b, da, db)))
        row = self.row
        if getattr(self, "selector", None) is not None:
            pair = self._teacher_pair(row, f)
            waist, dq, ddq = self.teacher_params[pair.long()].split((3, 7, 7), dim=1)
            known = pair != 0
        else:
            dq, ddq = self.q_dq[row], self.q_ddq[row]
            if getattr(self, "revised", False):
                known, waist = self.has_teacher[row], self.waist_adapter[row]
        if getattr(self, "revised", False):
            a, b, da, db = (value * known for value in (a, b, da, db))
        arm_q = 13 + self.arm
        arm_qd = 13 + NJ + self.arm
        ref[:, arm_q] += a[:, None] * dq + b[:, None] * ddq
        ref[:, arm_qd] += da[:, None] * dq + db[:, None] * ddq
        if getattr(self, "revised", False):
            ref[:, 13 + self.waist_joints] += a[:, None] * waist
            ref[:, 13 + NJ + self.waist_joints] += da[:, None] * waist
        if getattr(self.cfg, "shared_forehands", False):
            from .mixed_six import recover_forehands
            joints = self.stroke_joints
            lift = self.forehand_lift[pair.long()] if self.forehand_lift is not None else torch.zeros_like(r)
            ref[:, 13+joints], ref[:, 13+NJ+joints] = recover_forehands(
                -r, f, lift, ref[:, 13+joints], ref[:, 13+NJ+joints], self.hold_ref[13+joints])
        if getattr(self, "short_ready_rows", None) is not None:
            from .mixed_six import short_ready_weight
            short = (~self.causal_active & self.short_ready_mask[row] & (self.q_family[row] == f)
                     & ((self.notice-.16).abs() < 1e-6) & (true > .10+1e-6))
            w, dw = short_ready_weight(true[:, None])
            joints = self.stroke_joints
            angle, speed = ref[:, 13+joints], ref[:, 13+NJ+joints]
            rest = self.hold_ref[13+joints]
            ref[:, 13+joints] = torch.where(short[:, None], rest+w*(angle-rest), angle)
            ref[:, 13+NJ+joints] = torch.where(short[:, None], w*speed+dw*(angle-rest), speed)
        if getattr(self, "adaptive", False) and self.cfg.compact_notice_s:
            # Fixed, short shots 4/5 only. Ease in from ready rather than jump to a preloaded
            # shoulder. Preserve the certified impact and its final 60 ms exactly.
            short = (~self.causal_active & ((f == 3) | (f == 4)) &
                     (self.notice <= self.cfg.compact_notice_s) & (true > .06))
            span = (self.notice - .06).clamp_min(self.dt)
            x = ((self.notice - true) / span).clamp(0., 1.)
            mix = (x.square() * (3 - 2*x))[:, None]
            rate_mix = (6*x*(1-x) / span)[:, None]
            joints = self.stroke_joints
            angle = ref[:, 13+joints]
            speed = ref[:, 13+NJ+joints]
            rest = self.hold_ref[13+joints]
            ref[:, 13+joints] = torch.where(short[:,None], torch.lerp(rest, angle, mix), angle)
            ref[:, 13+NJ+joints] = torch.where(short[:,None], mix*speed + rate_mix*(angle-rest), speed)
        if getattr(self, "window_coeff", None) is not None:
            from .stroke_window import basis
            coeff = self.window_coeff[self.window_index[row.clamp_max(self.bank_rows - 1)]]
            bq, bv, _ = basis(-r, self.window_centers, torch.clamp_min)
            joints = self.window_joints
            ref[:, 13 + joints] += (bq[:, None] @ coeff).squeeze(1)
            ref[:, 13 + NJ + joints] += (bv[:, None] @ coeff).squeeze(1)
        if self.extra is not None:
            direct = self._direct(row, r)
            if step is not None:  # root, legs and left arm of the step clip under the direct waist and right arm
                direct = torch.where((step[:, None] & ~self._stroke_cols[None]), ref, direct)
            ref = torch.where(self.direct[:, None], direct, ref)
        if pace is not None:  # every rate above is per second of phase
            ref[:, 7:13] *= pace[:, None]
            ref[:, 13 + NJ:] *= pace[:, None]
        if public is not None:
            # The same reference is used by reset, tracking, termination and imagined rollouts.
            # A privileged final-hand clip would otherwise disclose the answer via RSI as well.
            true_side = torch.where(self.family % 2 == 0, 1., -1.)
            same = public[:,8] == true_side
            if self.mixed_six:
                same = public[:,10] == f + 1
                if getattr(self, "selector", None) is not None:
                    same &= known
            neutral = self.causal_active & ~same
            ref = torch.where(neutral[:,None], self.hold_ref[None], ref)
            if getattr(self, "revised", False):
                # A pending hand has a public preparation independent of the answer and row adapter.
                pending = self.causal_active & (public[:,8] != 0) & (public[:,10] == 0)
                prep_id = (public[:,8] < 0).long()
                if self.early_prepare:
                    pending = self.causal_active & (public[:,9] > 0) & (public[:,10] == 0)
                    prep_id = (public[:,11].long() - 1).clamp_min(0)
                public_frame = (STRIKE_FRAME - torch.round((true + public[:,6]) / self.dt)).long().clamp(0, LAST_FRAME)
                prep = self.side_ready[prep_id, public_frame]
                if use_v7 and not self.cfg.reachable:
                    prep = torch.where(use_smooth_forehand(lead, prep_id)[:, None], prep,
                                       self.original_ready[prep_id, public_frame])
                if self.adaptive:
                    # An early uncertain forecast can move the arm toward a common ready pose.
                    common = self.common_ready[public_frame]
                    neutral = (public[:,8] == 0) & (true + public[:,6] > .60 + 1e-8)
                    if getattr(self.cfg, "reachable", False):
                        neutral = public[:,8] == 0
                    prep = torch.where(neutral[:,None], common, prep)
                ref = torch.where(pending[:,None], prep, ref)
        if getattr(self,"professor_labels",None) is not None:
            from .ft48_direct import active_mask, use_direct
            labels = self.professor_labels[row]
            allow = active_mask(labels,f,self.q_family[row],self.causal_active,row<self.professor_count,
                                self.notice,public,in_hold)
            allow &= ~self.causal_active | self.professor_handoff[self.causal_pose.clamp_min(0), self.causal_id]
            ref = use_direct(ref,self.hold_ref,self.stroke_joints,self.soft_lo,self.soft_hi,labels,true,allow)
        if getattr(self, "shadow_enabled", False):
            from .ft48_shadow import reference
            ref = reference(self, public, f, ref, true, in_hold)
        if getattr(self,"right_enabled",False):
            from .ft48_right import reference as step_reference
            ref = step_reference(self,public,ref,true,in_hold)
        if getattr(self, "b_enabled", False):
            from .ft48_b import reference as reference_b
            ref = reference_b(self, public, ref, true)
        ref = torch.where(in_hold[:, None], self.hold_ref[None], ref)
        return ref, tts, in_hold, startup

    def _load(self):
        """Gravity's command offset of the stroke joints for the current reference of a direct stroke (N, 10)."""
        joints = self.stroke_joints
        if self.extra is None or not hasattr(self, "_blend"):
            return torch.zeros(self.N, len(joints), device=self.device)
        i = self._extra_row(self.row)
        hold = self.hold_load[joints]
        return (hold + self._blend[:, joints] * (self.extra_load[i][:, joints] - hold)) * self.direct[:, None].float()

    def _extra_row(self, row):
        """Index of bank row ``row`` in the extra bank's pose tables (row 0 for a bank without poses)."""
        i = (row - self.extra[0]).clamp(min=0)
        return i if getattr(self, "extra_posed", True) else torch.zeros_like(i)

    def _smooth(self, tts, in_hold):
        """Weight of each joint's action in the smoothness terms this tick (N, NJ): 1, less for a joint going
        ahead of the cubic before the strike of a direct stroke (``TaskCfg.extra_front_smooth``)."""
        cfg = self.cfg
        w = torch.ones(self.N, NJ, device=self.device)
        if self.extra is None or cfg.extra_front_load <= 0:
            return w
        i = self._extra_row(self.row)
        on = (self.direct & (tts > 0) & ~in_hold.bool())[:, None].float()
        relief = (1 - cfg.extra_front_smooth) * (self.extra_front[i] / cfg.extra_front_load).clamp(0.0, 1.0)
        urgent = self._urgency()
        if urgent is not None:
            relief = torch.maximum(relief, (1 - cfg.extra_urgent_smooth) * urgent)
        return w - on * relief

    def _approach(self, tts, in_hold):
        """Share of the pose terms dropped this tick (N,): an urgent direct stroke on its way to the strike
        (``TaskCfg.extra_urgent_free``)."""
        cfg = self.cfg
        urgent = self._urgency() if cfg.extra_urgent_free > 0 and self.extra is not None else None
        if urgent is None:
            return torch.zeros_like(tts)
        on = (self.direct & ~in_hold.bool() & (tts > cfg.extra_urgent_free_window_s)).float()
        return cfg.extra_urgent_free * urgent.amax(-1) * on

    def _urgency(self):
        """How urgent the current stroke is for each joint (N, NJ) in [0, 1]: by its announcement time, for waist
        and right arm (``TaskCfg.extra_urgent_load``). None when off."""
        cfg = self.cfg
        if cfg.extra_urgent_load <= 0:
            return None
        late, early = cfg.extra_urgent_notice
        u = ((early - self.notice) / (early - late)).clamp(0.0, 1.0)
        joints = torch.zeros(NJ, device=u.device)
        joints[list((2, 5, 8) + RIGHT_ARM)] = 1.0
        return u[:, None] * joints

    def _front_load(self, strike_q):
        """Time-warp strength per row and joint (N, NJ) of direct strokes: see ``TaskCfg.extra_front_load``."""
        cfg = self.cfg
        c = torch.zeros_like(strike_q)
        if cfg.extra_front_load <= 0:
            return c
        arm = torch.tensor(RIGHT_ARM[1:2], device=strike_q.device)  # the shoulder roll
        travel = strike_q[:, arm]
        pose = self.hold_ref[13:13 + NJ][arm] + travel
        left = torch.where(travel > 0, self.soft_hi[arm] - pose, pose - self.soft_lo[arm])  # to the limit ahead
        far, near = cfg.extra_front_margin
        c[:, arm] = cfg.extra_front_load * ((far - left) / (far - near)).clamp(0.0, 1.0) * ((travel.abs() - 0.4) / 0.4).clamp(0.0, 1.0)
        return c

    def _direct_window_rows(self, i):
        tick = torch.round(self.notice / self.dt).long()
        phase = self.direct_window_phases[tick.clamp(0, self.direct_window_max_tick)]
        fitted = (phase >= 0) & (tick <= self.direct_window_max_tick) & ((self.notice - tick*self.dt).abs() < 1e-4)
        row = self.direct_window_rows[i]
        phase = phase.clamp_min(0)
        return row, phase, fitted & self.direct_window_accepted[row, phase]

    def _direct(self, row, r):
        """Direct-stroke reference ``r`` seconds before (after, if negative) the strike of extra row ``row``:
        HOLD -> strike pose over the question's notice, from rest and arriving with the strike velocity, then
        back to rest at HOLD over ``extra_recovery_s`` (N, 75). Root and legs are the HOLD reference."""
        i = FourStrokeTask._extra_row(self, row)
        dq, v = self.extra_q[i], self.extra_dq[i]
        free = getattr(self, "free", None)  # questions asked without a pose (``extra_free``): waist and arm stay at HOLD
        if free is not None and len(free) == len(row):
            dq, v = dq * (~free)[:, None], v * (~free)[:, None]
        pre = (r > 0)[:, None]
        D = torch.where(pre, self.notice.clamp_min(self.dt)[:, None], torch.full_like(dq[:, :1], self.cfg.extra_recovery_s))
        s = (1 - r[:, None] / D).clamp(0.0, 1.0)
        c = self.extra_front[i]  # joints that go ahead of the cubic before the strike (``extra_front_load``)
        urgent = FourStrokeTask._urgency(self)
        if urgent is not None:
            c = torch.maximum(c, self.cfg.extra_urgent_load * urgent[:len(row)])
        u = torch.where(pre, s + c * s * (1 - s).square(), (-r[:, None] / D).expand_as(dq)).clamp(0.0, 1.0)
        du = torch.where(pre, 1 + c * (1 - s) * (1 - 3 * s), torch.ones_like(u))
        rise = u * u * (3 - 2 * u)
        a = torch.where(pre, rise, 1 - rise)
        self._blend = a  # how much of the strike pose the reference has now (the gravity load follows it)
        b = torch.where(pre, u ** 3 - u * u, u ** 3 - 2 * u * u + u) * D
        da = torch.where(pre, 6 * u * (1 - u), -6 * u * (1 - u)) / D * du
        db = torch.where(pre, 3 * u * u - 2 * u, 3 * u * u - 4 * u + 1) * du
        moving = (u < 1) | pre
        straight = None
        cruise = getattr(self.cfg, "extra_cruise_s", (0.0, 0.0))
        if max(cruise) > 0:  # see TaskCfg.extra_cruise_s
            hand = self.family[:len(row)] % 2
            tc = torch.where(hand == 0, cruise[0], cruise[1])[:, None].to(dq.dtype)
            tc = torch.where((self.family[:len(row)] >= 2)[:, None], tc * getattr(self.cfg, "extra_cruise_step", 1.0), tc)
            on = tc > 0
            rr = r[:, None]
            # approach: quintic from rest at HOLD to (strike pose - v tc, v, no acceleration) at tc before the strike
            D1 = (self.notice[:, None] - tc).clamp_min(self.dt)
            s1 = (1 - (rr - tc) / D1).clamp(0.0, 1.0)
            u1 = (s1 + c * s1 * (1 - s1) ** 3).clamp(0.0, 1.0)  # ahead of the quintic early, no acceleration added at its end
            du1 = 1 + c * (1 - s1).square() * (1 - 4 * s1)
            P = lambda x: x ** 3 * (10 - 15 * x + 6 * x * x)  # noqa: E731
            dP = lambda x: 30 * x * x * (1 - x).square()  # noqa: E731
            a1, b1 = P(u1), (-4 * u1 ** 3 + 7 * u1 ** 4 - 3 * u1 ** 5) * D1
            da1, db1 = dP(u1) / D1 * du1, (-12 * u1 * u1 + 28 * u1 ** 3 - 15 * u1 ** 4) * du1
            # recovery: quintic from (strike pose + v tc, v, no acceleration) at tc after the strike to rest at HOLD
            D2 = (self.cfg.extra_recovery_s - tc).clamp_min(self.dt)
            s2 = ((-rr - tc) / D2).clamp(0.0, 1.0)
            brake = float(getattr(self.cfg, "extra_cruise_brake", 0.0))  # see TaskCfg.extra_cruise_brake
            u2 = s2 + brake * s2 * (1 - s2).square()
            du2 = 1 + brake * (1 - s2) * (1 - 3 * s2)
            a2, b2 = 1 - P(u2), (u2 - 6 * u2 ** 3 + 8 * u2 ** 4 - 3 * u2 ** 5) * D2 / (1 + brake)
            da2, db2 = -dP(u2) / D2 * du2, (1 - 18 * u2 * u2 + 32 * u2 ** 3 - 15 * u2 ** 4) * du2 / (1 + brake)
            before, after = rr > tc, rr < -tc
            # position = A * dq + B * v, velocity = dA * dq + dB * v; in the cruise: dq - v r, v
            A = torch.where(before, a1, torch.where(after, a2, torch.ones_like(a1)))
            B = torch.where(before, b1 - tc * a1, torch.where(after, b2 + tc * a2, -rr.expand_as(a1)))
            dA = torch.where(before, da1, torch.where(after, da2, torch.zeros_like(a1)))
            dB = torch.where(before, db1 - tc * da1, torch.where(after, db2 + tc * da2, torch.ones_like(a1)))
            a, b, da, db = torch.where(on, A, a), torch.where(on, B, b), torch.where(on, dA, da), torch.where(on, dB, db)
            moving = torch.where(on, (s2 < 1) | ~after, moving)
            self._blend = a
            w = getattr(self, "extra_ddq", None)
            if w is not None:  # the strike acceleration: t^2 / 2 in the cruise, met by both quintics (pose, rate, acceleration)
                w = w[i]
                if free is not None and len(free) == len(row):
                    w = w * (~free)[:, None]
                if getattr(self.cfg, "extra_cruise_taper", False):
                    # acceleration w (1 - x^4)^2, x = t / tc: velocity w tc (x - 2 x^5 / 5 + x^9 / 9), position
                    # w tc^2 (x^2 / 2 - x^6 / 15 + x^10 / 90); at the ends 32 / 45 w tc and 4 / 9 w tc^2, no acceleration
                    x = (-rr / tc.clamp_min(1e-6)).clamp(-1.0, 1.0)
                    c1, dc1 = 4 / 9 * tc * tc * a1 - 32 / 45 * tc * b1, 4 / 9 * tc * tc * da1 - 32 / 45 * tc * db1
                    c2, dc2 = 4 / 9 * tc * tc * a2 + 32 / 45 * tc * b2, 4 / 9 * tc * tc * da2 + 32 / 45 * tc * db2
                    mid = (tc * tc * (0.5 * x * x - x ** 6 / 15 + x ** 10 / 90)).expand_as(a1)
                    dmid = (tc * (x - 0.4 * x ** 5 + x ** 9 / 9)).expand_as(a1)
                else:
                    half = 0.5 * tc * tc
                    c1 = half * a1 - tc * b1 + (0.5 * u1 ** 3 - u1 ** 4 + 0.5 * u1 ** 5) * D1 * D1
                    dc1 = half * da1 - tc * db1 + (1.5 * u1 * u1 - 4 * u1 ** 3 + 2.5 * u1 ** 4) * D1 * du1
                    # (the acceleration join of the recovery assumes the plain quintic: extra_cruise_brake goes with the taper)
                    c2 = half * a2 + tc * b2 + (0.5 * u2 * u2 - 1.5 * u2 ** 3 + 1.5 * u2 ** 4 - 0.5 * u2 ** 5) * D2 * D2
                    dc2 = half * da2 + tc * db2 + (u2 - 4.5 * u2 * u2 + 6 * u2 ** 3 - 2.5 * u2 ** 4) * D2
                    mid, dmid = (0.5 * rr * rr).expand_as(a1), -rr.expand_as(a1)
                C = torch.where(before, c1, torch.where(after, c2, mid))
                dC = torch.where(before, dc1, torch.where(after, dc2, dmid))
                zero = torch.zeros_like(a1)
                straight = (torch.where(on, C, zero) * w, torch.where(on, dC, zero) * w)
        out = self.hold_ref[None].repeat(len(row), 1)
        q = out[:, 13:13 + NJ] + a * dq + b * v
        rate = da * dq + db * v
        if straight is not None:
            q, rate = q + straight[0], rate + straight[1]
        if getattr(self, "direct_window", None) is not None:
            from .stroke_window import basis
            bank_row, phase, fitted = self._direct_window_rows(i)
            if free is not None and len(free) == len(row):
                fitted = fitted & ~free
            coeff = self.direct_window[bank_row, phase] * fitted[:, None, None]
            offset, speed, _ = basis(-r, self.direct_window_centers, torch.clamp_min)
            # The fit starts from the feasible, limited source teacher.
            in_box = ((q > self.soft_lo) & (q < self.soft_hi)) | ((q == self.soft_lo) & (rate > 0)) | ((q == self.soft_hi) & (rate < 0))
            rate = torch.where(in_box, rate, 0.)
            q = q.clamp(self.soft_lo, self.soft_hi)
            q[:, self.stroke_joints] += (offset[:,None] @ coeff).squeeze(1)
            rate[:, self.stroke_joints] += (speed[:,None] @ coeff).squeeze(1)
        out[:, 13:13 + NJ] = torch.minimum(torch.maximum(q, self.soft_lo), self.soft_hi)
        if self.cfg.direct_rate_zero_at_limit:
            interior = (q > self.soft_lo) & (q < self.soft_hi)
            inward = ((q == self.soft_lo) & (rate > 0)) | ((q == self.soft_hi) & (rate < 0))
            moving = moving & (interior | inward)
        out[:, 13 + NJ:] = torch.where(moving, rate, torch.zeros_like(v))
        return out

    def _causal_tick(self):
        tick = (STRIKE_FRAME-self.k).clamp(0,STRIKE_FRAME)
        if self.v12_sampler is not None:
            index = self.v12_ticks[self.causal_pose.clamp_min(0),self.causal_id,tick]
            return self.v12_events[index]
        if self.causal.pose_tables is not None:
            return self.causal.pose_tables[self.causal_pose.clamp_min(0), self.causal_id, tick]
        return self.causal.tables[self.causal_id, tick]

    def tape(self):
        """Exogenous record of the current tick (cached until the clock advances)."""
        if self._tape is None:
            if self.mixed_six and (self.v12_sampler is not None or self.causal.pose_tables is not None):
                # Capture measured posture once on the first visible command, just like the native Runner.
                latch = self.causal_active & (self.causal_pose < 0) & (self.hold == 0) & (self._causal_tick()[:,9] > 0)
                q = self.sim.qpos[:, self.sim.qids[self.causal.pose_joints]]
                nearest = (q[:,None] - self.causal.pose_anchors).square().sum(-1).argmin(-1)
                self.causal_pose = torch.where(latch, nearest, self.causal_pose)
            public = self._causal_tick() if self.causal is not None else None
            reference_family = self._reference_family(public)
            ref, tts, in_hold, startup = self._reference(public, reference_family)
            row = self.row
            tpos, tvel = self.q_pos[row] + self.jit_pos, self.q_vel[row] + self.jit_vel
            idle = startup[:, None]
            # what the Planner got wrong about this stroke (TaskCfg.target_error): the early draw until the refinement
            live = (~startup & ~in_hold.bool()).float()[:, None]
            err = torch.where(((self.refine_at <= 0) | (tts > self.refine_at))[:, None], self.target_err, self.target_err_late) * live
            if max(self.cfg.target_error) > 0 and self.cfg.target_stream_s > 0:  # the stream: an error that shrinks towards the strike
                size = 0.1 + 0.9 * tts.clamp(0.0, 0.45) / 0.35
                white = self.cfg.target_stream_white * self._randn(int(self.N), 3) if self.cfg.target_stream_white > 0 else 0.0
                err = (self.target_z + white) * self._target_error * size[:, None] * live
            public_pos, public_vel, public_tts = tpos + err * self._yz, tvel, tts + err[:, 0]
            if self.planner_replay is not None:
                if self.cfg.planner_first_packet_only:
                    offsets = self.planner_replay.first_packet[self.planner_trace]
                else:
                    ticks = (STRIKE_FRAME - self.k).clamp(0, STRIKE_FRAME)
                    offsets = self.planner_replay.tables[self.planner_trace, ticks]
                public_pos = public_pos + offsets[:, :3]
                public_vel = public_vel + offsets[:, 3:6]
                public_tts = public_tts + torch.where(in_hold.bool(), 0., offsets[:, 6])
            self._tape = dict(
                ref=ref, tts=tts, in_hold=in_hold.float(), idle=startup.float(),
                tpos=tpos, tvel=tvel, vin=self.q_vin[row], spin=self.q_spin[row],
                retimed=self.rt_amp.clone(),  # by how much this stroke's strike has moved (s, + = later; TaskCfg.retime_probability)
                table_edge=torch.where(self.direct, self.cfg.extra_table_edge_x, self.cfg.table_edge_x),
                direct=self.direct.float(),
                sign=torch.where(reference_family % 2 == 0, 1.0, -1.0),
                family=reference_family.float(),
                # what the actor is told: the idle packet before the first ball, else the biased target
                obs_tpos=torch.where(idle, self._idle_pos[None], public_pos + self.target_bias),
                obs_tts=public_tts,
                obs_tvel=torch.where(idle, self._idle_vel[None], public_vel),
                mocap_bias=self.mocap_bias, mocap_rpy=self.mocap_rpy, q0=self.q0,
                mocap_hold=(self.mocap_out > 0).float(), mocap_pose=self.mocap_pose,
                load=self._load(),
                smooth=self._smooth(tts, in_hold),
                # a stroke without a pose, from its announcement to shortly after the strike
                swing=torch.maximum((self.free & self.direct & ~in_hold.bool() & (tts > -self.cfg.extra_free_after_s)).float(),
                                    self._approach(tts, in_hold)),
                settled=(self.since_stand.float() * self.dt >= self.cfg.feet_slip_after_stand_s).float(),
                # weight of the stand controller in the command executed this tick (entry handoff)
                handoff=torch.where(self.entry >= 0, handoff_weight(
                    self.entry.float() * self.dt, self.cfg.entry_handoff_s), torch.zeros_like(tts)),
            )
            if public is not None:
                active = self.causal_active
                visible = (public[:,9] > 0) & ~startup
                locked = (public[:,8] != 0) & visible
                self._tape.update(
                    obs_tpos=torch.where(active[:,None], torch.where(visible[:,None], public[:,:3], self._idle_pos), self._tape["obs_tpos"]),
                    obs_tvel=torch.where(active[:,None], torch.where(visible[:,None], public[:,3:6], self._idle_vel), self._tape["obs_tvel"]),
                    obs_tts=torch.where(active, torch.where(visible, tts + public[:,6], IDLE_TTS), public_tts),
                    causal_flight=active.float(),
                    stroke_reference=((~active) | (locked & (public[:,8] == self._tape["sign"]))).float(),
                    tts=torch.where(active & ~startup, tts+self.causal.contact_offset[self.causal_id],tts),
                    vin=torch.where(active[:,None], self.causal.incoming[self.causal_id,:3], self.q_vin[row]),
                    spin=torch.where(active[:,None], self.causal.incoming[self.causal_id,3:], self.q_spin[row]),
                    forecast_radius=torch.where(active & visible, public[:,7], 0.),
                    hand_locked=torch.where(active, locked, ~startup).float(),
                    idle=torch.where(active, ~visible, startup).float())
                if self.mixed_six:
                    style = torch.where(active, public[:,10], self.family + 1)
                    correct = (~active | (style == reference_family + 1)) & ~startup
                    taught = (self._teacher_pair(row, reference_family) != 0
                              if self.selector is not None else self.has_teacher[row])
                    self._tape.update(
                        hand_locked=torch.where(visible | ~active, style, 0.) * (~startup).float(),
                        stroke_reference=(correct & taught).float(),
                        goal_visible=torch.where(active, locked, ~startup).float(),
                        physical_question=torch.ones_like(tts),
                    )
                    if self.revised:
                        pending = active & locked & (style == 0)
                        # 0 unknown, -1 FH pending, -2 BH pending, 1..6 final stroke.
                        hand_code = torch.where(public[:,8] > 0, -1., -2.)
                        if self.early_prepare:
                            pending = active & visible & (style == 0)
                            # -1..-6 provisional, -7..-12 hand fixed, +1..+6 stroke fixed.
                            hand_code = -public[:,11] - self.family_count * locked.float()
                            if self.adaptive:
                                neutral = ~locked & (self._tape["obs_tts"] > .60 + 1e-8)
                                if getattr(self.cfg, "reachable", False):
                                    neutral = ~locked
                                hand_code = torch.where(neutral, 0., hand_code)
                            chosen = torch.where(pending, public[:,11], style).long()
                            self._tape["public_face_sign"] = torch.where(chosen % 2 == 1, 1., -1.)
                        self._tape.update(hand_locked=torch.where(pending, hand_code, self._tape["hand_locked"]),
                                          goal_visible=(~startup & (~active | visible)).float(),
                                          side_preparing=pending.float(), flight_serial=self.flight_serial.clone(),
                                          prior_contact=self.ball_outcomes[:,0].float(), return_aim=self.physical_aim[row])
                        if self.cfg.v11_packets:
                            self._tape["direction_trust"] = self.direction_trust[row]
                            if self.v12_sampler is not None:
                                self._tape["table_y"] = torch.where(active,
                                    self.v12_sampler.center[self.causal_id], -.34)
                                supported = self.ik_supported[row]
                                if getattr(self, "region_pairs", None) is not None:
                                    # The V12 mask only certified the original motion. A
                                    # replacement must have its own checked teacher pair.
                                    switched = ~active & (reference_family != self.q_family[row])
                                    supported = supported | (switched & taught)
                                self._tape["stroke_reference"] *= supported
                                if getattr(self, "shadow_enabled", False):
                                    from .ft48_shadow import index
                                    live = index(self,row,reference_family,public) > 0
                                    self._tape["stroke_reference"] = torch.where(live & correct, 1., self._tape["stroke_reference"])
            if self.timing_aim is not None:
                self._tape["timing_aim"] = self.timing_aim[row]
            if self.cfg.ft48_angle_and_action:
                self._tape["fixed_ft48"] = ((row < self.professor_count) & ~self.causal_active).float()
            if getattr(self, "s3_enabled", False):
                from .ft48_s3 import overlay
                overlay(self, public, self._tape)
            if getattr(self,"right_enabled",False):
                from .ft48_right import overlay as step_overlay
                step_overlay(self,public,self._tape)
            if getattr(self, "b_enabled", False):
                from .ft48_b import overlay as overlay_b
                overlay_b(self, public, self._tape)
                if getattr(self,"d_offset",None) is not None:
                    from .ft48_d import overlay as overlay_d
                    overlay_d(self,public,self._tape)
            if getattr(self, "c_preparation", None) is not None:
                from .ft48_c import overlay as overlay_c
                overlay_c(self, public, self._tape)
            if self.cfg.calibrate_streaming_planner:
                # Fresh visible packet only. Fixed questions, idle frames, teacher poses,
                # physics and all hand / stroke / countdown fields retain their raw values.
                from .ft48_public_guard import apply as correct_packet
                obs = self._tape
                obs["obs_tvel"] = correct_packet(obs["obs_tpos"], obs["obs_tvel"], obs["table_y"],
                    self.causal_active & (obs["goal_visible"] > 0), self.stream_calibration)
        return self._tape

    def timed_out(self):
        return self.ep_step >= self.cfg.episode_steps

    # ------------------------------------------------------------------ resets
    def reset(self, ids, initial=False):
        cfg, n, dev = self.cfg, len(ids), self.device
        if getattr(self, "c_recovery", None) is not None:
            self.c_recovery.reset(ids)
        if hasattr(self, "p0_strata"):
            # Consume the exact original reset draws before deciding which starts are standard.
            stand, hold, mid = self._new_mixed_question(ids, resetting=True, draw_start=True)
        else:
            self._new_question(ids, resetting=True)
            stand, hold, mid = self._draw_reset_start(n, self.causal_active[ids] if self.mixed_six else None)
        k0 = self.k[ids]
        if getattr(self, "s3_enabled", False):
            self.s3_fresh[ids] &= ~mid
        if getattr(self,"right_enabled",False):
            self.right_fresh[ids] &= ~mid
        span = (120 - k0).clamp(min=1)
        self.k[ids] = torch.where(mid, k0 + (self._rand(n) * span).long(), k0)
        if self.revised:
            # A recovery/near-impact RSI start never experienced a complete contact window.
            self.ball_outcomes[ids,2] = mid & (self.k[ids] >= STRIKE_FRAME - 5)
        self.hold[ids] = hold
        self.ep_step[ids] = self._randint(0, cfg.episode_steps - 1, n) if initial else 0
        odd = ids % 2 == 1
        self.delay[ids] = odd & (self._rand(n) < cfg.delay_probability)
        self.mocap_bias[ids] = self._randn(n, 3) * torch.tensor(cfg.mocap_bias, device=dev)
        self.mocap_rpy[ids] = self._randn(n, 3) * torch.tensor(cfg.mocap_rpy_bias, device=dev)
        self._tape = None
        ref = self._reference()[0][ids]
        s = ref.clone()
        s[:, 0:2] += (self._rand(n, 2) * 2 - 1) * cfg.rsi_xy
        s[:, 2] += cfg.rsi_lift
        s[:, 3:7] = quat_mul(quat_from_yaw((self._rand(n) * 2 - 1) * cfg.rsi_yaw), s[:, 3:7])
        joints = s[:, 13:13 + NJ] + (self._rand(n, NJ) * 2 - 1) * cfg.rsi_joint
        s[:, 13:13 + NJ] = torch.minimum(torch.maximum(joints, self.soft_lo), self.soft_hi)
        # Default stand: the deploy entry pose, displaced from the station and yawed.
        d = torch.zeros(n, 75, device=dev)
        d[:, 0] = cfg.stand_x[0] + self._rand(n) * (cfg.stand_x[1] - cfg.stand_x[0])
        d[:, 2] = 1.0684
        d[:, 3:7] = quat_from_yaw((self._rand(n) * 2 - 1) * cfg.stand_yaw)
        d[:, 13:13 + NJ] = self.q0[ids]
        if cfg.stance_blend_probability > 0:  # drawn only when enabled
            blend = self._rand(n) * (self._rand(n) < cfg.stance_blend_probability).float()
            d[:, 13:13 + NJ] += blend[:, None] * (self._hold_joints - self.default_q)[None]
            d[:, 2] += blend * (self.hold_ref[2] - 1.0684)
        self.entry[ids] = -1
        self.since_stand[ids] = torch.where(stand, torch.zeros_like(self.k[ids]), torch.full_like(self.k[ids], 10 ** 6))
        self.mocap_out[ids] = 0
        if cfg.entry_handoff_s > 0 and cfg.entry_handoff_probability > 0:  # drawn only when enabled
            handed = stand & (self._rand(n) < cfg.entry_handoff_probability)
            self.entry[ids] = torch.where(handed, torch.zeros_like(self.k[ids]), self.entry[ids])
        self.sim.set_state(ids, torch.where(stand[:, None], d, s))

    # ------------------------------------------------------------------ action contract
    def qdes(self, a, q0=None):
        """Raw action -> commanded PD target: affine, clamped to the soft limits, head at default."""
        q0 = self.q0 if q0 is None else q0
        q = torch.minimum(torch.maximum(q0 + self.scale * a, self.soft_lo), self.soft_hi)
        return torch.where(self.active.bool(), q, q0)

    def gains(self, ctx):
        """The worlds' policy PD gains from the simulation context (WarpSim._randomize)."""
        mid, half = self._pd_log
        kp = self.policy_kp * torch.exp(mid + half * ctx[:, 5:5 + NJ])
        if self.sim.fit_kp is not None:  # the stiffness the identified actuators realize (SimCfg.actuator_fit)
            lo, hi = self.sim.cfg.actuator_blend
            lam = 0.5 * (lo + hi) + 0.5 * (hi - lo) * ctx[:, 5 + 2 * NJ]
            kp = kp * (1.0 + lam[:, None] * (self.sim.fit_kp[None] - 1.0))
        return kp, self.policy_kd * torch.exp(mid + half * ctx[:, 5 + NJ:5 + 2 * NJ])

    def handoff(self, s, q_exec, tape, kp, kd):
        """The command of a tick inside the entry handoff, for policy command ``q_exec`` and the
        world's policy gains ``kp``, ``kd``.

        The Runner cross-fades the two PD torque laws with stand weight ``h``:
        ``tau = h [kps (q0 - q) - kds qd] + (1 - h) [kp (q_exec - q) - kd qd]``, sent as one PD with
        blended gains and a stiffness-weighted target. Returns ``(q_model, q_pd, kp_pd, kd_pd)``:
        what the simulator executes, and ``q_model``, the target that gives the same torque under
        the policy gains at state ``s``. The learned dynamics take ``q_model``, so they need no new
        input, and the policy's authority ``d q_model / d q_exec = 1 - h`` is in the gradient.
        """
        h = tape["handoff"][:, None]
        q, qd, q0 = s[:, 13:13 + NJ], s[:, 13 + NJ:], tape["q0"]
        kp_pd = h * self.stand_kp + (1 - h) * kp
        kd_pd = h * self.stand_kd + (1 - h) * kd
        q_pd = (h * self.stand_kp * q0 + (1 - h) * kp * q_exec) / kp_pd
        q_model = q + (kp_pd * (q_pd - q) - (kd_pd - kd) * qd) / kp
        return torch.where(h > 0, q_model, q_exec), q_pd, kp_pd, kd_pd

    # ------------------------------------------------------------------ observation
    def frame(self, s, a_prev, tape, noise=True):
        """The deployed 110-D ``hitter_pure`` frame for state ``s``."""
        cfg = self.cfg
        p, quat, w, q, qd = s[:, 0:3], s[:, 3:7], s[:, 10:13], s[:, 13:13 + NJ], s[:, 13 + NJ:]
        held = tape["mocap_hold"][:, None] > 0  # mocap dropout: the last received base pose, unchanged
        p, quat = torch.where(held, tape["mocap_pose"][:, :3], p), torch.where(held, tape["mocap_pose"][:, 3:7], quat)
        p_m = p + tape["mocap_bias"]
        rpy = tape["mocap_rpy"]
        tpos = tape["obs_tpos"]
        if noise:
            uniform = lambda x, half: x + (torch.rand_like(x) * 2 - 1) * half  # noqa: E731
            w, q, qd = uniform(w, cfg.noise_gyro), uniform(q, cfg.noise_joint_pos), uniform(qd, cfg.noise_joint_vel)
            fresh = (~held).float()  # a held sample is one sample: no new measurement noise
            p_m = p_m + torch.randn_like(p_m) * self._mocap_noise * fresh
            rpy = rpy + torch.randn_like(rpy) * self._mocap_rpy_noise * fresh
            tpos = tpos + torch.randn_like(tpos) * cfg.target_noise * (1 - tape["idle"])[:, None]
        R = quat_to_matrix(quat_mul(quat, quat_exp(rpy)))
        forward = R[:, :2, 0]
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        prior = a_prev * self.active
        if "hand_locked" in tape:
            prior = prior.clone()
            # Shared by rollout, imagined rollouts and evaluation. Do not edit the causal tape.
            prior[:,a3.PASSIVE[0]] = 0.0 if getattr(cfg, "v13_mask_actor_radius", False) else tape["forecast_radius"]
            prior[:,a3.PASSIVE[1]] = tape["hand_locked"]
        actor_time = tape.get("obs_tts", tape["tts"])
        if getattr(cfg,"v12_actor_phase_ms",0):
            actor_time = actor_time + tape["goal_visible"] * (cfg.v12_actor_phase_ms * .001)
        return torch.cat((
            w, q - tape["q0"], qd, prior, -R[:, 2, :], forward,
            -p_m[:, :2], tpos - p_m, tape["obs_tvel"], actor_time[:, None],  # tapes made by hand have one clock
        ), -1)

    # ------------------------------------------------------------------ reward and termination
    def table_depth(self, bodies, clearance=0.0, soft=False, edge=None):
        """How far the blade rim, handle or hand reaches below the table top beyond its near edge:
        per point (B, 10). ``soft`` blends the edge in over 2 cm ahead of it (for the reward).
        ``edge`` (B,) is the station-relative edge per row (the tape's), ``table_edge_x`` otherwise."""
        cfg = self.cfg
        edge = cfg.table_edge_x if edge is None else edge[:, None]
        pos, rot = bodies[0][:, self.wrist], bodies[1][:, self.wrist]
        pts = pos[:, None] + (rot[:, None] @ self.keepout_local[None, :, :, None])[..., 0]
        over = torch.sigmoid((pts[..., 0] - edge + 0.02) / 0.01) if soft else (pts[..., 0] > edge).float()
        return (cfg.table_top_z + clearance - pts[..., 2]).clamp_min(0.0) * over

    def racket(self, bodies, sign):
        pos, rot, omega, vel = bodies
        R = rot[:, self.wrist]
        arm = (R @ self.racket_offset[..., None])[..., 0]
        return (pos[:, self.wrist] + arm, vel[:, self.wrist] + torch.cross(omega[:, self.wrist], arm, dim=-1),
                R[:, :, 1] * sign[:, None])

    def reference_bodies(self, ref):
        """Kinematics of reference states (any leading shape); references carry no gradient."""
        with torch.no_grad():
            flat = self.kin(ref.reshape(-1, ref.shape[-1]))
        return tuple(x.reshape(*ref.shape[:-1], *x.shape[1:]) for x in flat)

    def reward(self, s, a, a_prev, tape, detail=False, ref_bodies=None, a_prev2=None, s_prev=None, q_exec=None,
               body_joints=None, contact_window=None, previous_tape=None):
        """Reward of reaching ``s`` with action ``a`` under the tape of the reached tick (dt-scaled).
        ``a_prev2`` is the action before ``a_prev``; without it the second-difference term is zero.
        ``s_prev`` and ``q_exec`` are the state the tick started from and the PD target it ran with: the torque
        the command asked for (``torque_limit``); without them that term is zero.
        For actor training, body_joints=(upper, lower) also returns the two local
        contributions in timestep units. During six-stroke imagination contact_window collects racket
        states so window_contact_reward can add the physical return to every team reward in one pass."""
        cfg, ref = self.cfg, tape["ref"]
        bodies = self.kin(s)
        if ref_bodies is None:
            ref_bodies = self.reference_bodies(ref)
        weights = dict(TRACK_WEIGHTS, feet_pos=cfg.feet_position, feet_height=cfg.feet_height,
                       root_height=cfg.root_height, trunk_ori=cfg.trunk_upright, feet_ori=cfg.feet_flat,
                       root_xy=cfg.station, feet_station=cfg.feet_station, root_heading=cfg.heading,
                       feet_heading=cfg.feet_heading)
        body_weight = None
        if "swing" in tape and cfg.extra_free + cfg.extra_urgent_free > 0:
            body_weight = 1 - tape["swing"][:,None]*self.upper
        if "stroke_reference" in tape:
            tracking = tape["stroke_reference"] + .35 * tape.get("side_preparing", 0.)
            if self.mixed_six:
                # Before the first visible command the public reference is the neutral ready pose.
                tracking = torch.maximum(tracking, tape["idle"])
            body_weight = 1 - (1 - tracking[:, None]) * self.upper
        tracked = tracking_terms(s, bodies, ref, ref_bodies, self.track, self.feet,
                                 cfg.feet_position_std, cfg.root_height_std, cfg.feet_height_std,
                                 self.trunk, cfg.trunk_upright_std, cfg.feet_flat_std if cfg.feet_flat > 0 else None,
                                 ((cfg.station_std, cfg.feet_station_std, cfg.heading_std)
                                  + ((cfg.feet_heading_std,) if cfg.feet_heading > 0 else ()))
                                 if cfg.station + cfg.feet_station + cfg.heading > 0 else None,
                                 weight=body_weight)
        terms = {k: weights[k] * v for k, v in tracked.items()}
        smooth = tape["smooth"] if "smooth" in tape else 1.0  # per joint: TaskCfg.extra_front_smooth
        joint_rate = smooth * (a - a_prev).square()
        rate = joint_rate.sum(-1)
        terms["action_rate"] = cfg.action_rate * rate
        terms["hold_action_rate"] = cfg.hold_action_rate * tape["in_hold"] * rate
        joint_accel = smooth * (a - 2 * a_prev + a_prev2).square() if a_prev2 is not None else torch.zeros_like(a)
        terms["action_accel"] = cfg.action_accel * joint_accel.sum(-1)
        q = s[:, 13:13 + NJ]
        limit_excess = (self.soft_lo - q).clamp_min(0) + (q - self.soft_hi).clamp_min(0)
        terms["joint_limit"] = cfg.joint_limit * limit_excess.sum(-1)
        if self.revised:
            # Adapted pose AND swing rate distinguish two strokes on the same side.
            # An unverified row or an undecided/wrong public style never gets this target.
            phase = tape["stroke_reference"] * (1 - tape["in_hold"]) * (tape["tts"].abs() <= .50)
            arm = self.arm
            dq = (q[:, arm] - ref[:, 13 + arm]).square().mean(-1)
            dv = (s[:, 13 + NJ + arm] - ref[:, 13 + NJ + arm]).square().mean(-1)
            arm_score = .65 / (1 + dq / .20**2) + .35 / (1 + dv / 2.**2)
            if cfg.ft48_angle_and_action:
                fixed_locked = tape["fixed_ft48"].bool() & (tape["hand_locked"] > 0)
                if not cfg.p0_fixed_velocity:
                    arm_score = torch.where(fixed_locked, 1 / (1 + dq / .20**2), arm_score)
            if getattr(cfg,"v13_grip",False):
                from .ft48_v13 import grip_mix
                arm_score = grip_mix(arm_score, bodies[1][:,self.wrist], ref_bodies[1][:,self.wrist],
                                     self.racket_offset, tape, sequence=cfg.v13_refit=="sequence")
            terms["stroke_imitation"] = cfg.stroke_imitation * phase * arm_score
            if cfg.stroke_waist_imitation:
                waist = self.waist_joints
                waist_error = (q[:, waist] - ref[:, 13 + waist]).square().mean(-1)
                precontact = (tape["hand_locked"] > 0) & (tape["tts"] >= 0) & ~tape["prior_contact"].bool()
                terms["stroke_waist_imitation"] = cfg.stroke_waist_imitation * phase * precontact / (1 + waist_error / .20**2)
        # Strike interface: racket on the moving contact path, at the commanded velocity and face.
        tts = tape["tts"]
        gate = ((tts.abs() <= cfg.strike_window_s + 1e-6) & (tape["in_hold"] < 0.5)).float()
        if "stroke_reference" in tape:
            gate = gate * tape.get("goal_visible", tape["stroke_reference"])
        rpos, rvel, physical_normal = self.racket(bodies, tape["sign"])
        rnormal = physical_normal
        tvel = tape["tvel"]
        path = tape["tpos"] - tvel * tts[:, None]
        if self.early_prepare:
            # Command tracking sees exactly the target, clock and blade side available to
            # the actor. The swept-contact scorer below keeps the actual incoming ball.
            tvel = tape["obs_tvel"]
            path = tape["obs_tpos"] - tvel * tape["obs_tts"][:, None]
            rnormal = bodies[1][:, self.wrist, :, 1] * tape["public_face_sign"][:, None]
            gate = ((tape["obs_tts"].abs() <= cfg.strike_window_s + 1e-6)
                    & (tape["in_hold"] < .5)) * tape["goal_visible"]
        elif self.revised:
            # Before the public style is decided, tracking may use only the latest forecast.
            pending = tape["hand_locked"] <= 0
            tvel = torch.where(pending[:, None], tape["obs_tvel"], tvel)
            public_path = tape["obs_tpos"] - tvel * tape["obs_tts"][:, None]
            path = torch.where(pending[:, None], public_path, path)
            gate = torch.where(pending,
                ((tape["obs_tts"].abs() <= cfg.strike_window_s + 1e-6) & (tape["in_hold"] < .5)) * tape["goal_visible"], gate)
        tnormal = tvel / (tvel.norm(dim=-1, keepdim=True) + 1e-6)
        if getattr(cfg,"v13_center",False):
            from .ft48_v13 import backhand_site_target, center_kernel
            path,site_share=backhand_site_target(path,tnormal,tape)
        # The straight contact path of a low ball struck upwards runs below the table top and through
        # its near edge (Gate3: the blade rim clipped the edge on 8 of 26 strokes). The path is
        # lifted so that a blade on it clears the top wherever it reaches beyond the edge, and climbs
        # to that height at 45 degrees over the last centimetres before the edge.
        reach = cfg.blade_radius * (1 - tnormal.square()).clamp_min(0.0).sqrt()  # blade half-extent per world axis
        edge = tape["table_edge"]
        before = (edge - reach[:, 0] - path[:, 0]).clamp_min(0.0)  # still to go until the rim is over the edge
        floor = cfg.table_top_z + cfg.table_clearance + reach[:, 2] - before
        path = torch.cat((path[:, :2], torch.maximum(path[:, 2], floor)[:, None]), -1)
        cos = (rnormal * tnormal).sum(-1)
        fine = cfg.strike_fine_share
        k = lambda err, std, tight: (1 - fine) * torch.exp(-err / std ** 2) + fine * torch.exp(-err / tight ** 2)  # noqa: E731
        terms["racket_position"] = cfg.racket_position * gate * k(
            (rpos - path).square().sum(-1), cfg.racket_position_std, cfg.racket_position_fine_std)
        blade_error=(rpos-path).square().sum(-1)
        blade_peak=torch.exp(-blade_error / cfg.racket_blade_std ** 2)
        if getattr(cfg,"v13_center",False):
            blade_peak=center_kernel(blade_peak,blade_error,site_share,cfg.racket_position_std)
        terms["racket_blade"] = cfg.racket_blade * gate * blade_peak
        terms["racket_velocity"] = cfg.racket_velocity * gate * k(
            (rvel - tvel).square().sum(-1), cfg.racket_velocity_std, cfg.racket_velocity_fine_std)
        terms["racket_normal"] = cfg.racket_normal * gate * k(2 * (1 - cos), self.face_width, cfg.racket_normal_fine_std)
        terms["racket_drive"] = cfg.racket_drive * gate * (
            (rvel * tnormal).sum(-1) / (tvel.norm(dim=-1) + 1e-6)).clamp(0.0, 1.0)
        if self.revised:
            # Reward useful speed and face close to the commanded interception path.
            distance2 = (rpos - path).square().sum(-1)
            proximity = 1 / (1 + distance2 / .12**2)
            for term in ("racket_velocity", "racket_normal", "racket_drive"):
                terms[term] = terms[term] * proximity
        if cfg.v12_tracking:
            if getattr(cfg,"v13_tracking",False):
                from .ft48_v13 import tracking
            else:
                from .ft48_v12 import tracking
            # Do not gate alignment on distance: a fast approach needs the correct face before arrival.
            terms["blade_tracking"] = (tracking(rnormal, rvel, tvel, tape["obs_tts"])
                                       * gate * tape["direction_trust"])
        if self.adaptive and cfg.waist_overspeed:
            # Match the requested impact speed. Do not slow fast, correctly tracked returns.
            y, z = tape["obs_tpos"][:, 1:3].unbind(-1)
            waist = (y.abs() <= .15) & (z >= .90) & (z < 1.15) & (tape["public_face_sign"] < 0)
            excess = ((rvel - tvel) * tnormal).sum(-1) - .30
            if cfg.reachable:
                # Track speed along the actual blade normal and reject extra loft.
                error = rvel - tvel
                excess = torch.maximum(excess, (error * rnormal).sum(-1) - .20)
                excess = torch.maximum(excess, error[:, 2] - .25)
            terms["waist_overspeed"] = (cfg.waist_overspeed * gate * proximity * waist
                                        * excess.clamp(0., 1.).square())
        direct = tape["direct"]  # extra-bank questions: three terms of their own (see TaskCfg.direct_arm)
        posed = direct * (1 - tape["swing"]) if "swing" in tape else direct  # the pose terms: not while a free stroke swings
        arm_err = (q[:, self.stroke_joints] - ref[:, 13 + self.stroke_joints]).square().mean(-1)
        wide, tight = cfg.direct_arm_std
        terms["direct_arm"] = cfg.direct_arm * posed * (1 - tape["in_hold"]) * 0.5 * (
            torch.exp(-arm_err / wide ** 2) + torch.exp(-arm_err / tight ** 2))
        command = self.default_q[self.stroke_joints] + self.scale[self.stroke_joints] * a[:, self.stroke_joints]
        motor_gate = posed * (1 - tape["in_hold"])
        load = tape["load"]
        if cfg.ft48_angle_and_action:
            motor_gate = torch.maximum(motor_gate, phase * fixed_locked)
            if cfg.direct_action_gravity:
                torque = self.stroke_load(ref_bodies[0], ref_bodies[1])
                load = torch.where(fixed_locked[:, None], torque / self.policy_kp[self.stroke_joints], load)
        lead = ref[:, 13 + self.stroke_joints] + self.action_lead * ref[:, 13 + NJ + self.stroke_joints] + load
        terms["direct_action"] = cfg.direct_action * motor_gate * torch.exp(
            -(command - lead).square().mean(-1) / cfg.direct_action_std ** 2)
        if self.early_prepare:
            # A public racket command is enough to supervise face and speed, even where
            # no certified joint demonstration exists. Reverse velocity needs a slope too.
            strike_weight = gate * proximity
            speed2 = tvel.square().sum(-1).clamp_min(1e-6)
            drive = speed2 / (speed2 + (rvel - tvel).square().sum(-1))
        else:
            strike_weight = direct * gate
            drive = ((rvel * tnormal).sum(-1) / (tvel.norm(dim=-1) + 1e-6)).clamp(0.0, 1.0)
        terms["direct_face"] = cfg.direct_face * strike_weight * 0.5 * (1 + cos)
        terms["direct_drive"] = cfg.direct_drive * strike_weight * drive
        hips = self.hip_roll
        press = (self.default_q[hips] + self.scale[hips] * a[:, hips] - q[:, hips]).square().mean(-1)
        terms["stance_command"] = cfg.stance_command * tape["settled"] * tape["in_hold"].float() * torch.exp(
            -press / cfg.stance_command_std ** 2)
        roll = self.stroke_joints[1:2]  # a tensor index of one (a 0-dim one cannot be captured in a CUDA graph)
        terms["direct_waist_roll"] = cfg.direct_waist_roll * posed * (1 - tape["in_hold"]) * torch.exp(
            -(q[:, roll] - ref[:, 13 + roll]).square().sum(-1) / cfg.direct_waist_roll_std ** 2)
        waist = self.stroke_joints[:3]
        rest = ((tts > cfg.left_arm_before_s) | (tts < -cfg.waist_rest_after_s) | (tape["in_hold"] > 0.5)).float()
        waist_q = (q[:, waist] - ref[:, 13 + waist]).square().mean(-1)
        waist_qd = (s[:, 13 + NJ + waist] - ref[:, 13 + NJ + waist]).square().mean(-1)
        terms["waist_rest"] = cfg.waist_rest * rest * 0.5 * (
            torch.exp(-waist_q / cfg.waist_rest_std ** 2) + torch.exp(-waist_qd / cfg.waist_rest_speed_std ** 2))
        if cfg.recovery_weight:
            from .stroke_window import recovery_phase

            phase = recovery_phase(-tts) * (1.0 - tape["in_hold"])
            if cfg.v11_packets:
                # Let the full +/-100 ms impact stencil finish before braking.
                phase = recovery_phase(-tts - .08) * (1.0 - tape["in_hold"])
            rate = s[:, 13 + NJ + self.stroke_joints]
            # Allowed residual speed decreases smoothly; no pressure to brake at impact.
            over = (rate.abs() / self.stroke_speed - (1.0 - 0.85 * phase[:, None])).clamp_min(0)
            # A waist moving towards the ready pose already earns credit for recovery.
            pitch_roll = self.stroke_joints[1:3]
            projected = q[:, pitch_roll] + 0.08 * rate[:, 1:3] - tape["q0"][:, pitch_roll]
            err = (projected.abs() - 0.04).clamp_min(0) / 0.12
            # Pseudo-Huber keeps a restoring gradient even outside the joint range.
            terms["follow_through"] = -cfg.recovery_weight * phase * (
                (torch.sqrt(1 + over.square()) - 1).mean(-1)
                + (torch.sqrt(1 + err.square()) - 1).mean(-1))
            if cfg.v11_packets:
                # Reward progress back toward a playable waist/arm configuration;
                # the gate drops as soon as the next stroke takes over.
                ready = self.hold_ref[13 + self.stroke_joints]
                residual = q[:, self.stroke_joints] + .08 * rate - ready
                terms["ready_return"] = -cfg.recovery_weight * phase * (
                    torch.sqrt(1. + (residual / .35).square()) - 1.).mean(-1)
        feet = self.track[self.feet]
        slip = (bodies[3][:, feet, :2] - ref_bodies[3][:, feet, :2]).square().sum(-1).mean(-1)
        terms["feet_slip"] = cfg.feet_slip * tape["settled"] * torch.exp(-slip / cfg.feet_slip_std ** 2)
        if cfg.step_reach and "bh9_reference" in tape:
            from .ft48_step_bh import reach
            terms["step_reach"] = reach(cfg, tape, bodies[0][:,feet,:2], ref_bodies[0][:,feet,:2])
        stroke = ((tts < cfg.left_arm_before_s) & (tts > -cfg.left_arm_after_s) & (tape["in_hold"] < 0.5)).float()
        left_q = (q[:, self.left_arm] - ref[:, 13 + self.left_arm]).square().mean(-1)
        left_qd = (s[:, 13 + NJ + self.left_arm] - ref[:, 13 + NJ + self.left_arm]).square().mean(-1)
        terms["left_arm"] = cfg.left_arm * (1 - stroke) * 0.5 * (
            torch.exp(-left_q / cfg.left_arm_std ** 2) + torch.exp(-left_qd / cfg.left_arm_speed_std ** 2))
        v_exe, w_exe = paddle_contact(tape["vin"], rvel, rnormal, tape["spin"], with_spin=True)
        v_cmd, w_cmd = paddle_contact(tape["vin"], tvel, tnormal, tape["spin"], with_spin=True)
        out_err = (v_exe - v_cmd).square().sum(-1)
        terms["return_velocity"] = cfg.return_velocity * gate * k(out_err, cfg.return_velocity_std, cfg.return_velocity_fine_std)
        if self.revised:
            terms["return_velocity"] = terms["return_velocity"] * proximity
            # Collection computes these below. Imagined rollouts batch the swept tests.
            land_err = torch.zeros_like(tts)
            terms["landing"] = torch.zeros_like(tts)
            if cfg.professor_window_landing:
                # Reuse the existing reward-only incoming velocity and spin.
                # Position, commanded velocity, face side and time are public.
                # Only currently visible commands, gated by the public countdown. Do not alter the
                # physical outcome, actor observation, or future targets in the training tape.
                window = gate * (tvel.square().sum(-1) > 1e-6)
                if not cfg.ft166_virtual_landing:
                    window = window * tape["direction_trust"]
                terms["professor_landing"] = professor_window_landing(
                    cfg, tape["obs_tpos"], v_exe, w_exe, v_cmd, w_cmd, window, table_y=tape.get("table_y"))
        elif cfg.landing > 0 or detail:
            # Both balls leave from the commanded strike point: where the racket is is the position terms' business.
            launches = (torch.cat((tape["tpos"], tape["tpos"])), torch.cat((v_exe, v_cmd)), torch.cat((w_exe, w_cmd)))
            if self.mixed_six:
                # Detailed collection exposes errors even outside the reward window.
                active = torch.ones_like(gate, dtype=torch.bool) if detail else gate != 0
                both = _masked_landing(*launches, torch.cat((active, active)), check_net=False)[0]
            else:
                both = flight_landing(*launches)
            land_err = (both[:len(v_exe)] - both[len(v_exe):]).square().sum(-1)  # one pass for the two flights
            terms["landing"] = cfg.landing * gate * k(land_err, cfg.landing_std, cfg.landing_fine_std)
        face_rate = torch.cross(bodies[2][:, self.wrist], rnormal, dim=-1).norm(dim=-1)  # rad/s: how fast the face direction turns
        if cfg.racket_steady > 0:
            near = ((tts.abs() <= cfg.racket_steady_window_s + 1e-6) & (tape["in_hold"] < 0.5)).float()
            if self.adaptive:
                near = near * tape["goal_visible"] * proximity
            if cfg.reachable:
                near = ((tape["obs_tts"].abs() <= cfg.racket_steady_window_s + 1e-6)
                        & (tape["in_hold"] < .5)) * tape["goal_visible"] * proximity
                # A motionless blade facing the wrong direction must not win this bonus.
                near = near * torch.exp(-2 * (1-cos).clamp_min(0.) / self.face_width**2)
            share = torch.where(((tape["family"] == 3) | (tape["family"] == 6) | (tape["family"] == 7)) if self.mixed_six else (tape["family"] >= 2), cfg.racket_steady_step, 1.0)
            terms["racket_steady"] = cfg.racket_steady * share * near * torch.exp(-face_rate.square() / cfg.racket_steady_std ** 2)
        depth = self.table_depth(bodies, cfg.table_clearance, soft=True, edge=edge)
        terms["table_keepout"] = cfg.table_keepout * (1 - torch.exp(-depth.square().sum(-1) / cfg.table_keepout_std ** 2))
        if s_prev is not None and q_exec is not None:
            demand = self.torque_demand(s_prev, q_exec)
            terms["torque_limit"] = cfg.torque_limit * torch.where(((tape["family"] == 3) | (tape["family"] == 6) | (tape["family"] == 7)) if self.mixed_six else (tape["family"] >= 2), cfg.torque_limit_step, 1.0) * (
                demand - cfg.torque_limit_margin).clamp_min(0.0).square().sum(-1)
        else:
            demand = torch.zeros_like(q)
            terms["torque_limit"] = torch.zeros_like(tts)
        beyond = ((self.hard_lo + cfg.range_keepout_margin - q).clamp_min(0) + (q - self.hard_hi + cfg.range_keepout_margin).clamp_min(0)) * self.keepout
        if cfg.range_keepout_lookahead_s > 0:
            projected = projected_range_excess(q, s[:, 13 + NJ:], self.hard_lo, self.hard_hi,
                                               cfg.range_keepout_lookahead_s, cfg.range_keepout_margin,
                                               torch.clamp_min).abs() * self.keepout
            beyond = torch.maximum(beyond, projected)
        terms["range_keepout"] = cfg.range_keepout * (1 - torch.exp(-beyond.square().sum(-1) / cfg.range_keepout_std ** 2))
        if cfg.v11_packets:
            for key in ("racket_normal", "direct_face", "racket_velocity", "racket_drive",
                        "direct_drive", "return_velocity", "racket_steady"):
                if key in terms:
                    terms[key] = terms[key] * tape["direction_trust"]
        hit = legal = None
        impact_cos = None
        if "causal_flight" in tape and s_prev is not None and (self.revised or cfg.causal_return_weight or (detail and self.mixed_six)):
            past_bodies = self.kin(s_prev)
            previous = self.racket(past_bodies,tape["sign"])
            angular = (past_bodies[2][:,self.wrist], bodies[2][:,self.wrist]) if cfg.v12_contact else ()
            if contact_window is not None:
                contact_window.append(torch.stack((*previous, rpos, rvel, physical_normal, *angular), dim=1))
            elif self.revised:
                impact = [] if cfg.v11_packets else None
                landing_info = []
                hit, legal, xy, gap = contacted_return(tape["tpos"], tape["vin"], tape["spin"], tts,
                    previous, (rpos, rvel, physical_normal), self.dt, physical_details=True, impact=impact,
                    table_y=tape.get("table_y",-.34), angular=angular, landing_info=landing_info)
                unplayed = ~tape["in_hold"].bool() & ~tape["prior_contact"].bool()
                hit = hit & unplayed
                legal = legal & hit
                terms.update(physical_strike_terms(cfg, hit, legal, xy, tape["return_aim"], gap,
                                                   tts, tape["goal_visible"] * unplayed))
                land_err = (xy - tape["return_aim"]).square().sum(-1)
                if impact is not None:
                    if cfg.v12_tracking:
                        from .ft48_v12 import contact_bonus
                    else:
                        from .ft48_v11 import contact_bonus
                    prev = previous_tape if previous_tape is not None else tape
                    visible = prev["goal_visible"] * (prev["flight_serial"] == tape["flight_serial"])
                    if cfg.v14_sha256:
                        terms["landing"] = probe_landing(cfg, terms["landing"], hit, xy, landing_info, prev["obs_tvel"], visible)
                    bonus, impact_cos = contact_bonus(*impact, prev["obs_tvel"],
                        hit * visible * tape["direction_trust"], legal)
                    terms["contact_face"] = cfg.contact_face_weight * bonus
            else:
                hit, legal, quality = contacted_return(tape["tpos"], tape["vin"], tape["spin"], tts,
                                                      previous, (rpos, rvel, rnormal), self.dt)
                terms["causal_return"] = cfg.causal_return_weight * tape.get("physical_question", tape["causal_flight"]) * (1 - tape["in_hold"]) * quality
        total = self.dt * sum(terms.values())
        if body_joints is not None:
            if detail:
                raise ValueError("Request body rewards or detailed diagnostics separately")
            # Reuse the very same per-joint errors (including the phase and smooth masks).
            # Racket path/speed, returns, global posture, table/torque/range guards and
            # mixed waist+arm targets stay in the team reward shared by both branches.
            rate_weight = cfg.action_rate + cfg.hold_action_rate * tape["in_hold"][:, None]
            joint_terms = rate_weight * joint_rate + cfg.action_accel * joint_accel + cfg.joint_limit * limit_excess
            upper_ids, lower_ids = body_joints
            upper = joint_terms.index_select(-1, upper_ids).sum(-1) + sum(terms[k] for k in UPPER_REWARD_TERMS)
            if self.revised:
                upper = upper + terms["stroke_imitation"]
            lower = joint_terms.index_select(-1, lower_ids).sum(-1) + sum(terms[k] for k in LOWER_REWARD_TERMS if k in terms)
            if cfg.stroke_waist_imitation:
                lower = lower + terms["stroke_waist_imitation"]
            return total, self.dt * upper, self.dt * lower
        if not detail:
            return total
        info = dict(terms=terms, racket_pos_err=(rpos - tape["tpos"]).norm(dim=-1),
                    racket_along=((rpos - tape["tpos"]) * tnormal).sum(-1),  # signed, along the commanded velocity: < 0 = late
                    table_depth=self.table_depth(bodies, edge=edge).amax(-1),
                    racket_vel_err=(rvel - tvel).norm(dim=-1), racket_cos=cos, racket_approach=(rvel * rnormal).sum(-1),
                    return_err=out_err.sqrt(), landing_err=land_err.sqrt(), face_rate=face_rate,
                    torque_ratio=demand.amax(-1),
                    range_excess=(((self.hard_lo - q).clamp_min(0) + (q - self.hard_hi).clamp_min(0)) * self.active).amax(-1))
        if self.mixed_six and hit is not None:
            if impact_cos is not None:
                info["impact_cos"] = impact_cos
                info["impact_visible"] = visible
                if cfg.v12_bank:
                    from .ft48_v12 import errors
                    info["impact_errors"] = errors(*impact,prev["obs_tvel"])
            info["physical_hit"] = hit & ~tape["in_hold"].bool()
            info["physical_legal"] = legal & ~tape["in_hold"].bool()
            if self.early_prepare:
                info["command_drive_mps"] = (rvel * tnormal).sum(-1)
        return total, info

    def window_contact_reward(self, contact_window, tape):
        """Score the reached ticks in time-major order for actor returns and critic targets."""
        racket = torch.stack(contact_window).flatten(0, 1).unbind(1)

        def reached(field):
            return tape[field][:, 1:].transpose(0, 1).flatten(0, 1)

        if getattr(self.cfg, "mixed_six_revised", False):
            impact = [] if getattr(self.cfg, "v11_packets", "") else None
            landing_info = []
            hit, legal, xy, gap = contacted_return(reached("tpos"), reached("vin"), reached("spin"),
                reached("tts"), racket[:3], racket[3:6], self.dt, physical_details=True, impact=impact,
                table_y=reached("table_y") if "table_y" in tape else -.34, angular=racket[6:], landing_info=landing_info)
            steps = len(contact_window)
            hit = (hit & ~reached("in_hold").bool()).reshape(steps, -1)
            serial = reached("flight_serial").reshape(steps, -1)
            unplayed = unplayed_steps(hit, serial, tape["prior_contact"][:, 1]).flatten() & ~reached("in_hold").bool()
            terms = physical_strike_terms(self.cfg, hit.flatten() & unplayed, legal, xy, reached("return_aim"), gap,
                                         reached("tts"), reached("goal_visible") * unplayed)
            if impact is not None:
                if getattr(self.cfg,"v12_tracking",False):
                    from .ft48_v12 import contact_bonus
                else:
                    from .ft48_v11 import contact_bonus
                def preceding(key):
                    return tape[key][:, :-1].transpose(0, 1).flatten(0, 1)
                visible = preceding("goal_visible") * (preceding("flight_serial") == reached("flight_serial"))
                if self.cfg.v14_sha256:
                    terms["landing"] = probe_landing(self.cfg, terms["landing"], hit.flatten() & unplayed, xy,
                                                       landing_info, preceding("obs_tvel"), visible)
                bonus, _ = contact_bonus(*impact, preceding("obs_tvel"),
                    hit.flatten() * unplayed * visible * reached("direction_trust"), legal)
                terms["contact_face"] = self.cfg.contact_face_weight * bonus
            return self.dt * sum(terms.values()).reshape(steps, -1)
        _, _, quality = contacted_return(reached("tpos"), reached("vin"), reached("spin"),
                                         reached("tts"), racket[:3], racket[3:], self.dt)
        reward = self.cfg.causal_return_weight * reached("physical_question") * (1 - reached("in_hold")) * quality
        return self.dt * reward.view(len(contact_window), -1)

    def torque_demand(self, s, q_exec):
        """PD torque a command asks for in state ``s`` as a share of each motor's limit (N, NJ), at the nominal
        policy gains. The plant clamps it: above 1 the motor is saturated."""
        tau = self.policy_kp * (q_exec - s[:, 13:13 + NJ]) - self.policy_kd * s[:, 13 + NJ:13 + 2 * NJ]
        return tau.abs() / self.effort.clamp_min(1e-6) * self.active

    def term_prob(self, s, tape):
        return soft_termination(s, tape["ref"], self.cfg.termination_softness)

    def terminated(self, s, tape):
        return termination_error(s, tape["ref"]) > 1.0

    # ------------------------------------------------------------------ critic input
    def critic_obs(self, s, a_prev, tape, ctx):
        """Privileged value input: state, reference error, ball command and sim context."""
        ref = tape["ref"]
        p, quat = s[:, 0:3], s[:, 3:7]
        R = quat_to_matrix(quat)
        to_body = lambda v: (R.transpose(-1, -2) @ v[..., None])[..., 0]  # noqa: E731
        family = torch.nn.functional.one_hot(tape["family"].long(), self.motor_count).float()
        return torch.cat((
            represent(s), ref[:, 13:13 + NJ] - s[:, 13:13 + NJ], ref[:, 13 + NJ:], a_prev,
            to_body(ref[:, 0:3] - p), -quat_to_matrix(ref[:, 3:7])[:, 2, :],
            to_body(tape["tpos"] - p), to_body(tape["tvel"]), -p,
            tape["tts"][:, None], torch.stack((tape["in_hold"], tape["idle"], tape["sign"]), -1), family, ctx,
        ), -1)

    def context(self):
        return self.sim.ctx

    # ------------------------------------------------------------------ metrics
    @torch.no_grad()
    def observe(self, s, tape, reward, info, terminated, truncated):
        """Accumulate strike statistics at the exact strike tick (clock at frame 60)."""
        m = self._m
        executed = tape["family"].long()
        strike = (self.k == STRIKE_FRAME) & (self.hold == 0) & ~terminated
        if self.mixed_six:
            self.ball_outcomes[:,0] |= info["physical_hit"]
            self.ball_outcomes[:,1] |= info["physical_legal"]
            done = ~self.ball_outcomes[:,2] & ((self.k >= STRIKE_FRAME + 6) | terminated | truncated)
            if self.revised:
                done &= self.hold == 0
            lateral = self.q_pos[self.row,1]
            edge = (lateral < -.8) | (lateral >= .5)
            group = torch.where(self.causal_active, 2, edge.long())
            members = torch.nn.functional.one_hot(group, 3).float() * done[:,None]
            outcomes = torch.cat((torch.ones_like(done[:,None]), self.ball_outcomes[:,:2]),1)
            m["mixed_outcomes"] += members.T @ outcomes.float()
            if self.heldout_ik_verified is not None:
                verified_done = done & self.heldout_ik_verified[self.row]
                m["ik_verified_outcomes"] += (verified_done[:, None] & outcomes).sum(0)
            if self.revised:
                groups = torch.nn.functional.one_hot(executed + self.motor_count * self.causal_active.long(), 2*self.motor_count).float()
                # Count physical attempts even if a fall prevents arrival at the strike tick.
                m["stroke_sources"][:,:3] += groups.T @ (done[:,None] * outcomes).float()
                teach = torch.stack((strike, strike * tape["stroke_reference"]), dim=1)
                m["stroke_sources"][:,3:] += groups.T @ teach.float()
                if "p0_audit" in m:
                    from .ft48_teacher_p0 import record as record_p0
                    record_p0(self, tape, strike)
                    if "bh9" in m:
                        from .ft48_step_bh import record as step_record
                        step_record(self, tape, strike, done, outcomes)
                legal_by_family = torch.nn.functional.one_hot(executed, self.motor_count) * info["physical_legal"][:,None]
                m["landing_samples"] += legal_by_family.sum(0)
                m["landing_err"] += (legal_by_family * info["landing_err"][:, None]).sum(0)
                m["landing_ok"] += (legal_by_family * (info["landing_err"] < .2)[:, None]).sum(0)
                if self.early_prepare:
                    # Attribute the first contact tick to the stroke actually requested.
                    code = tape["hand_locked"].long()
                    chosen = torch.nn.functional.one_hot((code - 1).clamp_min(0), self.motor_count)
                    samples = chosen * (info["physical_hit"] & (code > 0))[:, None]
                    if "impact_cos" in info:
                        samples = samples * ~self.ball_outcomes[:, 2:3]
                    angle = info["racket_cos"].clamp(-1, 1).acos().rad2deg()
                    m["contact_commands"] += samples.T.float() @ torch.stack(
                        (torch.ones_like(angle), angle, info["command_drive_mps"]), dim=1)
                    if "impact_cos" in info:
                        from .ft48_v11 import completed_angles
                        visible_hit = info["physical_hit"] & info["impact_visible"].bool()
                        if self.v12_sampler is not None:
                            from .ft48_v12 import record
                            record(self.v12_sampler,m["v12"],self.causal_id,self.causal_active,
                                   self._contact_errors,visible_hit,info["impact_errors"],done,outcomes,
                                   self.causal.notice_lead[self.causal_id])
                        m["impact_angles"] += completed_angles(self._impact_deg, info["impact_cos"],
                                                               visible_hit, done)
            self.ball_outcomes[:,2] |= done
        fam = torch.nn.functional.one_hot(executed, self.motor_count).float() * strike[:, None].float()
        pos, vel = info["racket_pos_err"], info["racket_vel_err"]
        normal = torch.rad2deg(torch.acos(info["racket_cos"].clamp(-1, 1)))
        m["strikes"] += fam.sum(0)
        if "causal_counts" in m:
            active = strike & self.causal_active
            first_side = self.causal.first_side[self.causal_id]
            correct_side = torch.where(tape["tpos"][:,1] <= self.cfg.side_bounds[1],1.,-1.)
            received = active & (first_side != 0)
            last_side = self._causal_tick()[:,8]
            locked = active & (last_side != 0)
            first_ok, last_ok = first_side == correct_side, last_side == correct_side
            if self.selector is not None:
                pairs = self.teacher_pairs[self.row] != 0
                forehand, backhand = pairs[:, ::2].any(1), pairs[:, 1::2].any(1)
                first_ok = torch.where(first_side > 0, forehand, backhand)
                last_ok = torch.where(last_side > 0, forehand, backhand)
            wrong_first = received & ~first_ok
            lock_lead = (self.causal.pose_lock_leads[self.causal_pose.clamp_min(0), self.causal_id]
                         if self.causal.pose_lock_leads is not None else self.causal.lock_lead[self.causal_id])
            values = (active, received, wrong_first, wrong_first & locked & last_ok,
                      locked, locked & ~last_ok,
                      received*self.causal.notice_lead[self.causal_id], locked*lock_lead)
            m["causal_counts"] += torch.stack([x.sum() for x in values])
            if self.revised:
                code = tape["hand_locked"]
                committed = active & (code > 0)
                lead = self.causal.style_leads[self.causal_pose.clamp_min(0), self.causal_id]
                correct_style = code == self.family + 1 if self.selector is None else tape["stroke_reference"].bool()
                m["style_locks"] += torch.stack((committed.sum(), (committed & correct_style).sum(),
                    (locked & last_ok).sum(), (committed * lead).sum()))
        m["pos"] += (fam * (pos < 0.075)[:, None]).sum(0)
        comp = (pos < 0.075) & (vel < 0.5) & (normal < 15.0)
        m["comp"] += (fam * comp[:, None]).sum(0)
        m["short_strikes"] += (fam * self.short[:, None]).sum(0)
        # Table: deepest point from the announcement to the strike tick, counted per strike.
        self._stroke_table = torch.maximum(self._stroke_table, info["table_depth"])
        m["table"] += (fam * (self._stroke_table > 0.0)[:, None]).sum(0)
        m["short_comp"] += (fam * (comp & self.short)[:, None]).sum(0)
        m["rush_strikes"] += (fam * self.rush[:, None]).sum(0)
        m["rush_comp"] += (fam * (comp & self.rush)[:, None]).sum(0)
        m["vb"] += (fam * ((pos < 0.095) & (info["racket_approach"] > 0.3))[:, None]).sum(0)
        m["pos_err"] += (fam * pos[:, None]).sum(0)
        m["vel_err"] += (fam * vel[:, None]).sum(0)
        m["normal_err"] += (fam * normal[:, None]).sum(0)
        m["return_err"] += (fam * info["return_err"][:, None]).sum(0)
        m["return_ok"] += (fam * (info["return_err"] < 0.3)[:, None]).sum(0)
        if not self.revised:
            m["landing_err"] += (fam * info["landing_err"][:, None]).sum(0)
            m["landing_ok"] += (fam * (info["landing_err"] < 0.2)[:, None]).sum(0)
        m["face_rate"] += (fam * info["face_rate"][:, None]).sum(0)
        if "retime" in m and "retimed" in tape:  # strokes whose strike moved earlier / stayed / moved later
            moved = torch.stack((tape["retimed"] < 0, tape["retimed"] == 0, tape["retimed"] > 0), -1).float() * strike[:, None].float()
            m["retime"] += torch.stack(((moved).sum(0), (moved * comp[:, None]).sum(0), (moved * info["racket_along"][:, None]).sum(0),
                               (moved * info["landing_err"][:, None]).sum(0), (moved * pos[:, None]).sum(0)))
        m["falls"] += terminated.float().sum()
        m["resets"] += (terminated | truncated).float().sum()
        swinging = (tape["in_hold"] < 0.5) & (tape["idle"] < 0.5)
        m["torque"] += (info["torque_ratio"] >= 1.0).float().sum()
        m["torque_stroke"] += ((info["torque_ratio"] >= 1.0) & swinging).float().sum()
        m["stroke_ticks"] += swinging.float().sum()
        m["beyond"] += (info["range_excess"] > 0.002).float().sum()
        if "reviewed_health" in m:
            # Values are per visible, committed control tick. A later flight is
            # never attributed to a prior stroke. Do not read a training IK on heldout.
            code = tape["hand_locked"]
            masks = [swinging & (code == 5), swinging & (code == 8)]
            if not getattr(self, "right_eval", False):
                key = torch.where(self.causal_active, self.right_stream[self.causal_id],
                                  self.right_fixed[self.row.clamp_max(self.professor_count)])
                masks.append(masks[1] & (key > 0) & (self.right_label[key, 20] < .45))
            elapsed = self.k - STRIKE_FRAME
            windows = (elapsed.abs() <= 5, (elapsed > 5) & (elapsed <= 30),
                       (elapsed > 30) & (elapsed <= 50))
            included = torch.stack([m0 & w for m0 in masks for w in windows], dim=1)
            tilted = (1 - 2 * (s[:,4].square() + s[:,5].square())) <= math.cos(math.radians(35.))
            event = torch.stack((torch.ones_like(terminated), terminated, info["torque_ratio"] >= 1.,
                                 info["range_excess"] > .002, tilted | (s[:,2] < .78)), dim=1)
            m["reviewed_health"][:len(masks)*3] += included.float().T @ event.float()
        for k, v in info["terms"].items():
            m["terms"][k] = m["terms"].get(k, 0.0) + v.mean()
        m["steps"] = m.get("steps", 0) + 1

    def metrics(self):
        """Strike rates since the last call, overall and per family."""
        m = self._m
        n = m["strikes"].clamp_min(1)
        total = m["strikes"].sum().clamp_min(1)
        landing_n = m["landing_samples"].clamp_min(1) if self.revised else n
        landing_total = m["landing_samples"].sum().clamp_min(1) if self.revised else total
        out = {
            "task/strikes": m["strikes"].sum(),
            "task/hit_rate": m["comp"].sum() / total,  # pos < 7.5 cm, vel < 0.5 m/s, normal < 15 deg at the strike tick
            "task/position_pass_rate": m["pos"].sum() / total,
            "task/virtual_hit_rate": m["vb"].sum() / total,
            "task/strike_pos_err_m": m["pos_err"].sum() / total,
            "task/strike_vel_err_mps": m["vel_err"].sum() / total,
            "task/strike_normal_err_deg": m["normal_err"].sum() / total,
            "task/return_err_mps": m["return_err"].sum() / total,  # outgoing ball velocity vs the commanded stroke's
            "task/return_within_0p3_mps": m["return_ok"].sum() / total,
            "task/landing_err_m": m["landing_err"].sum() / landing_total,  # predicted landing vs the commanded stroke's landing
            "task/landing_within_0p2_m": m["landing_ok"].sum() / landing_total,
            "task/face_rate_deg_s": math.degrees(1.0) * m["face_rate"].sum() / total,  # turning of the face direction at the strike tick
            "task/falls_per_step": m["falls"].sum() / max(1, m.get("steps", 0)) / self.N,
        }
        out["task/table_touch_rate"] = m["table"].sum() / total  # strokes whose blade, handle or hand dipped below the table top
        ticks = max(1, m.get("steps", 0)) * self.N
        out["task/torque_at_limit_tick_rate"] = m["torque"].sum() / ticks  # ticks whose command asked a motor for its limit or more
        out["task/torque_at_limit_stroke_tick_rate"] = m["torque_stroke"].sum() / m["stroke_ticks"].sum().clamp_min(1)
        out["task/joint_beyond_range_tick_rate"] = m["beyond"].sum() / ticks  # ticks with a joint over 2 mrad beyond its hard range
        out["task/short_notice_strikes"] = m["short_strikes"].sum()
        out["task/short_notice_hit_rate"] = m["short_comp"].sum() / m["short_strikes"].sum().clamp_min(1)
        out["task/rush_strikes"] = m["rush_strikes"].sum()
        out["task/rush_hit_rate"] = m["rush_comp"].sum() / m["rush_strikes"].sum().clamp_min(1)
        for f, name in enumerate(self.motor_names):
            if self.cfg.v13_right_sha256:
                out[f"{name}/window_strikes"] = m["strikes"][f].clone()
                out[f"{name}/window_landings"] = m["landing_samples"][f].clone()
                out[f"{name}/window_rush_strikes"] = m["rush_strikes"][f].clone()
            out[f"{name}/hit_rate"] = m["comp"][f] / n[f]
            out[f"{name}/strike_pos_err_m"] = m["pos_err"][f] / n[f]
            out[f"{name}/return_err_mps"] = m["return_err"][f] / n[f]
            out[f"{name}/landing_err_m"] = m["landing_err"][f] / landing_n[f]
            out[f"{name}/face_rate_deg_s"] = math.degrees(1.0) * m["face_rate"][f] / n[f]
            out[f"{name}/short_notice_strikes"] = m["short_strikes"][f].clone()
            out[f"{name}/short_notice_hit_rate"] = m["short_comp"][f] / m["short_strikes"][f].clamp_min(1)
            out[f"{name}/rush_hit_rate"] = m["rush_comp"][f] / m["rush_strikes"][f].clamp_min(1)
        if self.cfg.v13_right_sha256:
            out["task/stroke_ticks"] = m["stroke_ticks"].sum()
            rows = m["reviewed_health"].clone()
            m["reviewed_health"].zero_()
            for j, name in enumerate(("five", "eight", "eight_span_lt450")):
                if j == 2 and getattr(self, "right_eval", False):
                    continue
                for k, phase in enumerate(("impact", "recovery", "late")):
                    prefix = f"review/{name}_{phase}_"
                    for metric, counter in zip(("ticks", "terminated", "torque", "range", "posture"), rows[3*j+k]):
                        out[prefix+metric] = counter
        if self.revised:
            if self.early_prepare:
                for name, (count, angle, speed) in zip(self.motor_names, m["contact_commands"].clone()):
                    out[f"{name}/contact_command_samples"] = count
                    out[f"{name}/contact_tick_face_err_deg"] = angle / count.clamp_min(1)
                    out[f"{name}/contact_tick_drive_mps"] = speed / count.clamp_min(1)
                m["contact_commands"].zero_()
                if "impact_angles" in m:
                    out["rally/early_handoffs"] = m["early_handoffs"][0].clone()
                    m["early_handoffs"].zero_()
                    out["rally/handoff_probability"] = self.rally_mix
                    out["ft48/notice_delay_probability"] = self.notice_mix
                    out["ft48/certified_short_probability"] = self.certified_mix
                    if "v12" in m:
                        from .ft48_v12 import report
                        report(m["v12"],out)
                    count, angle, tight, tail = m["impact_angles"].clone()
                    out["impact/visible_contacts"] = count
                    for key, value in (("angle_deg", angle), ("within_10", tight), ("over_20", tail)):
                        if count > 0:
                            out["impact/" + key] = value / count
                    m["impact_angles"].zero_()
            for i, row in enumerate(m["stroke_sources"].clone()):
                source = "stream" if i >= self.motor_count else "ft48"
                prefix = f"{source}/{self.motor_names[i % self.motor_count]}"
                for key, count in zip(("attempts", "contacts", "legal_returns", "strike_ticks", "supervised"), row):
                    out[f"{prefix}/{key}"] = count
            m["stroke_sources"].zero_()
            if "p0_audit" in m:
                from .ft48_teacher_p0 import report as report_p0
                report_p0(self,out)
                if "bh9" in m:
                    from .ft48_step_bh import report as step_report
                    step_report(self,out)
            attempts, hits, returns = m["mixed_outcomes"].sum(0)
            out.update({"task/physical_attempts": attempts, "task/physical_contact_rate": hits / attempts.clamp_min(1),
                        "task/physical_legal_return_rate": returns / attempts.clamp_min(1)})
            locked, correct, hand, lead_sum = m["style_locks"].clone()
            out.update({"planner/stroke_locked": locked, "planner/stroke_correct": correct,
                        "planner/hand_correct": hand, "planner/mean_stroke_lock_lead_s": lead_sum / locked.clamp_min(1),
                        "task/landing_samples": m["landing_samples"].sum(),
                        "curriculum/teacher_share": self.teacher_share})
            m["style_locks"].zero_()
            m["landing_samples"].zero_()
        if self.mixed_six:
            for group, counts in zip(("ft48_interior","ft48_edge","native_stream"), m["mixed_outcomes"].clone()):
                for metric, value in zip(("attempts","contacts","legal_returns"), counts):
                    out[f"{group}/{metric}"] = value
            m["mixed_outcomes"].zero_()
            if self.heldout_ik_verified is not None:
                for metric, value in zip(("attempts", "contacts", "legal_returns"), m["ik_verified_outcomes"].clone()):
                    out[f"ik_verified/{metric}"] = value
                m["ik_verified_outcomes"].zero_()
        if "causal_counts" in m:
            attempts, seen, wrong, corrected, locked, missed, first_sum, lock_sum = m["causal_counts"].clone()
            out.update({"planner/completed_strikes": attempts, "planner/received": seen,
                        "planner/first_wrong": wrong, "planner/corrected_before_lock": corrected,
                        "planner/locked": locked, "planner/locked_wrong": missed,
                        "planner/mean_first_lead_s": first_sum/seen.clamp_min(1),
                        "planner/mean_lock_lead_s": lock_sum/locked.clamp_min(1)})
            m["causal_counts"].zero_()
        if "retime" in m:  # TaskCfg.retime_probability: strike moved earlier / not at all / later
            rt = m["retime"]
            for j, name in enumerate(("earlier", "unmoved", "later")):
                c = rt[0, j].clamp_min(1)
                out[f"retime/{name}_strikes"] = rt[0, j].clone()
                out[f"retime/{name}_hit_rate"] = rt[1, j] / c
                out[f"retime/{name}_along_m"] = rt[2, j] / c  # racket - target along the commanded velocity at the strike tick
                out[f"retime/{name}_landing_err_m"] = rt[3, j] / c
                out[f"retime/{name}_strike_pos_err_m"] = rt[4, j] / c
            rt.zero_()
        steps = max(1, m.get("steps", 0))
        out.update({f"reward/{k}": v / steps for k, v in m["terms"].items()})
        for key in ("strikes", "pos", "comp", "vb", "pos_err", "vel_err", "normal_err", "short_strikes",
                    "short_comp", "rush_strikes", "rush_comp", "return_err", "return_ok", "landing_err", "landing_ok", "face_rate", "table", "falls", "resets",
                    "torque", "torque_stroke", "stroke_ticks", "beyond"):
            m[key].zero_()
        m["terms"], m["steps"] = {}, 0
        return out

    def state_dict(self):
        return dict(q0=self.q0)

    def load_state_dict(self, state):
        # Encoder offsets are per-environment randomization: keep them on a same-size resume,
        # redraw them (already done in __init__) when the environment count differs.
        if "q0" in state and state["q0"].shape == self.q0.shape:
            self.q0.copy_(state["q0"])
