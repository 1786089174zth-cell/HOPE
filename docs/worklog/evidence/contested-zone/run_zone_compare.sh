set -e
cd /mnt/c/Users/ROG/Desktop/UCB/Capstone/HOPE-provisional-hysteresis/hope_training/supermimic_hope
O=/mnt/d/CapstoneTraining/validation-runs/contested-zone-20261211
S=../../docs/worklog/evidence/contested-zone/zone_flips.py
export HOPE_EXPERIMENT_TWO_PACKET=1 HOPE_COHERENT_TWO_PACKET=1 PYTHONPATH=.
HOPE_ZONE= python3 $S $O/flips_plain.csv heldout heldout_late > $O/flips_plain.txt &
HOPE_ZONE=-0.475,-0.275,1.0 python3 $S $O/flips_z100.csv heldout heldout_late > $O/flips_z100.txt &
HOPE_ZONE=-0.475,-0.275,0.0 python3 $S $O/flips_z000.csv heldout heldout_late > $O/flips_z000.txt &
wait
python3 - <<'EOF'
import csv
O = "/mnt/d/CapstoneTraining/validation-runs/contested-zone-20261211"
for name in ("plain", "z100", "z000"):
    rows = list(csv.DictReader(open(f"{O}/flips_{name}.csv")))
    near = [r for r in rows if -0.30 <= float(r["y_from_split"]) < 0.10]
    def rate(sel, key):
        return sum(int(r[key]) > 0 for r in sel) / max(1, len(sel)) * 100
    lo = [r for r in near if float(r["z"]) < 1.0]
    hi = [r for r in near if float(r["z"]) >= 1.0]
    edge = [r for r in near if 0.92 <= float(r["z"]) < 1.08]
    print(f"{name:6s} all {len(rows)}: hand change {rate(rows,'pre_flips')+0:.1f}% pre-lock, "
          f"{rate(rows,'post_flips'):.1f}% post-lock | near split (-0.30..+0.10 from split) {len(near)}: "
          f"change below 1.0 m {rate(lo,'pre_flips'):.1f}% ({len(lo)}), above {rate(hi,'pre_flips'):.1f}% ({len(hi)}), "
          f"0.92-1.08 m {rate(edge,'pre_flips'):.1f}% ({len(edge)})")
EOF
