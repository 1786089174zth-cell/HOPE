"""Materialize the offline B packetizer and Planner profiles. Does not start any service."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supermimic_hope.core import ft48_b_profiles as profiles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('native','streaming'),default='native')
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args()
    payload=profiles.profiles()
    opts.output.mkdir(parents=True,exist_ok=False)
    for name,text in payload.items():
        if name.startswith(opts.mode+'/'):
            (opts.output/Path(name).name).write_text(text)
    print(opts.mode,opts.output)


if __name__=='__main__':
    main()
