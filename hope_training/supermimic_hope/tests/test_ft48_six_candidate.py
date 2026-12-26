"""Regression checks for the explicit six-action laboratory recipe. CPU, no networks."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from supermimic_hope.core import ft48_shadow as sh
ROOT=Path(__file__).resolve().parents[1]
def recipe():
    cfg=SimpleNamespace(**json.loads((ROOT/'configs/ft48_v13_six_candidate.json').read_text())['task'])
    cfg.v12_bank=json.loads((ROOT/'configs/ft48_v12_fresh_s17.json').read_text())['task']['v12_bank']
    cfg.v13_whole_preview=False
    cfg.v13_s3_preview=''
    cfg.retime_probability=0.
    return cfg
def test_original_defaults_and_separate_asset():
    cfg=recipe()
    assert sh.check_candidate(cfg)==2245
    assert cfg.v13_shadow_sha256==sh.SIX_CANDIDATE
    assert sh.file_sha(sh.PATH)!=sh.SIX_CANDIDATE
    assert 'v13_shadow_sha256' not in json.loads((ROOT/'configs/ft48_v13_teachers.json').read_text())['task']
@pytest.mark.parametrize('key,invalid',[('v13_shadow_sha256','7'*64),('v13_refit_sha256','8'*64),('v13_mask_actor_radius',False),('v13_region_sha256','0'*64),('v13_whole_preview',True),('retime_probability',.1),('v13_s3_preview','bad')])
def test_no_incompatible_mixing(key,invalid):
    cfg=recipe()
    setattr(cfg,key,invalid)
    with pytest.raises(ValueError):
        sh.check_candidate(cfg)
def test_original_entry_keeps_long_run_disabled(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parents[1]))
    import train_ft48_v13 as entry
    for flags in [[],['--check-only','--smoke'],['--check-only','--screened-six']]:
        with pytest.raises(SystemExit) as exc:
            monkeypatch.setattr(sys,"argv",["train_ft48_v13.py",'--inputs','fake','--output','unused','--actor-radius','raw',*flags])
            entry.main()
        assert exc.value.code==2
