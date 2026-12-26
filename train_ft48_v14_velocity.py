"""A single, explicit stage of the local FT48 V14 single-MLP P0 teacher candidate. No automatic chaining."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / 'hope_training/supermimic_hope'
STAGES = {'check-only':0,'smoke':8,'local-smoke':8,'pilot-300':300,'pilot-10000':10000,'large':100000}
RUN = 'FT48-V14-Teacher-Fixed-Velocity-6144-Fresh-100K-S17'
PROJECT = 'BerkeleyPingPong/hope_supermimic'
def sha(file):
    with file.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()
def read(path):
    return json.loads(path.read_text())
def verify(inputs):
    path = ROOT/'FT48_KIT.json'
    kit = read(path)
    for root,items in [(ROOT, kit['files']), (inputs, kit['inputs'])]:
        for rel,digest in items.items():
            file=root/rel
            if not file.is_file() or sha(file)!=digest:
                raise ValueError('Missing or changed kit file '+str(file))
    return sha(path)
def arguments(stage,inputs,output):
    return [str(inputs/'bank'), str(output), '--large','--home','mixed','--recipe',
            str(PKG/'configs/ft48_v14_p0_velocity_fresh_s17.json'), '--v13-actor-radius','masked',
            '--v13-screened-six','--v13-right-step','--v13-b','--v13-c','rally','--v13-d','--v14',*{
                'check-only':['--check-only'],'smoke':['--smoke','--wandb'],
                'local-smoke':['--smoke'],'pilot-10000':['--pilot','10000','--wandb'],
                'pilot-300':['--pilot','300','--wandb'],'large':['--wandb']}[stage]]
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--accepted',type=Path,help='Verified preceding run directory, never used as model input')
    modes=parser.add_mutually_exclusive_group(required=True)
    for stage in STAGES:
        modes.add_argument('--'+stage,action='store_const',dest='stage',const=stage)
    a=parser.parse_args(argv)
    data=a.inputs.resolve()
    target=a.output.resolve()
    if target.exists() or a.output.is_symlink():
        parser.error('Output already exists')
    if (a.stage=='large' and target.name!=RUN) or (a.stage!='large' and target.name==RUN):
        parser.error('Use the official run name only for the 100k run')
    prev={'large':300,'pilot-10000':300,'pilot-300':8}.get(a.stage)
    if bool(a.accepted)!=bool(prev):
        parser.error('Verify the preceding explicit stage before continuing')
    version=verify(data)
    if prev:
        manifest=read(a.accepted/'accepted.json')
        if (manifest.get('candidate')!='V14-Teacher-Fixed-Velocity' or manifest['iterations']!=prev or manifest['source_version']!=version or
            manifest['online_check'] is not True or manifest['checkpoint_sha256']!=sha(a.accepted/f'model_{prev}.pt')):
            parser.error('Preceding check does not match this kit')
    os.environ.update(HOPE_VERIFIED_TEACHER_CACHE=str(data/'teachers'), FT48_SOURCE_VERSION=version,
                      HOPE_EXPANDED_PLANNER_BANK=str(data/'bank'), OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if a.stage!='check-only':
        import torch
        if (not torch.cuda.is_available() or '4090' not in torch.cuda.get_device_name()
            or str(torch.__version__)!='2.7.0+cu128'):
            parser.error('Expected the validated RTX 4090 environment')
        for name in ('WANDB_RUN_ID','WANDB_RESUME','WANDB_SWEEP_ID','WANDB_NAME','WANDB_RUN_GROUP','WANDB_DISABLED'):
            os.environ.pop(name,None)
        os.environ.update(WANDB_ENTITY=PROJECT.split('/')[0], WANDB_PROJECT=PROJECT.split('/')[1],
            WANDB_MODE='disabled' if a.stage=='local-smoke' else 'online',WANDB_DISABLE_CODE='true',
            WANDB_IGNORE_GLOBS='*.pt,*.pth,*.onnx,*.npz,*.npy,*.zip,*.ckpt')
    sys.path.insert(0,str(PKG/'tools'))
    import train_coherent_fresh
    train_coherent_fresh.main(arguments(a.stage,data,target))

if __name__=='__main__':
    main()
