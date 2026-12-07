"""Complete the offline IK audit, keeping original FT48 rejections and held-out fits isolated."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch

from verify_six_bank import (
    ADAPTED, CAP, DIAGNOSTIC_ROWS, NAMES_ZH, PASS, STAGES, STRIKE_FRAME,
    Audit, a3, atomic_npz, digest, features, six,
)
from scipy.spatial import cKDTree

SPLITS = ("train", "heldout", "professor_unqualified")
ORIGINAL_FOUR = ("原地正手", "原地反手", "跨步正手", "跨步反手")

def append_original_rejections(job):
    """Audit every row in the released archive; original rejections remain outside the training split."""
    bank = job.data
    start = len(bank["row"])
    with np.load(six.FT48) as z:
        rejected = np.flatnonzero(~z["qualified"])
        position = z["target_position_offset"][rejected]
        command = z["target_velocity"][rejected]
        extra = dict(row=rejected, stream=np.zeros(len(rejected),bool), split=np.full(len(rejected),2,np.int8),
                     family=six.styles(position[:,1]), source_family=z["family"][rejected],
                     notice=z["time_to_strike"][rejected],cmd=command,
                     question=np.column_stack((position, z["incoming_velocity"][rejected],
                         z["incoming_spin"][rejected], np.zeros(len(rejected)))))
    ft = features(position,command)
    for family in range(6):
        pool, nearest = job.pools[family]
        original = np.full(len(pool), -1, int)
        for row, seed_ids in job.exact[family].items():
            original[seed_ids] = row
        assert (original >= 0).all() and (bank["split"][original] == 0).all()
        _, near_extra = cKDTree(job.features[original]).query(ft, k=2, workers=job.args.threads)
        job.pools[family] = pool, np.concatenate((nearest, near_extra))
    for key in bank:
        bank[key] = np.concatenate((bank[key],extra[key]))
    job.features = np.concatenate((job.features,ft))
    job.pos = bank["question"][:,:3]
    return start

def grades_from_shards(root, job):
    with (root/"manifest.json").open() as f:
        base_context = json.load(f)
    if base_context != job.context:
        raise ValueError("Full-bank and additional passes must use the same inputs and solver")
    data = job.data
    source = sorted((root/"shards").glob("*.npz")) + sorted((root/"excluded_shards").glob("*.npz"))
    cursor = 0
    result = {}
    for path in source:
        with np.load(path) as z:
            ix = z["index"]
            expected = np.arange(cursor, cursor+len(ix))
            np.testing.assert_array_equal(ix, expected)
            for key in ("row","split","stream","family","source_family"):
                np.testing.assert_array_equal(z[key], data[key][ix])
            if (z["stage"]==0).any() or not (z["tries"]>0).all():
                raise ValueError(f"Unattempted stroke in {path}")
            for key in ("stage","tries","parameters","mesh_landing","previous_reference","boundary"):
                result.setdefault(key,[]).append(z[key])
            cursor += len(ix)
    if cursor != len(data["row"]):
        raise ValueError(f"Only {cursor} of {len(data['row'])} rows are ready")
    result = {k:np.concatenate(v) for k,v in result.items()}
    assert np.array_equal(np.isfinite(result["parameters"]).all(axis=2),result["stage"]==PASS)
    return result

def prepare_refit(job, base, family):
    """Only new training references can seed a second solve; no held-out pose enters this tree."""
    data=job.data
    ok = base["stage"]==PASS
    verified_train = np.flatnonzero(ok[:,family] & (data["split"]==0))
    ids = np.flatnonzero(~ok[:,family] & (
        (data["family"]==family) | base["boundary"] | ~ok.any(axis=1)))
    tree = cKDTree(job.features[verified_train])
    _, near=tree.query(job.features[ids],k=12,workers=job.args.threads)
    near=verified_train[near]
    upper=base["parameters"][near,family,:10]
    separation=np.sum((upper-upper[:,:1])**2,axis=2)
    diversest=np.argmax(separation,axis=1)
    return ids, np.column_stack((near[:,0],near[np.arange(len(ids)),diversest],near[:,6]))

def refine_batch(job, base, family, ids, nearest):
    data, clock = job.data, job.clock
    sign = 1 if family%2 == 0 else -1
    seed = base["parameters"][:,family]
    phase=clock.base[family,STRIKE_FRAME]
    nominal=phase[13+ADAPTED]
    limits=np.stack((np.maximum(-CAP,np.asarray(a3.QDES_LO)[ADAPTED]-nominal),
                     np.minimum(CAP,np.asarray(a3.QDES_HI)[ADAPTED]-nominal)))
    stage=base["stage"][ids,family].copy()
    tries=np.zeros(len(ids),np.int8)
    params=np.full((len(ids),17),np.nan,"f4")
    landing=np.full((len(ids),2),np.nan,"f4")
    # Existing references are first checked at the exact new tuple; every successful
    # transfer must independently pass the unchanged pose, velocity and flight checks.
    recipes=(("transfer",0,0.,0.),("fit",0,0.,0.),("fit",1,-.055,.025),("fit",1,.05,.085),
             ("fit",2,-.035,-.065))
    for mode,neighbor,patch,lift in recipes:
        pending=np.flatnonzero(stage!=PASS)
        if not len(pending):break
        current=ids[pending]; guess=seed[nearest[pending,neighbor]]
        q,cmd=data["question"][current],data["cmd"][current]
        if mode=="transfer":
            solution=guess
            pose,velocity=clock.exact_pose(family,guess,q,cmd)
        else:
            solution=clock.native.fit(phase,q[:,:3],cmd,guess[:,:10],limits,sign,patch,lift)
            pose=(solution[:,17]<=.048)&(solution[:,18]>=.98)
            velocity=solution[:,19]<=.32
        for i in range(0,len(pending),job.args.grade_batch):
            sl=slice(i,i+job.args.grade_batch)
            idx=pending[sl]
            proposed=solution[sl,:17].astype("f4")
            graded,xy=clock.grade(family,proposed,q[sl],cmd[sl],data["notice"][current[sl]],pose[sl],velocity[sl])
            tries[idx]+=1
            stage[idx]=np.maximum(stage[idx],graded)
            passed=graded==PASS
            params[idx[passed]]=proposed[passed]
            landing[idx[passed]]=xy[passed]
    assert (tries>0).all() and np.array_equal(np.isfinite(params).all(axis=1),stage==PASS)
    return dict(index=ids,row=data["row"][ids],split=data["split"][ids],stage=stage,
                tries=tries,parameters=params,mesh_landing=landing)

def refine(job, base):
    dest=job.args.output/"refit_shards"
    dest.mkdir(exist_ok=True)
    for f in range(6):
        ids, nearest=prepare_refit(job,base,f)
        print(f"stroke {f}: {len(ids)} unresolved pairs selected",flush=True)
        for start in range(0,len(ids),job.args.chunk):
            path=dest/f"f{f}-{start:07d}.npz"
            ix=ids[start:start+job.args.chunk]
            if path.exists():
                with np.load(path) as rows:
                    np.testing.assert_array_equal(rows["index"],ix)
                continue
            z=refine_batch(job,base,f,ix,nearest[start:start+len(ix)])
            atomic_npz(path,**z)
        print(f"stroke {f}: second pass finished",flush=True)

def merge_refits(base,job):
    extra_count=0; pairs=0
    files=job.args.output/"refit_shards"
    for f in range(6):
        ok=base["stage"]==PASS
        # Determine the requested rows from the frozen first-pass results.
        expected=np.flatnonzero(~ok[:,f]&((job.data["family"]==f)|base["boundary"]|~base["baseline_any"]))
        found=[]
        for path in sorted(files.glob(f"f{f}-*.npz")):
            with np.load(path) as z:
                idx=z["index"]
                assert (base["stage"][idx,f]!=PASS).all()
                np.testing.assert_array_equal(job.data["row"][idx],z["row"])
                np.testing.assert_array_equal(job.data["split"][idx],z["split"])
                p=z["stage"]==PASS; accepted=idx[p]
                base["stage"][idx,f]=z["stage"]
                base["tries"][idx,f]+=z["tries"]
                base["parameters"][accepted,f]=z["parameters"][p]
                base["mesh_landing"][accepted,f]=z["mesh_landing"][p]
                found.extend(idx);extra_count+=int(p.sum());pairs+=len(idx)
        np.testing.assert_array_equal(np.array(found,int),expected)
    return pairs,extra_count

def write_csv(path,header,rows):
    temp=path.with_name(path.name+".tmp")
    opener=gzip.open if path.name.endswith(".gz") else open
    with opener(temp,"wt",encoding="utf-8-sig",newline="") as handle:
        out=csv.writer(handle,lineterminator="\n")
        out.writerow(header);out.writerows(rows)
    os.replace(temp,path)


def coverage_figure(data, ok, output):
    import importlib.util
    import shutil
    import subprocess
    import sys

    take = (data["split"] == 0) & ~data["stream"]
    positions, flags = data["question"][take, :3], ok[take]
    y, z = positions[:, 1], positions[:, 2]
    assigned = flags[np.arange(len(y)), data["family"][take]]
    bh_only = flags[:, 1::2].any(axis=1) & ~flags[:, ::2].any(axis=1)
    step = .04
    def edges(axis):
        return np.arange(np.floor(axis.min()/step)*step, np.ceil(axis.max()/step)*step+1.5*step, step)
    bins = (edges(y), edges(z))
    count = np.histogram2d(y, z, bins=bins)[0].astype(int)
    hits = np.stack([np.histogram2d(y, z, bins=bins, weights=r.astype(float))[0].astype(int)
                     for r in (assigned, flags.any(axis=1), bh_only)])
    data_path = output.with_name("coverage_bins.npz")
    atomic_npz(data_path, y_edges=bins[0], z_edges=bins[1], count=count, hits=hits)
    interpreter = sys.executable if importlib.util.find_spec("matplotlib") else shutil.which("python3")
    subprocess.run([interpreter, str(Path(__file__).with_name("plot_six_ik.py")),
                    str(data_path), str(output)], check=True)

def summary_document(groups, receipt, data, base, output):
    all_tested=groups["all_audited"]; current=groups["current"]
    def percent(a,b):
        return f"{100*a/b:.1f}%" if b else "—"
    def amount(n):return f"{n:,}"
    lines=[
        "# 六动作逐题离线 IK 核验",
        "",
        f"教授原 FT48 的全部 {amount(len(data['row'][~data['stream']]))} 道固定题和 "
        f"{amount(int(data['stream'].sum()))} 道有击球真值的连续来球，共 "
        f"{amount(all_tested['rows'])} 道。每道球均尝试六个动作，合计 "
        f"{amount(receipt['all_pairs_tested'])} 个题目与动作组合。",
        "同一颗连续球按原始发球编号核验一次。训练边界档中有 8 颗与主档物理状态相同，"
        "晚发首包的留出档与正常留出档共用 852 条物理轨迹。",
        "",
        "## 当前训练与评估使用的题目",
        "",
        "| 来源 | 题数 | 原指定动作通过 | 仅替代动作通过 | 六种均未通过 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label,key in [("固定训练题","ft48_train"),("连续训练题","continuous_train"),("固定留出题","ft48_heldout"),
                      ("连续留出题","continuous_heldout"),("合计","current"),("原 FT48 未通过筛选，单独审计","ft48_originally_unqualified")]:
        a=groups[key]
        lines.append("| "+" | ".join([label,*(amount(a[k]) for k in
            ["rows","original_verified","alternative_only","no_verified"])])+" |")
    q=groups["original_backhand_now_forehand"]
    lines.extend(["","## 教授原标反手、六动作分区改为正手的题","",
        f"当前使用的题中共有 {amount(q['rows'])} 道满足这一条件。在本次搜索中，仅反手有通过解 "
        f"{amount(q['backhand_only'])} 道，仅正手有通过解 {amount(q['forehand_only'])} 道，两侧都有解 "
        f"{amount(q['both_hands'])} 道，尚未找到合格解 {amount(q['no_verified'])} 道。",
        "","## 六个动作","",
        "| 训练题原指定动作 | 题数 | 原动作通过 | 原动作通过率 | 另有替代解、原动作未通过 |",
        "|---|---:|---:|---:|---:|"])
    for f,name in enumerate(NAMES_ZH):
        mask=(data["split"]==0)&(data["family"]==f)
        passed=(base["stage"][mask]==PASS)
        original=passed[:,f];alternative=(passed.any(axis=1)&~original).sum()
        lines.append(f"| {name} | {amount(mask.sum())} | {amount(original.sum())} | "
                     f"{percent(original.sum(),mask.sum())} | {amount(alternative)} |")
    lines.extend(["","## 如何使用这些结果","",
        "- [逐题结果](per_question.csv.gz)包含原题号、训练划分、来源、原手型、六动作分配、各动作验证状态和已验证动作集合。"
        "动作编号 0 至 5 依次为原地正手、原地反手、视频正手、跨步反手、右移重心正手（平滑版）、左移重心反手。",
        "- [争议球明细](review_examples.csv)可直接核对之前讨论的七道题。[训练集击球平面图](coverage.png)按位置展示通过比例。",
        "- [动作可替换表](stroke_compatibility.csv)按原指定动作列出六种动作各自的通过数。一道题可对应多个动作。",
        "- [训练示范](train_verified.npz)每个合格的题号和动作组合占一行。"
        "字段含原始题号、动作编号、腰部修正、右臂角度与角速度修正、击球时刻余量和实体拍预测落点。"
        "关节修正配合当前六个动作片段及训练代码中的时间包络，可还原本次验证的参考动作。",
        "- [留出集示范](heldout_verified.npz)与[教授原先筛掉的题](professor_unqualified_verified.npz)独立保存。",
        "","## 验证条件","",
        "每次固定原题的击球点、期望拍速、来球速度、旋转及相对控制周期的真实击球时刻。"
        "在当前参考动作上调整腰部三关节和右臂七关节，并检查关节范围和挥拍速度。",
        "",
        "通过解须同时满足训练里的 50 Hz 扫掠接触模型和 MuJoCo 实体拍的首次触球评分。"
        "实体拍每 1 ms 检查接触，要求指定拍面且拍边有余量，先碰手臂或拍柄会被排除。"
        "回球按 2 ms 步长积分，要求过网且首次下降到台面高度时位于对方台内。"
        "另外以 10 ms 间隔复查完整参考挥拍与身体、桌面的间隙至少为 1 cm。"
        "动作片段结束后切换到待机指令的瞬间独立于参考挥拍。",
        "",
        f"对 {amount(receipt['second_pass_pairs'])} 个有疑问的组合，又仅用训练集已验证的相近姿态作为初值复算，"
        f"补得 {amount(receipt['new_verified_in_second_pass'])} 个通过解。原版项目评估器分层抽检 "
        f"{receipt['native_reference_checks']} 次，均得到合法回球。两个实现的最大落点差 "
        f"{receipt['largest_landing_difference_m']*1000:.4f} mm。",
        "",
        "数值描述给定动作片段下的离线运动学可行性。有限搜索中的失败应保留为待解。"
        "真机接球、逐包选动作、实际可用准备时间和闭环成功率需要单独评估。",
        "",
        "[数据与校验摘要](receipt.json)中记录了覆盖数、版本和结果文件哈希。"])
    output.write_text("\n".join(lines)+"\n")

def write_report(job,base,pair_count,refit_count):
    d,root=job.data,job.args.output
    (root/"results").mkdir(exist_ok=True)
    out=root/"results";ok=base["stage"]==PASS
    n_options=ok.sum(1)
    ix=np.arange(len(n_options))
    assigned_ok=ok[ix,d["family"]]
    fh,bh=ok[:,::2].any(1),ok[:,1::2].any(1)
    any_ok=n_options>0
    assert np.array_equal(np.isfinite(base["parameters"]).all(axis=2),ok)
    assert np.array_equal(np.isfinite(base["mesh_landing"]).all(axis=2),ok)
    fixed=d["row"][~d["stream"]]
    with np.load(six.FT48) as ft:np.testing.assert_array_equal(np.sort(fixed),np.arange(len(ft["qualified"])))
    assert len(set(zip(d["split"].tolist(),d["row"].tolist())))==len(ix)
    contest=(d["source_family"]>=0)&(d["source_family"]%2!=d["family"]%2)
    def stats(mask):
        return dict(rows=int(mask.sum()),original_verified=int(assigned_ok[mask].sum()),
            alternative_only=int((~assigned_ok&any_ok&mask).sum()),any_verified=int(any_ok[mask].sum()),
            no_verified=int((~any_ok&mask).sum()),forehand_only=int((fh&~bh&mask).sum()),
            backhand_only=int((bh&~fh&mask).sum()),both_hands=int((fh&bh&mask).sum()),
            verified_row_stroke_pairs=int(ok[mask].sum()))
    groups={name:stats((d["split"]==s)&(d["stream"]==b))
        for name,s,b in [("ft48_train",0,0),("continuous_train",0,1),("ft48_heldout",1,0),
                          ("continuous_heldout",1,1),("ft48_originally_unqualified",2,0)]}
    active=d["split"]<2
    groups.update(current=stats(active),all_audited=stats(ix>=0),
                  original_hand_disagrees=stats(contest&active),
                  original_backhand_now_forehand=stats(contest&active&(d["family"]%2==0)))
    breakdown=[]
    for s,label in enumerate(SPLITS):
        for b in (0,1):
            msk=(d["split"]==s)&(d["stream"]==b)
            if not msk.any():continue
            for f in range(6):
                values=stats(msk&(d["family"]==f));breakdown.append([label,("FT48","continuous")[b],NAMES_ZH[f],*values.values()])
    write_csv(out/"by_assigned_stroke.csv",["split","source","assigned",*stats(active)],breakdown)
    alternatives=[]
    grouped_stages=[]
    for s,label in enumerate(SPLITS):
        for stream in (0,1):
            partition=(d["split"]==s)&(d["stream"]==stream)
            if not partition.any():continue
            for f,name in enumerate(NAMES_ZH):
                took=partition&(d["family"]==f)
                alternatives.append([label,("FT48","continuous")[stream],name,int(took.sum()),
                    *ok[took].sum(axis=0).tolist()])
                stages=np.bincount(base["stage"][took,f],minlength=len(STAGES))
                grouped_stages.append([label,("FT48","continuous")[stream],name,*stages.tolist()])
    write_csv(out/"stroke_compatibility.csv",["split","source","assigned","question_count",*NAMES_ZH],alternatives)
    write_csv(out/"assigned_validation_stages.csv",["split","source","assigned",*STAGES],grouped_stages)
    headers=["split","source","raw_row","x_m","y_m","z_m","bank_time_s","original_ft48_stroke","assigned_stroke",
             "assigned_verified","verified_strokes","verified_count",*[f"status_{f}" for f in range(6)]]
    def to_row(i):
        q=d["question"][i]; orig=d["source_family"][i];stroke=d["family"][i]
        return [SPLITS[d["split"][i]],"continuous" if d["stream"][i] else "FT48",int(d["row"][i]),
          *(f"{v:.5f}" for v in q[:3]),f"{d['notice'][i]:.5f}",ORIGINAL_FOUR[orig] if orig>=0 else "",
          NAMES_ZH[stroke],int(assigned_ok[i]),"、".join(NAMES_ZH[f] for f in np.flatnonzero(ok[i])),
          int(n_options[i]),*(STAGES[k] for k in base["stage"][i])]
    write_csv(out/"per_question.csv.gz",headers,(to_row(i) for i in ix))
    write_csv(out/"review_examples.csv",headers,(to_row(i) for r in DIAGNOSTIC_ROWS for i in np.flatnonzero(d["row"]==r)))
    # These files are inspection results. Separate output by split to keep exam poses out of training.
    for s,name in enumerate(SPLITS):
        row,f=np.where(ok&(d["split"]==s)[:,None])
        order=np.lexsort((f,d["row"][row]))
        row,f=row[order],f[order];prm=base["parameters"][row,f]
        atomic_npz(out/(name+"_verified.npz"),raw=d["row"][row],family=f.astype(np.int8),
            stream=d["stream"][row],waist=prm[:,:3],delta_q=prm[:,3:10],delta_dq=prm[:,10:],
            mesh_landing_xy=base["mesh_landing"][row,f],arrival_offset=d["question"][row,9],
            assigned=d["family"][row])
    diff=[]
    rng=np.random.default_rng(71237)
    masks=[(d["split"]==s)&(d["stream"]==b) for s,b in [(0,0),(0,1),(1,0),(1,1),(2,0)]]
    masks.append(contest&active)
    for mask in masks:
        choices=np.flatnonzero(mask)
        draw=rng.choice(choices,min(128,len(choices)),replace=False)
        group={"index":draw,"stage":base["stage"][draw],"parameters":base["parameters"][draw],
               "mesh_landing":base["mesh_landing"][draw]}
        diff.extend(job.compare_to_project(group))
    if not diff or not all(r["project_hit"] and r["project_legal"] for r in diff):
        raise AssertionError("A full-bank positive failed the independent original scorer")
    drift=max(r["landing_difference_m"] for r in diff)
    if drift>.025:raise AssertionError(f"Unexplained mesh-scorer landing difference of {drift} m")
    write_csv(out/"independent_mesh_replay.csv",list(diff[0]),(r.values() for r in diff))
    coverage_figure(d,ok,out/"coverage.png")
    receipt=dict(split_counts=groups,all_pairs_tested=int(ok.size),second_pass_pairs=pair_count,
        new_verified_in_second_pass=refit_count,verified_pair_count=int(ok.sum()),native_reference_checks=len(diff),
        largest_landing_difference_m=drift,solver_attempts=int(base["tries"].sum()),source_contract_sha256=digest(root/"manifest.json"),
        refinement_source_sha256=digest(__file__),
        new_rows_with_a_solution=int((any_ok&~base["baseline_any"]).sum()),
        output_sha256={p.name:digest(p) for p in sorted(out.iterdir()) if p.name.endswith((".csv",".gz",".npz",".png"))})
    summary_document(groups,receipt,d,base,out/"summary.md")
    receipt["output_sha256"]["summary.md"]=digest(out/"summary.md")
    tmp=out/"receipt.tmp";tmp.write_text(json.dumps(receipt,indent=2));os.replace(tmp,out/"receipt.json")
    print(json.dumps(groups,indent=1),flush=True)
    print("Matched original mesh/scoring checks",len(diff),"maximum XY disagreement",drift,"m",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["extra","refine","report"])
    p.add_argument("config",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--additional-seeds",type=Path);p.add_argument("--threads",type=int,default=22)
    p.add_argument("--chunk",type=int,default=2048);p.add_argument("--grade-batch",type=int,default=384)
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        job=Audit(args)
        start=append_original_rejections(job)
        if args.mode=="extra":
            root=args.output/"excluded_shards"; root.mkdir(exist_ok=True)
            for j in range(start,len(job.data["row"]),args.chunk):
                ids=np.arange(j,min(j+args.chunk,len(job.data["row"])));path=root/f"{j:07d}.npz"
                if not path.exists():atomic_npz(path,**job.shard(ids))
                else:
                    with np.load(path) as z:np.testing.assert_array_equal(z["index"],ids)
            print("All original FT48 rejections checked separately",len(job.data["row"])-start,flush=True)
            return
        base=grades_from_shards(args.output,job)
        if args.mode=="refine":
            refine(job,base);return
        base["baseline_any"]=(base["stage"]==PASS).any(axis=1)
        n,good=merge_refits(base,job);write_report(job,base,n,good)
if __name__=="__main__":
    main()
