#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练集脏数据审计 —— 回答"官方是否掺了脏数据 / 我们的分差是否来自未清洗"。

审计维度
  A. 标签层：类别分布、多标签共现、No Finding 互斥性、每图标签数
  B. Study 一致性：同 Study 多图的标签是否完全一致（复制是否有错位）
  C. Patient 一致性：同 Subject 跨 Study 的标签矛盾率
  D. 文件层：字节级完全重复（MD5）、文件名/目录与 csv 的三元组对账
  E. 图像层：全黑/全白/极低对比度、极端长宽比、尺寸极值、EXIF 异常
  F. 分布漂移：train/valid/test 的 ViewPosition / PatientOrientation / 尺寸分布
  G. 感知重复：pHash 近重复（跨 Study 疑似同一片重复上传）

输出：runs/audit/ 下若干 csv + 控制台摘要
"""
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cxr_first"
OUT = ROOT / "runs" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 10
NO_FINDING = 10


def load(split):
    df = pd.read_csv(RAW / f"{split}.csv", dtype=str)
    for c in ("Rows", "Columns"):
        df[c] = df[c].astype(int)
    has_label = "Predict_class" in df.columns and df["Predict_class"].notna().any()
    if has_label:
        df["labels"] = df["Predict_class"].apply(
            lambda s: sorted({int(x) for x in str(s).replace(" ", "").split(";") if x})
        )
    else:
        df["labels"] = [[] for _ in range(len(df))]
    return df


def sec(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


# ---------------------------------------------------------------- A 标签层
def audit_labels(df, name):
    sec(f"[A] 标签层 · {name}")
    n = len(df)
    has = df[df["labels"].apply(len) > 0]
    print(f"图像行数 {n} ｜ 有标签 {len(has)} ｜ 空标签 {n - len(has)}")

    cnt = Counter()
    for ls in df["labels"]:
        for c in ls:
            cnt[c] += 1
    rows = []
    for c in range(1, NUM_CLASSES + 1):
        rows.append({"class": c, "pos": cnt[c], "rate": cnt[c] / max(len(has), 1)})
    t = pd.DataFrame(rows)
    print("\n类别正例率（分母=有标签图像）:")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 标签数量分布
    kdist = Counter(len(ls) for ls in df["labels"])
    print("\n每图标签数分布:", dict(sorted(kdist.items())))

    # No Finding 互斥
    both = sum(1 for ls in df["labels"] if NO_FINDING in ls and len(set(ls) - {NO_FINDING}) > 0)
    print(f"\nNo Finding 与其他类共现: {both} 次  (应为 0)")
    print(f"No Finding 单独存在: {sum(1 for ls in df['labels'] if ls == [NO_FINDING])}")
    print(f"疑似异常空标签(既非正常也无病变): {n - len(has)}")

    # 非法 id
    bad = [c for c in cnt if c < 1 or c > NUM_CLASSES]
    print(f"越界类别 id: {bad if bad else '无'}")
    return t


# ------------------------------------------------------- B Study 一致性
def audit_study(df, name):
    sec(f"[B] Study 级一致性 · {name}")
    g = df.groupby("Study_id")
    multi = g.size()
    print(f"Study 数 {len(multi)} ｜ 单图 Study {(multi == 1).sum()} ｜ 多图 Study {(multi > 1).sum()}")
    print(f"图像/Study 分布: {dict(sorted(Counter(multi.values).items()))}")

    # 同 Study 内标签是否一致
    inconsistent = []
    for sid, sub in g:
        sets = {tuple(ls) for ls in sub["labels"]}
        if len(sets) > 1:
            inconsistent.append((sid, len(sub), sorted(sets)))
    print(f"\n同 Study 内标签不一致的 Study: {len(inconsistent)} / {len(multi)} "
          f"({len(inconsistent)/len(multi)*100:.2f}%)")
    if inconsistent[:5]:
        for x in inconsistent[:5]:
            print("   例:", x)

    # 同 Study 内 ViewPosition / 尺寸是否一致
    vp_bad = 0
    for sid, sub in g:
        if sub["ViewPosition"].nunique() > 1:
            vp_bad += 1
    print(f"同 Study 内 ViewPosition 不一致: {vp_bad}")

    return inconsistent


# ----------------------------------------------------- C Patient 一致性
def audit_patient(df, name):
    sec(f"[C] Patient 级一致性 · {name}")
    g = df.groupby("Subject_id")
    print(f"Subject 数 {len(g)} ｜ 平均 Study/Subject {df.groupby('Subject_id')['Study_id'].nunique().mean():.2f}")

    # 同病人跨 Study 的"正常/异常"是否矛盾
    contra = []
    for pid, sub in g:
        per_study = sub.groupby("Study_id")["labels"].first()
        if len(per_study) < 2:
            continue
        nf = [(NO_FINDING in ls) for ls in per_study]
        if len(set(nf)) > 1:
            contra.append(pid)
    print(f"同病人多个 Study 之间「有正常 vs 有异常」矛盾: {len(contra)} / {len(g)} "
          f"({len(contra)/len(g)*100:.2f}%)")


# --------------------------------------------------------- D 文件层对账
def audit_files(df, split):
    sec(f"[D] 文件层 · {split}")
    base = RAW / split
    miss = []
    for r in df.itertuples():
        p = base / r.Subject_id / r.Study_id / f"{r.Dicom_id}.jpg"
        if not p.exists():
            miss.append(str(p))
    print(f"csv 中引用但文件缺失: {len(miss)}")
    if miss[:5]:
        for m in miss[:5]:
            print("   ", m)

    # 磁盘上有但 csv 没登记
    on_disk = set()
    for p in base.rglob("*.jpg"):
        on_disk.add(p.stem)
    csv_ids = set(df["Dicom_id"])
    print(f"磁盘文件 {len(on_disk)} ｜ csv 记录 {len(csv_ids)} ｜ 盘上多余 {len(on_disk - csv_ids)} "
          f"｜ 盘上缺失 {len(csv_ids - on_disk)}")

    # 目录归属校验：文件实际所在 study 目录 vs csv 的 Study_id
    wrong = []
    for p in base.rglob("*.jpg"):
        sid = p.parent.name
        row = df[df["Dicom_id"] == p.stem]
        if len(row) and row.iloc[0]["Study_id"] != sid:
            wrong.append((p.stem, sid, row.iloc[0]["Study_id"]))
    print(f"目录与 csv 的 Study_id 不符: {len(wrong)}")
    if wrong[:5]:
        for w in wrong[:5]:
            print("   ", w)
    return miss, wrong


def audit_md5(df, split):
    sec(f"[D2] 字节级重复 · {split}")
    base = RAW / split
    h2id = defaultdict(list)
    for p in base.rglob("*.jpg"):
        d = hashlib.md5(p.read_bytes()).hexdigest()
        h2id[d].append(p.stem)
    dup = {k: v for k, v in h2id.items() if len(v) > 1}
    print(f"文件总数 {len(h2id) | 0 if False else sum(len(v) for v in h2id.values())} ｜ "
          f"唯一内容 {len(h2id)} ｜ 重复组 {len(dup)} ｜ 涉及文件 {sum(len(v) for v in dup.values())}")
    if dup:
        rows = []
        m = df.set_index("Dicom_id")
        for k, ids in list(dup.items())[:200]:
            studies = [m.loc[i, "Study_id"] if i in m.index else "?" for i in ids]
            rows.append({"md5": k, "n": len(ids), "ids": ";".join(ids),
                         "studies": ";".join(studies),
                         "same_study": len(set(studies)) == 1})
        pd.DataFrame(rows).to_csv(OUT / f"dup_{split}.csv", index=False)
        print(f"   → 明细写入 runs/audit/dup_{split}.csv（前 200 组）")
        # 跨 Study 重复 = 疑似重复上传
        cross = [r for r in rows if not r["same_study"]]
        print(f"   跨 Study 的完全重复: {len(cross)} 组")
    return dup


# ----------------------------------------------------------- E 图像质量
def audit_image_quality(df, split, sample=None):
    sec(f"[E] 图像质量 · {split}")
    import cv2
    sys.path.insert(0, str(ROOT / "code"))
    from xray_io import read_image  # cv2.imread 读不了中文路径
    cv2.setNumThreads(0)
    base = RAW / split
    recs = []
    it = df.itertuples()
    for i, r in enumerate(it):
        p = base / r.Subject_id / r.Study_id / f"{r.Dicom_id}.jpg"
        if not p.exists():
            continue
        img = read_image(p)
        if img is None:
            recs.append({"Dicom_id": r.Dicom_id, "err": "decode_fail"})
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = img.shape
        small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        recs.append({
            "Dicom_id": r.Dicom_id,
            "h": h, "w": w, "ar": round(w / h, 3),
            "mean": float(small.mean()), "std": float(small.std()),
            "p1": float(np.percentile(small, 1)), "p99": float(np.percentile(small, 99)),
            "dark_frac": float((small < 10).mean()),
            "sat_frac": float((small > 245).mean()),
            "err": "",
        })
    q = pd.DataFrame(recs)
    q.to_csv(OUT / f"quality_{split}.csv", index=False)
    print(f"检查 {len(q)} 张")

    bad_decode = q[q["err"] != ""] if "err" in q else q.iloc[0:0]
    print(f"解码失败: {len(bad_decode)}")

    def flag(mask, label):
        n = int(mask.sum())
        print(f"  {label:<28} {n:>6} ({n/len(q)*100:.2f}%)")
        return q[mask]["Dicom_id"].tolist()

    print("异常标记:")
    blk = flag(q["std"] < 3, "极低对比度 std<3")
    flag(q["std"] < 10, "低对比度 std<10")
    flag(q["dark_frac"] > 0.95, ">95% 像素近全黑")
    flag(q["sat_frac"] > 0.30, ">30% 像素过曝")
    flag(q["mean"] < 20, "整体过暗 mean<20")
    flag(q["mean"] > 235, "整体过亮 mean>235")
    flag((q["ar"] > 2.0) | (q["ar"] < 0.5), "极端长宽比(>2 或 <0.5)")
    flag(q["h"] < 800, "短边过小 h<800")

    print(f"\n尺寸: h {q.h.min()}–{q.h.max()} (中位 {q.h.median():.0f}) ｜ "
          f"w {q.w.min()}–{q.w.max()} (中位 {q.w.median():.0f}) ｜ "
          f"长宽比 {q.ar.min():.2f}–{q.ar.max():.2f} (中位 {q.ar.median():.2f})")
    print(f"mean 分布: {q['mean'].min():.1f}–{q['mean'].max():.1f} (中位 {q['mean'].median():.1f})")
    return q, blk


# ----------------------------------------------------------- F 分布漂移
def audit_drift(dtr, dva, dte):
    sec("[F] 分布漂移 train / valid / test")
    for col in ("ViewPosition", "PatientOrientation"):
        print(f"\n--- {col}")
        allv = sorted({str(x) for x in (set(dtr[col]) | set(dva[col]) | set(dte[col]))})
        for d in (dtr, dva, dte):
            d[col] = d[col].astype(str)
        print(f"{'值':<12}{'train':>10}{'valid':>10}{'test':>10}")
        for v in allv:
            a = (dtr[col] == v).mean()
            b = (dva[col] == v).mean()
            c = (dte[col] == v).mean()
            print(f"{str(v):<12}{a:>10.4f}{b:>10.4f}{c:>10.4f}")

    print("\n--- 图像尺寸（Rows/Columns 由 csv 给出）")
    for nm, d in (("train", dtr), ("valid", dva), ("test", dte)):
        print(f"{nm:<7} Rows {d.Rows.min():>5}–{d.Rows.max():>5} 中位 {d.Rows.median():>6.0f} ｜ "
              f"Cols {d.Columns.min():>5}–{d.Columns.max():>5} 中位 {d.Columns.median():>6.0f} ｜ "
              f"长宽比中位 {(d.Columns/d.Rows).median():.3f}")

    print("\n--- ID 段是否可区分（划分方式线索）")
    for nm, d in (("train", dtr), ("valid", dva), ("test", dte)):
        sid = d.Study_id.str.replace("study_", "").astype(int)
        pid = d.Subject_id.str.replace("subject_", "").astype(int)
        print(f"{nm:<7} subject {pid.min()}–{pid.max()} ｜ study {sid.min()}–{sid.max()}")

    # 跨集 Subject 泄漏
    print("\n--- Subject 跨集重叠（应为 0）")
    s_tr, s_va, s_te = set(dtr.Subject_id), set(dva.Subject_id), set(dte.Subject_id)
    print(f"train∩valid {len(s_tr & s_va)} ｜ train∩test {len(s_tr & s_te)} ｜ valid∩test {len(s_va & s_te)}")
    # Dicom_id 重叠
    d_tr, d_va, d_te = set(dtr.Dicom_id), set(dva.Dicom_id), set(dte.Dicom_id)
    print(f"Dicom_id: train∩test {len(d_tr & d_te)} ｜ valid∩test {len(d_va & d_te)} ｜ train∩valid {len(d_tr & d_va)}")


def main():
    dtr, dva, dte = load("train"), load("valid"), load("test")
    print(f"载入: train {len(dtr)} 图 / valid {len(dva)} / test {len(dte)}")

    audit_labels(dtr, "train")
    audit_labels(dva, "valid")
    audit_study(dtr, "train")
    audit_study(dva, "valid")
    audit_patient(dtr, "train")
    audit_files(dtr, "train")
    audit_files(dva, "valid")
    audit_drift(dtr, dva, dte)

    if "--img" in sys.argv:
        audit_image_quality(dtr, "train")
        audit_image_quality(dva, "valid")
    if "--md5" in sys.argv:
        audit_md5(dtr, "train")
        audit_md5(dva, "valid")


if __name__ == "__main__":
    main()
