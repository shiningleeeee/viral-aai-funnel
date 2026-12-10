"""
True biophysical interface energy proxy + glycan-sequon clash + TAP-style developability audit
across ALL GRAND_52 complexes (C1_24 + NEW_28, 26 unique antibodies, 6 viral targets).
Zero GPU required — uses BioPython Shrake-Rupley SASA + exact atom distances.
"""
import json, re, sys, time
from pathlib import Path
import gemmi
import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from features import annotate_cdr_approx

KD_HYDRO = {
    "I":4.5,"V":4.2,"L":3.8,"F":2.8,"C":2.5,"M":1.9,"A":1.8,"G":-0.4,"T":-0.7,
    "S":-0.8,"W":-0.9,"Y":-1.3,"P":-1.6,"H":-3.2,"E":-3.5,"Q":-3.5,"D":-3.5,
    "N":-3.5,"K":-3.9,"R":-4.5,
}
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}


def compute_dsasa(cif_path: Path):
    """Exact Shrake-Rupley buried surface area: total, apolar (C/S), and polar (N/O)."""
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure("x", str(cif_path))
    mod = st[0]
    sr = ShrakeRupley(n_points=60)  # fast & accurate (~0.15s per complex)

    def sum_sasa(entity):
        tot, apo, pol = 0.0, 0.0, 0.0
        for a in entity.get_atoms():
            el = (a.element or a.get_name()[0]).upper()
            if el == "H": continue
            s = float(getattr(a, "sasa", 0.0))
            tot += s
            if el in ("C", "S"): apo += s
            elif el in ("N", "O"): pol += s
        return tot, apo, pol

    sr.compute(mod, level="A")
    ct, ca, cp = sum_sasa(mod)

    # Separate Ab (A, B) vs Ag (rest)
    ab_ids = [c.id for c in mod if c.id in ("A", "B")]
    ag_ids = [c.id for c in mod if c.id not in ("A", "B")]
    # Detach Ag to compute isolated Ab SASA
    detached_ag = [mod[cid] for cid in ag_ids]
    for cid in ag_ids: mod.detach_child(cid)
    sr.compute(mod, level="A")
    abt, aba, abp = sum_sasa(mod)
    # Swap to isolated Ag SASA
    detached_ab = [mod[cid] for cid in ab_ids]
    for cid in ab_ids: mod.detach_child(cid)
    for ch in detached_ag: mod.add(ch)
    sr.compute(mod, level="A")
    agt, aga, agp = sum_sasa(mod)

    return round((abt + agt - ct) * 0.5, 1), round((aba + aga - ca) * 0.5, 1), round((abp + agp - cp) * 0.5, 1)


def compute_contacts_and_glycan(cif_path: Path):
    """Salt bridges (<=4.0A), heavy-atom clashes (<2.6A), N-X-S/T glycan-sequon contacts (<=6.0A of Asn ND2/CG)."""
    m = gemmi.read_structure(str(cif_path))[0]
    ab_all, ab_pos, ab_neg = [], [], []
    for cid in ("A", "B"):
        ch = m.find_chain(cid)
        if not ch: continue
        for r in ch.get_polymer():
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                p = [a.pos.x, a.pos.y, a.pos.z]
                ab_all.append(p)
                if rn == "LYS" and a.name == "NZ": ab_pos.append(p)
                elif rn == "ARG" and a.name in ("NH1","NH2","NE"): ab_pos.append(p)
                elif rn == "ASP" and a.name in ("OD1","OD2"): ab_neg.append(p)
                elif rn == "GLU" and a.name in ("OE1","OE2"): ab_neg.append(p)
    ab_arr = np.array(ab_all, np.float32)

    ag_all, ag_pos, ag_neg, gly_pts = [], [], [], []
    for ch in m:
        if ch.name in ("A", "B"): continue
        rs = [r for r in ch.get_polymer() if r.name.upper() in AA3]
        seq = "".join(AA3[r.name.upper()] for r in rs)
        seq_pos = {mt.start() for mt in re.finditer(r"N(?=[^P][ST])", seq)}
        for i, r in enumerate(rs):
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                p = [a.pos.x, a.pos.y, a.pos.z]
                ag_all.append(p)
                if rn == "LYS" and a.name == "NZ": ag_pos.append(p)
                elif rn == "ARG" and a.name in ("NH1","NH2","NE"): ag_pos.append(p)
                elif rn == "ASP" and a.name in ("OD1","OD2"): ag_neg.append(p)
                elif rn == "GLU" and a.name in ("OE1","OE2"): ag_neg.append(p)
                if i in seq_pos and a.name in ("ND2", "OD1", "CG"):
                    gly_pts.append((f"{ch.name}:{i+1}", p))
    ag_arr = np.array(ag_all, np.float32)

    # Bounding-box filter for clashes (<2.6A)
    lo, hi = ab_arr.min(0) - 3.0, ab_arr.max(0) + 3.0
    near_m = np.all((ag_arr >= lo) & (ag_arr <= hi), axis=1)
    clashes = 0
    if near_m.any():
        d2 = ((ab_arr[:, None, :] - ag_arr[near_m][None, :, :]) ** 2).sum(-1)
        clashes = int((d2 < 2.6**2).sum())

    sb = 0
    for pa, pb in ((ab_pos, ag_neg), (ab_neg, ag_pos)):
        if pa and pb:
            d2s = ((np.array(pa, np.float32)[:, None, :] - np.array(pb, np.float32)[None, :, :]) ** 2).sum(-1)
            sb += int((d2s <= 16.0).sum())

    gly_hit_5, gly_hit_8 = set(), set()
    for tag, gp in gly_pts:
        d = float(np.sqrt(((ab_arr - np.array(gp, np.float32)) ** 2).sum(-1).min()))
        if d <= 5.5: gly_hit_5.add(tag)
        if d <= 8.5: gly_hit_8.add(tag)
    return clashes, sb, len(gly_hit_5), len(gly_hit_8)


def tap_features(vh: str, vl: str):
    """TAP-inspired antibody sequence developability & stickiness proxy."""
    ch = annotate_cdr_approx(vh, True)
    cl = annotate_cdr_approx(vl, False)
    cdr_h = "".join(vh[i] for i in range(len(vh)) if ch[i].sum() > 0)
    cdr_l = "".join(vl[i] for i in range(len(vl)) if cl[i].sum() > 0)
    h3 = "".join(vh[i] for i in range(len(vh)) if ch[i, 2] > 0)
    cdr_all = cdr_h + cdr_l
    q_h = sum(c in "KR" for c in cdr_h) + 0.1*sum(c=="H" for c in cdr_h) - sum(c in "DE" for c in cdr_h)
    q_l = sum(c in "KR" for c in cdr_l) + 0.1*sum(c=="H" for c in cdr_l) - sum(c in "DE" for c in cdr_l)
    # 5-mer max hydrophobic patch inside CDRs
    h_vals = [KD_HYDRO.get(c, 0.0) for c in cdr_all]
    psh_max = max((sum(h_vals[i:i+5])/5.0 for i in range(max(1, len(h_vals)-4))), default=0.0)
    return {
        "cdr_tot_len": len(cdr_all),
        "h3_len": len(h3),
        "cdr_hydro_mean": round(float(np.mean(h_vals)) if h_vals else 0.0, 3),
        "cdr_hydro_patch5": round(float(psh_max), 3),
        "cdr_pos_chg": sum(c in "KR" for c in cdr_all),
        "cdr_neg_chg": sum(c in "DE" for c in cdr_all),
        "cdr_net_chg": round(q_h + q_l, 2),
        "sfvcsp": round(q_h * q_l, 2),  # Fv charge symmetry parameter
        "cdr_arom": sum(c in "YWF" for c in cdr_all),
        "h3_arom": sum(c in "YWF" for c in h3),
    }


def main():
    t0 = time.time()
    g52 = pd.read_csv("results/boltz2_grand52.csv")
    c1_m = pd.read_csv("results/boltz2_c1_with_gfp_decoy.csv")
    c1_m["job_id"] = c1_m["panel"] + "__" + c1_m["ab_name"]
    c1_jmap = c1_m.set_index(["panel", "ab_key"])["job_id"].to_dict()
    c3c_m = pd.read_csv("results/boltz2_c3c_new28.csv")
    c3c_jmap = c3c_m.set_index(["panel", "ab_key"])["job_id"].to_dict()

    c1_root = Path("boltz_bench/out/boltz_results_yamls/predictions")
    c3c_root = Path("boltz_c3c_expand/out/boltz_results_yamls/predictions")

    # Best model indices
    phys_old = pd.read_csv("results/boltz_3d_physics_audit.csv")
    c1_bm = phys_old[phys_old["run"]=="C1"].set_index("job_id")["best_m"].to_dict()
    c3c_bm = c3c_m.set_index("job_id")["best_m"].to_dict()

    rows = []
    for r in g52.itertuples():
        if r.cohort == "C1_24":
            jid = c1_jmap[(r.panel, r.ab_key)]
            bm = int(c1_bm[jid])
            cif = c1_root / jid / f"{jid}_model_{bm}.cif"
        else:
            jid = c3c_jmap[(r.panel, r.ab_key)]
            bm = int(c3c_bm[jid])
            cif = c3c_root / jid / f"{jid}_model_{bm}.cif"
        ds_tot, ds_apo, ds_pol = compute_dsasa(cif)
        clashes, sb, gh5, gh8 = compute_contacts_and_glycan(cif)
        # Read VH/VL straight from cif for TAP
        m = gemmi.read_structure(str(cif))[0]
        vh = "".join(AA3.get(res.name.upper(),"X") for res in m["A"].get_polymer())
        vl = "".join(AA3.get(res.name.upper(),"X") for res in m["B"].get_polymer())
        tf = tap_features(vh, vl)
        rows.append({
            "cohort": r.cohort, "panel": r.panel, "ab_key": r.ab_key, "job_id": jid,
            "cutoff_status": r.cutoff_status, "label": r.label,
            "iptm_best": r.iptm_best, "iptm_mean": r.iptm_mean,
            "min_pae_best": r.min_pae_best, "gfp_iptm_best": r.gfp_iptm_best,
            "dsasa_tot": ds_tot, "dsasa_apolar": ds_apo, "dsasa_polar": ds_pol,
            "apolar_frac": round(ds_apo / max(1.0, ds_tot), 3),
            "clashes_26A": clashes, "salt_bridges": sb,
            "gly_hit_55A": gh5, "gly_hit_85A": gh8,
            **tf,
        })
    df = pd.DataFrame(rows)
    df.to_csv("results/grand52_dsasa_tap_glycan.csv", index=False)

    print(f"=== GRAND_52 (n={len(df)}) BIOPHYSICAL FEATURE AUROC (in {time.time()-t0:.1f}s) ===")
    for fn, sgn in [
        ("iptm_best", 1), ("iptm_mean", 1), ("min_pae_best", -1),
        ("dsasa_tot", 1), ("dsasa_apolar", 1), ("dsasa_polar", 1), ("apolar_frac", 1),
        ("clashes_26A", -1), ("salt_bridges", 1), ("salt_bridges", -1),
        ("gly_hit_55A", -1), ("gly_hit_85A", -1),
    ]:
        a_all = roc_auc_score(df["label"], sgn*df[fn])
        c1s = df[df["cohort"]=="C1_24"]; nws = df[df["cohort"]=="NEW_28"]
        print(f"  {'-' if sgn<0 else '+'}{fn:15s}: GRAND52={a_all:.4f} | C1_24={roc_auc_score(c1s['label'],sgn*c1s[fn]):.4f} | NEW_28={roc_auc_score(nws['label'],sgn*nws[fn]):.4f}")

    print("\n=== GLYCAN-SEQUON (N-X-S/T) COLLISION RATE BY GLYCOPROTEIN PANEL ===")
    for pnl, g in df.groupby("panel", sort=False):
        if "EBNA1" in pnl: continue
        gp, gn = g[g["label"]==1], g[g["label"]==0]
        print(f"  {pnl:15s}: POS <=5.5A={(gp['gly_hit_55A']>0).mean()*100:5.1f}% (mean {gp['gly_hit_55A'].mean():.2f}) | NEG <=5.5A={(gn['gly_hit_55A']>0).mean()*100:5.1f}% (mean {gn['gly_hit_55A'].mean():.2f}) | <=8.5A pos={gp['gly_hit_85A'].mean():.2f} neg={gn['gly_hit_85A'].mean():.2f}")

    print("\n=== CAN ANTIBODY-INTRINSIC TAP FEATURES PREDICT BOLTZ-2 GFP STICKINESS (n=26 unique Abs)? ===")
    uab = df.drop_duplicates("ab_key")
    tcols = ["cdr_tot_len","h3_len","cdr_hydro_mean","cdr_hydro_patch5","cdr_pos_chg","cdr_neg_chg","cdr_net_chg","sfvcsp","cdr_arom","h3_arom"]
    for tc in tcols:
        rp = float(uab[[tc,"gfp_iptm_best"]].corr().iloc[0,1])
        rs = float(uab[[tc,"gfp_iptm_best"]].corr(method="spearman").iloc[0,1])
        print(f"  {tc:18s}: Pearson r={rp:+.3f} | Spearman rho={rs:+.3f}")

if __name__ == "__main__":
    main()
