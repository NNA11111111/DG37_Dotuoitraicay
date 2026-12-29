# DG37 - lap danh sach anh cho trang xem nhan (goi y cua mentor 29/12/2026). Khong huan luyen.
# 83 anh ma ca bon mo hinh 24 lop deu doan sai khi khong co anh ho hang trong tap hoc, tron voi 40 anh doi chung cung co cau nhan ma ca bon doan dung.
# Chay: python -B chon_xem_nhan.py  ->  1_du_lieu/xem_nhan_danh_sach.csv (khong co nhan, dua vao notebook 11) va 1_du_lieu/xem_nhan_khoa.csv (dung mo truoc khi xem xong)
import csv, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R, L = O / "3_ket_qua", O / "1_du_lieu"; HAT, SO_DC = 20261229, 40


def nap():
    """Bang 12.538 luot cham anh lien quan va anh doi chung cua thi nghiem 2, kem du doan cua bon mo hinh: _co = da hoc anh ho hang, _kh = chua."""
    nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); Z = np.load(L / "goi_cd" / "chia_cd.npz"); ch = pd.read_csv(L / "goi_cd" / "cham_cd.csv"); loai = sorted(nd.loai.unique()); assert len(loai) == 12
    y = 2 * nd.loai.map({t: i for i, t in enumerate(loai)}).to_numpy(int) + (nd.nhan == "Rotten").to_numpy(int); T = []
    M = dict(r18="goi_cd/cap{k:02d}__r18_24_tc__train{t}", cnx="goi_cd/cap{k:02d}__cnx_24_tc__train{t}", mbv2="goi_G/G3__{k:02d}__mbv2_24_tc__train{t}", r18b="goi_G/G4__{k:02d}__r18_24_tc__train{t}")
    for k in range(10):
        te = Z[f"{k:02d}__test"].astype(int); g = ch[ch.cap == k]; j = pd.Series(np.arange(len(te)), te)[g.vt].to_numpy(); X = (g.muc == "X").to_numpy(); d = dict(cap=k, vt=g.vt.to_numpy(), muc=g.muc.to_numpy(), w=np.where(g.muc == "khong", 1., g.trong_so), y=y[g.vt])
        for m, p in M.items():
            a, b = (np.load(R / p.format(k=k, t=t) / "du_doan.npz")["doan"].astype(int)[j] for t in (1, 2)); d |= {m + "_1": a, m + "_2": b, m + "_kh": np.where(X, a, b), m + "_co": np.where(X, b, a)}
        T.append(pd.DataFrame(d))
    return nd, Z["cum"], loai, y, pd.concat(T, ignore_index=True), list(M)


if __name__ == "__main__":
    nd, cum, loai, y, D, M = nap(); q = D[D.muc != "khong"]; kh = q[[m + "_kh" for m in M]].to_numpy(); s = (kh != q.y.to_numpy()[:, None]); sai = np.unique(q.vt[s.all(1)]); assert (int(s.all(1).sum()), len(sai)) == (94, 83)
    dung = np.setdiff1d(np.unique(q.vt[~s.any(1)]), np.unique(q.vt[s.any(1)])); dung = dung[~np.isin(cum[dung], cum[sai])]; rng = np.random.default_rng(HAT)   # doi chung: khong lan nao bi mo hinh nao doan sai, khac cum voi 83 anh
    ty = np.bincount(y[sai], minlength=24) * SO_DC / len(sai); n = np.floor(ty).astype(int); n[np.argsort(-(ty - n), kind="stable")[:SO_DC - n.sum()]] += 1; dc = np.concatenate([rng.choice(dung[y[dung] == c], n[c], replace=False) for c in range(24) if n[c]]); assert len(dc) == SO_DC and len(np.unique(cum[dc])) == SO_DC
    v = np.r_[sai, dc]; v = v[rng.permutation(len(v))]; ma = [f"N{i + 1:03d}" for i in range(len(v))]; T = nd.loc[v]
    pd.DataFrame(dict(ma=ma, sha256=T.sha256.values, bo=T.bo.values, tep=T.tep.values)).to_csv(L / "xem_nhan_danh_sach.csv", index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(dict(ma=ma, vt=v, nhom=np.where(np.isin(v, sai), "luon_sai", "doi_chung"), loai=T.loai.values, nhan=T.nhan.values)).to_csv(L / "xem_nhan_khoa.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(len(v), "anh:", len(sai), "luon sai,", len(dc), "doi chung | ma danh sach", hashlib.sha256((L / "xem_nhan_danh_sach.csv").read_bytes()).hexdigest()[:16], "| theo bo", T.bo.value_counts().to_dict())
