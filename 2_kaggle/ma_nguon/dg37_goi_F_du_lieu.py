# DG37, goi F - rut san danh sach dua len Kaggle, chay tren may, khong can anh. Theo 1_du_lieu/KE_HOACH_GOI_F.md.
#   trang_thai (10 x so anh): 0 khong dung, 1 chi train 1, 2 chi train 2, 3 ca hai train, 4 test khong cham, 5/6/7 test duoc cham (T / X / doi chung) cua thi nghiem 3
#   cap: cap khac nhom ten co diem goi E tu 0,5, va mau ngau nhien cac cap diem thap hon;  mau: 6 nhom x 8 cap anh minh hoa, chi lay anh ngoai bo A
# Chay: python -B dg37_goi_F_du_lieu.py  ->  1_du_lieu/goi_f/goi_f.npz, tom_tat_goi_f.json, mau_anh.csv
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); HAT = 20261228; O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; L = O / "1_du_lieu"; RA = L / "goi_f"; RA.mkdir(exist_ok=True); PHU, SO_MAU = .35, 8
nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); n = len(nd); Z = np.load(L / "goi_cd" / "chia_cd.npz"); ch = pd.read_csv(L / "goi_cd" / "cham_cd.csv"); S = np.zeros((10, n), np.uint8)
for k in range(10):
    S[k, Z[f"{k:02d}__1"]] |= 1; S[k, Z[f"{k:02d}__2"]] |= 2; S[k, Z[f"{k:02d}__test"]] = 4; g = ch[ch.cap == k]; assert (S[k, g.vt] == 4).all(); S[k, g.vt] = g.muc.map({"T": 5, "X": 6, "khong": 7}).values
x = pd.read_csv(R / "goi_E" / "cap_da_so.csv.gz"); x = x[(x.b < n)]; ten, loai, nhan = nd.cum_ten.values, nd.loai.values, nd.nhan.values; a, b = x.a.values, x.b.values; d = np.where(x.phan_chung.values >= PHU, x.diem.values, 0.0); khac = ten[a] != ten[b]; r = np.random.default_rng([HAT, 1]); chon = [np.flatnonzero(khac & (d >= .5))]
for lo, hi, m in ((.3, .5, 5000), (-9, .3, 10000)):
    i = np.flatnonzero(khac & (d >= lo) & (d < hi) & (loai[a] == loai[b])); chon.append(np.sort(r.choice(i, m, replace=False)))
i = np.concatenate(chon); c = pd.DataFrame({"a": a[i], "b": b[i], "d": np.rint(d[i] * 10000).astype(int)}).drop_duplicates(["a", "b"]).sort_values(["a", "b"]).reset_index(drop=True); assert (c.a < c.b).all()

# ---------- cap anh minh hoa: rut theo hat giong co dinh, truoc khi ai xem anh ----------
ngoai = ~nd.cac_bo.str.contains("sriramr").values; w = pd.DataFrame({"a": a, "b": b, "d": d, "bam": (x.co.values & 4) > 0, "khac": khac, "cl": loai[a] == loai[b], "cn": nhan[a] == nhan[b]})[ngoai[a] & ngoai[b]]; tep = nd.tep.str.split("/").str[-1]; U = {}
g = nd[ngoai].assign(i=np.flatnonzero(ngoai)); v = [(p.i.values[s], p.i.values[t]) for _, p in g.groupby("cum_ten") if len(p) > 1 for s in range(len(p)) for t in range(s + 1, len(p))]; U["1_cung_anh_goc"] = pd.DataFrame(v, columns=["a", "b"])
U["2_ma_bam_va_may_do"] = w[w.khac & w.cl & w.bam & (w.d >= .92)]; U["3_ma_bam_bo_sot"] = w[w.khac & w.cl & ~w.bam & (w.d >= .92)]
t = pd.to_datetime(tep.str.extract(r"IMG_(\d{8}_\d{6})")[0], format="%Y%m%d_%H%M%S", errors="coerce"); q = nd.assign(i=np.arange(n), t=t)[ngoai & t.notna().values].sort_values(["loai", "nhan", "t", "sha256"]); y = q[["i", "loai", "nhan", "t", "cum_ten"]].reset_index(drop=True); z = y.shift(-1); m = (y.loai == z.loai) & (y.nhan == z.nhan) & (y.cum_ten != z.cum_ten) & ((z.t - y.t).dt.total_seconds().between(1, 10))
p = pd.DataFrame({"a": np.minimum(y.i[m], z.i[m]).astype(int), "b": np.maximum(y.i[m], z.i[m]).astype(int)}); diem = pd.Series(w.d.values, index=pd.MultiIndex.from_arrays([w.a, w.b])); p["d"] = diem.reindex(pd.MultiIndex.from_arrays([p.a, p.b])).values; U["4_chup_lien_nhau"] = p[~(p.d >= .5)]
U["5_ma_bam_noi_nham"] = w[w.bam & ~w.cl & (w.d < .3)]; U["6_nghi_ngo"] = w[w.khac & w.cl & (w.d >= .5) & (w.d < .8)]; M = []
for j, (k, u) in enumerate(U.items()):
    u = u.sort_values(["a", "b"]).iloc[np.random.default_rng([HAT, 2, j]).permutation(len(u))]; da = set(); so = 0
    for s, e in zip(u.a.values, u.b.values):
        if so < SO_MAU and ten[s] not in da and ten[e] not in da and nd.cum[s] not in da and nd.cum[e] not in da:
            da |= {ten[s], ten[e], nd.cum[s], nd.cum[e]}; so += 1; M.append((k, so, int(s), int(e)))
    print(k, "ứng viên", len(u), "| rút", so); assert so == SO_MAU
M = pd.DataFrame(M, columns=["nhom", "stt", "a", "b"]); assert ngoai[M.a].all() and ngoai[M.b].all(); D = {"trang_thai": S, "a": c.a.values.astype(np.uint16), "b": c.b.values.astype(np.uint16), "d": c.d.values.astype(np.uint16), "mau_a": M.a.values.astype(np.uint16), "mau_b": M.b.values.astype(np.uint16), "mau_nhom": np.array([int(v[0]) for v in M.nhom], np.uint8)}
h = hashlib.sha256("".join(nd.sha256).encode()); [h.update(k.encode() + D[k].tobytes()) for k in sorted(D)]; ma = h.hexdigest()[:16]; np.savez_compressed(RA / "goi_f.npz", **D)
o = lambda i, k: nd[k].values[i]; M.assign(bo_a=o(M.a, "bo"), tep_a=o(M.a, "tep"), sha256_a=o(M.a, "sha256"), bo_b=o(M.b, "bo"), tep_b=o(M.b, "tep"), sha256_b=o(M.b, "sha256")).to_csv(RA / "mau_anh.csv", index=False)
(RA / "tom_tat_goi_f.json").write_text(json.dumps({"ma_goi_f": ma, "ma_danh_sach_anh": hashlib.sha256("".join(nd.sha256).encode()).hexdigest(), "so_cap": len(c), "cap_theo_diem": {"tu_0.8": int((c.d >= 8000).sum()), "0.5_den_0.8": int(((c.d >= 5000) & (c.d < 8000)).sum()), "0.3_den_0.5": int(((c.d >= 3000) & (c.d < 5000)).sum()), "duoi_0.3": int((c.d < 3000).sum())}, "ung_vien_mau": {k: len(u) for k, u in U.items()}}, ensure_ascii=False, indent=1), encoding="utf-8"); print(ma, len(c), "cặp"); print((RA / "tom_tat_goi_f.json").read_text(encoding="utf-8"))
