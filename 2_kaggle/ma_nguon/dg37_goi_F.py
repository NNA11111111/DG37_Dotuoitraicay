# DG37, goi F - kiem lien ket anh trung bang SSCD (Pizzi et al., CVPR 2022), mo hinh sscd_disc_mixup cua tac gia, khong huan luyen lai. Ke hoach da khoa: 1_du_lieu/KE_HOACH_GOI_F.md.
# Notebook dg37-8-kiem-sscd goi tep nay theo tung buoc: anh -> nhung (moi GPU mot nua) -> so -> mau. Moi buoc la mot tien trinh rieng.
# Do giong cua hai anh = cosin lon nhat trong 24 huong (12 goc x lat guong), tinh ca hai chieu. Luu dang so nguyen: 10000 x cosin.
import argparse, hashlib, io, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_do_trung as dt

HAT = 20261228
CANH = int(os.environ.get("DG37_CANH", 320)); SO_GOC = int(os.environ.get("DG37_SO_GOC", 12)); LO = int(os.environ.get("DG37_LO", 8)); LUONG = int(os.environ.get("DG37_LUONG", os.cpu_count() or 2))      # bien moi truong chi de thu tren may
SO_TU_TAO, SO_AM, LUU_TU, LUU_NHIEU_NHAT = 3000, 10000, 7000, 2_500_000          # luu moi cap khac nhom ten co do giong tu 0,70
HUONG = [(360.0 / SO_GOC * i, l) for l in (0, 1) for i in range(SO_GOC)]          # huong 0 = anh thang, khong lat
ma_tep = lambda p: hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def bo_abc(nd):
    return np.where(nd.cac_bo.str.contains("sriramr"), "A", np.where(nd.cac_bo.str.contains("swoyam"), "B", "C"))


def anh_tu_tao(nd):
    """Dung 3.000 anh bo B va C ma goi E da tu bien dang: cung cach rut, cung hat giong."""
    r = np.random.default_rng([dt.HAT, 1]); bo = bo_abc(nd); m = min(SO_TU_TAO // 2, (bo == "B").sum(), (bo == "C").sum()); return np.sort(np.concatenate([r.choice(np.flatnonzero(bo == b), m, replace=False) for b in "BC"]))


# ============================ doc anh ============================
def _doc(viec):
    from PIL import Image
    tam, khoi = viec; X = np.lib.format.open_memmap(f"{tam}/rgb.npy", mode="r+"); T = np.lib.format.open_memmap(f"{tam}/ti_le.npy", mode="r+")
    for i, p, sha, tao in khoi:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha and not os.environ.get("DG37_BO_KIEM_MA"):
            raise ValueError(f"Ảnh trên đĩa khác mã băm đã ghi: {p}")
        with Image.open(io.BytesIO(b)) as im:
            rgb = im.convert("RGB")
        if tao:
            rgb = Image.fromarray(dt.bien_dang(np.asarray(rgb), np.random.default_rng([dt.HAT, 7, i]))[0])
        T[i] = rgb.size[0] / rgb.size[1]; X[i] = np.asarray(rgb.resize((CANH, CANH), Image.BILINEAR))


def buoc_anh(c):
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); n = len(nd); goc = anh_tu_tao(nd); N = n + len(goc); t = c["TAM"]; print(f"{n:,} ảnh thật và {len(goc):,} ảnh tự biến dạng (đúng các ảnh của gói E)", flush=True)
    np.lib.format.open_memmap(t / "rgb.npy", mode="w+", dtype=np.uint8, shape=(N, CANH, CANH, 3)).flush(); np.lib.format.open_memmap(t / "ti_le.npy", mode="w+", dtype=np.float32, shape=(N,)).flush()
    P = [str(Path(c["goc_bo"][b]) / x) for b, x in zip(nd.bo, nd.tep)]; viec = [(i, P[i], nd.sha256[i], False) for i in range(n)] + [(n + j, P[g], nd.sha256[g], True) for j, g in enumerate(goc)]; khoi = [(str(t), viec[a:a + 200]) for a in range(0, N, 200)]; t0 = time.time()
    with ProcessPoolExecutor(LUONG) as ex:
        for j, _ in enumerate(ex.map(_doc, khoi), 1):
            if j % 30 == 0 or j == len(khoi):
                print(f"  {min(j * 200, N):,}/{N:,} ảnh, {min(j * 200, N) / (time.time() - t0):.0f} ảnh/giây", flush=True)
    assert (np.load(t / "ti_le.npy", mmap_mode="r") > 0).all()


# ============================ vec to SSCD ============================
def xoay(x, tl, goc, lat):
    """x (B, 3, C, C) da keo ve hinh vuong; tl = rong / cao that. Xoay trong ti le that roi keo lai ve hinh vuong. Goc vuong thi doi khung, goc xien thi giu khung. Phan trong to den."""
    import torch
    r = math.radians(goc); c, s = math.cos(r), math.sin(r); vuong = abs(round(goc / 90) * 90 - goc) < 1e-6 and round(goc / 90) % 2 == 1; w, h = (torch.ones_like(tl), tl) if vuong else (tl, torch.ones_like(tl)); d = -1.0 if lat else 1.0; o = torch.zeros_like(tl)
    M = torch.stack([torch.stack([d * c * w / tl, -s * h / tl, o], 1), torch.stack([d * s * w, c * h, o], 1)], 1)
    return torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(M, x.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)


def buoc_nhung(c, g, G):
    """GPU thu g trong G: vec to 24 huong cho cac anh i co i % G == g."""
    import torch
    tb = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = torch.jit.load(str(c["TAM"] / "sscd.pt"), map_location=tb).eval(); X = np.load(c["TAM"] / "rgb.npy", mmap_mode="r"); T = np.load(c["TAM"] / "ti_le.npy"); I = np.arange(g, len(X), G); tbinh, dlech = (torch.tensor(v, device=tb).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))); nua = {"dung": tb.type == "cuda"}

    def chay(i):
        x = torch.from_numpy(np.array(X[i])).to(tb).permute(0, 3, 1, 2).float().div(255); tl = torch.from_numpy(T[i]).to(tb); y = torch.cat([(xoay(x, tl, a, l) if (a, l) != (0.0, 0) else x) for a, l in HUONG]); y = (y - tbinh) / dlech
        with torch.autocast(tb.type, enabled=nua["dung"], dtype=torch.float16 if tb.type == "cuda" else torch.bfloat16):
            e = m(y)
        e = e.float(); return (e / e.norm(dim=1, keepdim=True)).view(len(HUONG), len(i), -1).transpose(0, 1)
    with torch.inference_mode():
        a = chay(I[:LO])
        if nua["dung"]:                                                          # so nua chinh xac phai trung voi so day du, neu khong thi dung so day du
            nua["dung"] = False; b = chay(I[:LO]); lech = float((a - b).abs().max()); nua["dung"] = bool(np.isfinite(lech) and lech < .01); print(f"Lệch giữa số nửa chính xác và số đầy đủ: {lech:.5f} -> {'dùng số nửa chính xác' if nua['dung'] else 'dùng số đầy đủ (chậm hơn)'}", flush=True)
        E = np.lib.format.open_memmap(c["TAM"] / f"e_{g}.npy", mode="w+", dtype=np.float16, shape=(len(I), len(HUONG), a.shape[2])); t0 = time.time()
        for j in range(0, len(I), LO):
            E[j:j + LO] = chay(I[j:j + LO]).cpu().numpy().astype(np.float16); k = j // LO + 1
            if k in (20, 100) or k % 400 == 0:
                da = min(j + LO, len(I)); print(f"  {da:,}/{len(I):,} ảnh, còn khoảng {(len(I) - da) * (time.time() - t0) / da / 60:.0f} phút", flush=True)
    E.flush(); assert np.isfinite(np.asarray(E[:, 0])).all(); print("Xong véc tơ", len(I), "ảnh trên", tb, flush=True)


# ============================ so moi cap ============================
class BangGiong:
    """Bang do giong n x n (int16, 10000 x cosin), nam tren dia tam."""

    def __init__(s, c, n, G):
        import torch
        tb = torch.device("cuda" if torch.cuda.is_available() else "cpu"); s.E = [np.load(c["TAM"] / f"e_{g}.npy", mmap_mode="r") for g in range(G)]; s.G, s.n, s.tb = G, n, tb; N = sum(map(len, s.E)); th = np.empty((N, s.E[0].shape[2]), np.float32)
        for g in range(G):
            th[g::G] = s.E[g][:, 0]
        s.th = torch.from_numpy(th).to(tb); s.R = s.th[:n]; s.S = np.lib.format.open_memmap(c["TAM"] / "giong.npy", mode="w+", dtype=np.int16, shape=(n, n)); t0 = time.time()
        with torch.inference_mode():
            for a in range(0, n, 256):
                s.S[a:a + 256] = s.hoi(np.arange(a, min(a + 256, n)), s.R)
        print(f"  xong bảng độ giống một chiều, {time.time() - t0:.0f} giây", flush=True); B = 2048
        for a in range(0, n, B):                                                 # lay so lon hon cua hai chieu
            for b in range(a, n, B):
                u, v = s.S[a:a + B, b:b + B], s.S[b:b + B, a:a + B]; m = np.maximum(u, v.T); s.S[a:a + B, b:b + B] = m; s.S[b:b + B, a:a + B] = m.T
        print(f"  xong hai chiều, {time.time() - t0:.0f} giây", flush=True)

    def vec(s, i):
        return np.stack([s.E[j % s.G][j // s.G] for j in i])

    def hoi(s, i, R):
        """Anh i (moi huong) hoi kho R: so nguyen 10000 x cosin lon nhat."""
        import torch
        q = torch.from_numpy(s.vec(i).astype(np.float32)).to(s.tb); k = q.shape[1]; return (q.reshape(-1, q.shape[2]) @ R.T).view(len(i), k, -1).amax(1).mul(10000).round().clamp(-10000, 10000).to(torch.int16).cpu().numpy()


def gan_nhat(S, hang, cot):
    """Voi moi hang: gia tri lon nhat va cot dat duoc, chi trong `cot`. Khong co cot thi (-10000, -1)."""
    if not len(hang) or not len(cot):
        return np.full(len(hang), -10000, np.int16), np.full(len(hang), -1, np.int32)
    v, j = np.empty(len(hang), np.int16), np.empty(len(hang), np.int32)
    for a in range(0, len(hang), 512):
        u = np.asarray(S[hang[a:a + 512]])[:, cot]; k = u.argmax(1); v[a:a + 512] = u[np.arange(len(u)), k]; j[a:a + 512] = cot[k]
    return v, j


def buoc_so(c, G):
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); n = len(nd); F = np.load(c["goi_f"]); B = BangGiong(c, n, G); S = B.S; tat = np.arange(n); _, nhom = np.unique(nd.cum_ten.values, return_inverse=True); _, loai = np.unique(nd.loai.values, return_inverse=True); hong = (nd.nhan == "Rotten").values; tep = nd.tep.str.split("/").str[-1]; ra = {}

    def cung_loai(hang, cot):
        """gan_nhat, nhung chi tinh anh cung loai qua."""
        v, j = np.full(len(hang), -10000, np.int16), np.full(len(hang), -1, np.int32)
        for l in range(loai.max() + 1):
            m = loai[hang] == l; v[m], j[m] = gan_nhat(S, hang[m], cot[loai[cot] == l])
        return v, j
    a, b = F["a"].astype(np.int64), F["b"].astype(np.int64); ra["cap_goi_e"] = S[a, b]                                                    # cung thu tu voi goi_f.npz
    g = pd.read_csv(c["DL"] / "cap_gan_giong.csv", dtype=str); vt = pd.Series(tat, index=nd.sha256); g = g[g.sha_a.isin(vt.index) & g.sha_b.isin(vt.index)]; a, b = vt[g.sha_a].values, vt[g.sha_b].values; m = nhom[a] != nhom[b]; a, b = np.minimum(a, b)[m], np.maximum(a, b)[m]; ra.update(bam_a=a.astype(np.uint16), bam_b=b.astype(np.uint16), bam=S[a, b]); print(f"  cặp gói E {len(F['a']):,}, cặp mã băm {len(a):,}", flush=True)
    A = nd[nd.cac_bo.str.contains("sriramr")]; goc_ = {x: i for i, x in zip(A.index, A.cum_ten) if tep[i].startswith("Screen Shot")}; v = np.array([(goc_[x], i) for i, x in zip(A.index, A.cum_ten) if x in goc_ and goc_[x] != i]); ra.update(boA_goc=v[:, 0].astype(np.uint16), boA_ban=v[:, 1].astype(np.uint16), boA=S[v[:, 0], v[:, 1]])
    goc = anh_tu_tao(nd); moi = np.empty(len(goc), np.int16)
    for i in range(0, len(goc), 256):
        u, w = np.arange(n + i, min(n + i + 256, n + len(goc))), goc[i:i + 256]; k = np.arange(len(u)); moi[i:i + 256] = np.maximum(B.hoi(u, B.th[w])[k, k], B.hoi(w, B.th[u])[k, k])
    ra.update(tao_goc=goc.astype(np.uint16), tao=moi); r = np.random.default_rng([HAT, 3]); h = np.sort(r.choice(n, min(SO_AM, n), replace=False)); kl, kn = (np.full(len(h), -10000, np.int16) for _ in range(2)); jl, jn = (np.full(len(h), -1, np.int32) for _ in range(2))
    for l in range(loai.max() + 1):
        m = loai[h] == l; kl[m], jl[m] = gan_nhat(S, h[m], tat[loai != l])
        for t in (False, True):
            m = (loai[h] == l) & (hong[h] == t); kn[m], jn[m] = gan_nhat(S, h[m], tat[(loai == l) & (hong != t)])
    ra.update(am=h.astype(np.uint16), am_khac_loai=kl, am_khac_loai_j=jl, am_nguoc_nhan=kn, am_nguoc_nhan_j=jn); print("  xong cặp biết trước đáp án", flush=True)
    for k in range(10):                                                          # thi nghiem 3
        s = F["trang_thai"][k]; i = np.flatnonzero(s >= 5); te = np.flatnonzero(s >= 4); ra[f"tn3_{k}_vt"] = i.astype(np.uint16)
        for ben, cot in ((1, np.flatnonzero((s == 1) | (s == 3))), (2, np.flatnonzero((s == 2) | (s == 3)))):
            v, j = cung_loai(i, cot); ra[f"tn3_{k}_train{ben}"], ra[f"tn3_{k}_train{ben}_j"] = v, j
        v, j = cung_loai(te, np.flatnonzero(s < 4)); ra[f"test_{k}_vt"], ra[f"test_{k}"] = te.astype(np.uint16), v
    Z = np.load(c["DL"] / "chia.npz"); ch = pd.read_csv(c["DL"] / "cham.csv", keep_default_na=False); ch = ch[ch.nhom == "abc"]
    for k in range(10):                                                          # thi nghiem 1
        i = ch.vt.values[ch.cap.values == k].astype(int); ra[f"tn1_{k}_vt"] = i.astype(np.uint16)
        for ben in ("ro", "sach"):
            ra[f"tn1_{k}_{ben}"], ra[f"tn1_{k}_{ben}_j"] = cung_loai(i, Z[f"abc__{k:02d}__{ben}"].astype(int))
    print("  xong các tập train", flush=True); moc = np.arange(5000, 10001, 500); dem = {t: np.zeros(len(moc), np.int64) for t in ("cung_ten", "cung_loai_cung_nhan", "cung_loai_nguoc_nhan", "khac_loai")}; La, Lb, Lv = [], [], []; K = 1024
    for a in range(0, n, K):                                                     # dem moi cap a < b tu 0,50; luu cap khac nhom ten tu 0,70
        u = np.asarray(S[a:a + K]); x, y = np.nonzero(u >= 5000); m = y > x + a; x, y = x[m] + a, y[m]; v = u[x - a, y]; ct = nhom[x] == nhom[y]; cl = loai[x] == loai[y]; cn = hong[x] == hong[y]
        for t, m in (("cung_ten", ct), ("cung_loai_cung_nhan", ~ct & cl & cn), ("cung_loai_nguoc_nhan", ~ct & cl & ~cn), ("khac_loai", ~ct & ~cl)):
            dem[t] += np.array([(v[m] >= z).sum() for z in moc])
        m = ~ct & (v >= LUU_TU); La.append(x[m]); Lb.append(y[m]); Lv.append(v[m])
    x, y, v = (np.concatenate(z) for z in (La, Lb, Lv)); tong = len(x)
    if tong > LUU_NHIEU_NHAT:
        i = np.sort(np.argsort(-v.astype(int), kind="stable")[:LUU_NHIEU_NHAT]); x, y, v = x[i], y[i], v[i]
    ra.update(sscd_a=x.astype(np.uint16), sscd_b=y.astype(np.uint16), sscd=v); np.savez_compressed(c["RA"] / "do_giong_sscd.npz", **ra)
    (c["RA"] / "dem_cap.json").write_text(json.dumps({"moc": (moc / 10000).tolist(), "so_cap": {t: d.tolist() for t, d in dem.items()}, "cap_tu_0.7_khac_nhom_ten": int(tong), "da_luu": int(len(x))}, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"Xong: {tong:,} cặp khác nhóm tên có độ giống từ 0,70, đã lưu {len(x):,}", flush=True)


# ============================ anh minh hoa ============================
TEN_NHOM = {1: "1_cung_anh_goc", 2: "2_ma_bam_va_may_do", 3: "3_ma_bam_bo_sot", 4: "4_chup_lien_nhau", 5: "5_ma_bam_noi_nham", 6: "6_nghi_ngo"}


def buoc_mau(c):
    """Xuat cac cap anh da rut san (chi bo B va C) va mot to ghep cho moi nhom."""
    from PIL import Image, ImageDraw
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); F = np.load(c["goi_f"]); ra = c["RA"] / "anh_minh_hoa"; ra.mkdir(exist_ok=True); so = {}
    for g, a, b in zip(F["mau_nhom"].tolist(), F["mau_a"].tolist(), F["mau_b"].tolist()):
        so[g] = so.get(g, 0) + 1
        for ben, i in (("a", a), ("b", b)):
            assert "sriramr" not in nd.cac_bo[i]
            with Image.open(Path(c["goc_bo"][nd.bo[i]]) / nd.tep[i]) as im:
                im = im.convert("RGB"); im.thumbnail((640, 640), Image.LANCZOS); im.save(ra / f"{TEN_NHOM[g]}__{so[g]}{ben}.jpg", quality=92)
    for g, t in TEN_NHOM.items():
        o = Image.new("RGB", (4 * 420, 2 * 235), "white"); d = ImageDraw.Draw(o)
        for s in range(1, so[g] + 1):
            x0, y0 = ((s - 1) % 4) * 420, ((s - 1) // 4) * 235; d.text((x0 + 5, y0 + 3), f"{t}  cap {s}", fill="black")
            for k, ben in enumerate("ab"):
                im = Image.open(ra / f"{t}__{s}{ben}.jpg"); im.thumbnail((200, 210)); o.paste(im, (x0 + 5 + k * 205, y0 + 18))
        o.save(ra / f"to_ghep_{t}.png")
    print("Xong", 2 * sum(so.values()), "ảnh minh họa", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); p = argparse.ArgumentParser(); p.add_argument("buoc", choices=["anh", "nhung", "so", "mau"]); p.add_argument("--gpu", type=int, default=0); p.add_argument("--so_gpu", type=int, default=1); p.add_argument("--cau_hinh", required=True); a = p.parse_args(); h = json.loads(Path(a.cau_hinh).read_text(encoding="utf-8")); c = {"DL": Path(h["du_lieu"]), "TAM": Path(h["tam"]), "RA": Path(h["ra"]), "goc_bo": h["goc_bo"], "goi_f": h["goi_f"]}
    {"anh": lambda: buoc_anh(c), "nhung": lambda: buoc_nhung(c, a.gpu, a.so_gpu), "so": lambda: buoc_so(c, a.so_gpu), "mau": lambda: buoc_mau(c)}[a.buoc]()
