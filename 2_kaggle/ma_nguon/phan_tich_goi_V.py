# DG37, goi V - tinh ket qua theo 1_du_lieu/KE_HOACH_GOI_V.md. Viet va thu TRUOC KHI chay notebook 12 (thu bang du doan cu cua MobileNetV2 dat vao cho DeiT-S/16).
# Doc 3_ket_qua/goi_V (giai nen dg37_goi_V.zip) va du doan cu cua notebook 7, notebook 9. Khong huan luyen, khong can anh. Ghi 3_ket_qua/goi_V/ket_qua_goi_V.json
# Chay: python -B phan_tich_goi_V.py [thu muc ket qua goi V]      (khoang mot phut, hai phan chay song song)
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import phan_tich_goi_cd as pc, phan_tich_goi_G as pg
from dg37_goi1_phan_tich import t_hieu_chinh

O = MA.parents[1]; R = O / "3_ket_qua"; LAN = int(os.environ.get("DG37_LAN", 10000)); R18, CNX = "r18_24_tc", "cnx_24_tc"; TEN = {"vit": "DeiT-S/16", "r18": "ResNet18", "cnx": "ConvNeXt-Tiny", "mbv2": "MobileNetV2"}


def doc(F_, thu=False):
    """V[cap, train] = lop du doan tren phan test; chi giu cach chia du hai luot."""
    V, H = {}, []
    if thu:                                                                 # thu: MobileNetV2 cu, chi nam cach chia dau
        G, _, _ = pg.doc(R / "goi_G"); V = {(k, b): G["G3", k, "mbv2_24_tc", b]["doan"] for k in range(5) for b in (1, 2)}
    else:
        import dg37_goi_cd as cd
        mk = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_V.md").read_bytes()).hexdigest()[:16]; mv, mc = (cd.ma_tep(MA / t) for t in ("dg37_goi_V.py", "dg37_goi_cd.py"))
        for f in sorted(Path(F_).glob("cap*/metrics.json")):
            m = json.loads(f.read_text(encoding="utf-8")); h = m["cau_hinh"]; V[h["cap"], h["train"]] = np.load(f.parent / "du_doan.npz")["doan"].astype(int); H.append({**h, "phut": m["giay_ca_luot"] / 60, "loss": m["lich_su"][-1]["train_loss"], "may": m["thiet_bi"]})
            assert (h["ma_ke_hoach"], h["ma_goi"], h["ma_chia"], h["ma_nguon"], h["ma_nguon_cd"], h["epochs"], h["batch"], h["seed"], h["che_do"], h["trong_so"]) == (mk, "bd1ea6036a60c50c", "5758812ea28d52e7", mv, mc, 15, 32, 3000 + h["cap"], "day_du", "deit_small_patch16_224-cd65a155"), f"{f.parent.name}: kết quả thuộc kế hoạch, cách chia hoặc mã khác"
    cap = sorted({k for k, _ in V}); cap = [k for k in cap if (k, 1) in V and (k, 2) in V]; return V, cap, H


def viec(v):
    """Chay pc.tinh tren dung cac cach chia da xong. cho: mang dat vao hai cho cua mang 24 lop."""
    F_, thu, cho = v; V, cap, _ = doc(F_, thu); nd, cum, Z, cham, _ = pc.nap(); P, du, _ = pc.doc(R / "goi_cd"); assert set(cap) <= set(du); G, _, _ = pg.doc(R / "goi_G"); X = {"vit": V, "mbv2": {(k, b): G["G3", k, "mbv2_24_tc", b]["doan"] for k in cap for b in (1, 2)}, **{t: {(k, b): P[k, c, b] for k in cap for b in (1, 2)} for t, c in (("r18", R18), ("cnx", CNX))}}
    P = {**P, **{(k, o, b): X[t][k, b] for t, o in zip(cho, (R18, CNX)) for k in cap for b in (1, 2)}}; r = pc.tinh(nd, cum, Z, cham[cham.cap.isin(cap)], P, cap, LAN); ti = r["ti_le_test_train"]
    diem = {t: pg.diem_tung_cap({(k, b): X[t][k, b] for k in cap for b in (1, 2)}, cham[cham.cap.isin(cap)], nd, Z, cap).tolist() for t in cho}; return {t: pg.rut_gon(r, o) for t, o in zip(cho, (R18, CNX))}, ti, r["so_lop_tinh_f1"], diem


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); thu = bool(os.environ.get("DG37_THU")); F_ = str(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "goi_V"); V, cap, H = doc(F_, thu); print(f"{len(cap)} cách chia đủ hai lượt: {cap}"); assert len(cap) >= 2, "chưa đủ để tính khoảng tin cậy"
    with ProcessPoolExecutor(2) as ex:
        a, b = ex.map(viec, [(F_, thu, c) for c in (("vit", "cnx"), ("r18", "mbv2"))])
    M, D, ti = {**a[0], **b[0]}, {k: np.array(v) for k, v in {**a[3], **b[3]}.items()}, a[1]; m = M["vit"]["muc_tang"]; n = len(cap)
    kl = "bước đầu, không đưa vào tóm tắt" if n < 5 else "chưa thấy ảnh hưởng ở vision transformer" if m["chenh"][1] <= 0 <= m["chenh"][2] else "vision transformer cũng được nâng điểm" + ("" if m["t_hieu_chinh"][1] > 0 else ", nhưng khoảng thận trọng còn chứa 0") if m["chenh"][1] > 0 else "ảnh họ hàng làm điểm vision transformer thấp đi"
    ra = {"ghi_chu": "Theo kế hoạch gói V. Điểm % Macro-F1, [ước lượng, cận dưới, cận trên 95%]. Mọi mạng tính trên đúng các cách chia này.", "cach_chia": cap, "so_lop_tinh_f1": a[2], "ti_le_test_train": ti, "KET_LUAN": kl, **{TEN[t]: M[t] for t in TEN}, "hieu_muc_tang_[tb,t_duoi,t_tren]": {}, "thu_hang": {}, "luot": [{x: h[x] for x in ("cap", "train", "phut", "loss", "may")} for h in H]}
    for t in ("r18", "cnx", "mbv2"):
        d = (D["vit"][:, 0] - D["vit"][:, 1]) - (D[t][:, 0] - D[t][:, 1]); ra["hieu_muc_tang_[tb,t_duoi,t_tren]"][f"DeiT-S/16 tru {TEN[t]}"] = {"t": t_hieu_chinh(d, ti), "tung_cach_chia": [round(float(x), 3) for x in d]}; e = D["vit"] - D[t]; ra["thu_hang"][f"DeiT-S/16 tru {TEN[t]}"] = {"co_ho_hang": [round(float(e[:, 0].mean()), 3), int((e[:, 0] > 0).sum())], "khong_co": [round(float(e[:, 1].mean()), 3), int((e[:, 1] > 0).sum())]}
    for t in M:
        assert abs((D[t][:, 0] - D[t][:, 1]).mean() - M[t]["muc_tang"]["chenh"][0]) < .01          # hai cach tinh rieng phai khop
    ra["TB_ResNet18_ConvNeXt_cung_cach_chia"] = round(float(np.mean([M[t]["muc_tang"]["chenh"][0] for t in ("r18", "cnx")])), 3)
    if not thu:
        (Path(F_) / "ket_qua_goi_V.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ra, ensure_ascii=False, indent=0))
