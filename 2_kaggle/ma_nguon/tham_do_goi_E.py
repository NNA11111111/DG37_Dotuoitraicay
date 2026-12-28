# DG37, goi E - phan THAM DO, viet SAU khi thay ket qua goi E. Ly do: quy tac dat nguong da khoa coi cap "xa gio" (chup cach tren 10 phut) la chac chan khac anh,
# nhung ket qua cho thay mot phan cap nay la cung mot anh bi chup man hinh hai lan. Ma nay chay lai DUNG phan_tich_goi_E.py voi nguong khac, khong sua tep do.
# Nguong tham do chinh: chi dung ve thu nhat cua quy tac cu (toi da 0,1% cap khac loai qua lot qua, tinh tren nua 0). Cac nguong khac de xem ket qua co phu thuoc nguong khong.
# Chay: python -B tham_do_goi_E.py      (khoang mot phut). Ghi 3_ket_qua/goi_E/tham_do_nguong.json
import contextlib, io, json, math, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_do_trung as dt

O = MA.parents[1]; E_ = O / "3_ket_qua" / "goi_E"; nd = pd.read_csv(O / "3_ket_qua" / "notebook_3" / "anh.csv"); x = pd.read_csv(E_ / "cap_da_so.csv.gz"); L = dt.loai_cap(x, nd); h0 = dt.nua(nd.cum_ten.values)[x.a.values] == 0
u = np.sort(np.where(x.phan_chung >= dt.PHU, x.diem, 0)[L["khac_loai"] & h0])[::-1]; T1 = round(max(.5, float(u[int(math.floor(.001 * len(u)))]) + 1e-4), 4)
ma = (MA / "phan_tich_goi_E.py").read_text(encoding="utf-8"); cu = 'ng = dt.nguong(x, nd); assert ng == tt["nguong"], "ngưỡng tính lại không khớp"'; ghi = '(E_ / "ket_qua_goi_E.json").write_text('
assert ma.count(cu) == 1 and ma.count(ghi) == 1
ra = {"ghi_chu": "THAM DO, viet sau khi thay ket qua. Xem dau tep tham_do_goi_E.py.", "nguong_tham_do_chinh": T1, "theo_nguong": {}}
for t1, t2 in ((T1, .8), (.7, .88)):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "ra.json"; s = ma.replace(cu, f"ng = {{'diem': {t1}, 'diem_chat': {t2}}}").replace(ghi, f"Path({str(f)!r}).write_text(")
        with contextlib.redirect_stdout(io.StringIO()) as o:
            o.reconfigure = lambda **k: None; exec(compile(s, "phan_tich_goi_E", "exec"), {"__name__": "__main__", "__file__": str(MA / "phan_tich_goi_E.py")})
        r = json.loads(f.read_text(encoding="utf-8"))
    for t, m in ((t1, "diem"), (t2, "diem_chat")):
        ra["theo_nguong"][str(t)] = {k: r[f"{k}|{m}"] for k in ("may_do", "ti_le", "cum_moi", "muc_tang")} | ({"lien_ket_ma_bam_duoc_xac_nhan": r["lien_ket_ma_bam_duoc_xac_nhan"], "ba_tram_cap": r["ba_tram_cap"], "ket_luan": r["ket_luan"]} if m == "diem" else {})
(E_ / "tham_do_nguong.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
for t, r in ra["theo_nguong"].items():
    md = r["may_do"]; print("\n=====", t, "| xoay+dich A", md["bat_duoc_bo_A_xoay_va_dich"], "| tu tao", md["bat_duoc_tu_tao"], "| nham khac loai", md["nham_khac_loai_qua"], "| xa gio", md["nham_xa_gio"], "| sat gio", md["chup_sat_gio_duoc_coi_la_cung_anh"])
    print(r["ti_le"]); print(r["cum_moi"]); print({a: {b: c["TB4"] for b, c in v.items()} if a != "nguoc_da_kiem" else v["TB4"] for a, v in r["muc_tang"].items()}); print("toan mang da kiem", r["muc_tang"]["da_kiem"]["chung"]["ResNet18 toan_mang"], r.get("lien_ket_ma_bam_duoc_xac_nhan"), r.get("ba_tram_cap"))
