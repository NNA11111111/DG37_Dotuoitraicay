# %% [markdown]
# DG37 · Notebook 3 (Gói 1): dựng dữ liệu từ ba bộ công khai

Chạy bằng **CPU** (Accelerator: None), khoảng 15 đến 20 phút. Notebook này không huấn luyện gì.

**Gắn vào trước khi chạy** (nút *Add Input* bên phải), chỉ ba bộ:
1. `sriramr/fruits-fresh-and-rotten-for-classification`
2. `swoyam2609/fresh-and-stale-classification`
3. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Bấm **Save Version → Save & Run All (Commit)**. Khi xong, dòng cuối in `XONG NOTEBOOK 3`. Kết quả chỉ có mã băm và danh sách, không có ảnh.
# %% tep dg37_du_lieu.py
# %% tep dg37_goi1_du_lieu.py
# %%
import json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd, PIL
sys.path.insert(0, os.getcwd())
import dg37_du_lieu as dl, dg37_goi1_du_lieu as g1

T0 = time.time()
VAO = Path(os.environ.get("DG37_VAO", "/kaggle/input"))
RA = Path(os.environ.get("DG37_RA", "/kaggle/working")) / "dg37_goi1"
RA.mkdir(parents=True, exist_ok=True)
TT = {"phien_ban": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pillow": PIL.__version__}}
GOC_BO, SLUG = {}, {dd.split("/")[1] for dd in dl.BO.values()}
for ten_bo, dd in dl.BO.items():
    d = dl.tim_thu_muc(VAO, dd.split("/")[1], bo_qua=SLUG)
    if d is None and VAO == Path("/kaggle/input"):  # chưa gắn: thử nhờ Kaggle gắn giúp
        try:
            import kagglehub
            d = Path(kagglehub.dataset_download(dd))
        except Exception as e:
            print(f"Không tự gắn được {dd}: {e}")
    if d is None:
        raise FileNotFoundError(f"Chưa gắn bộ {dd}. Bấm Add Input, tìm đúng tên này rồi chạy lại.")
    GOC_BO[ten_bo] = d
    print(f"{ten_bo:12s} {d}")
# %% [markdown]
## Bước 1. Băm SHA-256 ba bộ, bỏ ảnh trùng từng byte và ảnh mang hai nhãn
# %%
B = pd.concat([dl.bam_bo(t, GOC_BO[t]) for t in dl.BO], ignore_index=True)
nd, ten, xung = g1.bang_anh(B)
TT.update(so_tep=B.bo.value_counts().to_dict(), so_anh_tung_bo=B.groupby("bo").sha256.nunique().to_dict(), hop_anh_khac_nhau=int(B.sha256.nunique()), anh_mang_hai_nhan=xung)
print(f"Hợp ba bộ: {B.sha256.nunique():,} ảnh khác nhau; bỏ {len(xung)} ảnh mang hai nhãn; còn {len(nd):,} | {time.time()-T0:.0f} giây")
# %% [markdown]
## Bước 2. Mã băm tám hướng và gom cụm
Quy tắc giống notebook 1, nhưng chỉ dùng tên tệp trong ba bộ công khai.
# %%
V = dl.chay_luong(dl.doc_bam_anh, [GOC_BO[b] / t for b, t in zip(nd.bo, nd.tep)], "băm ảnh", moi=4096)
hong = np.array([isinstance(v, str) for v in V])
TT["anh_khong_doc_duoc"] = nd.sha256[hong].tolist()
print("Ảnh không đọc được, đã bỏ:", int(hong.sum()))
nd = nd[~hong].reset_index(drop=True)
A = np.array([v for v in V if not isinstance(v, str)], dtype=np.uint64)
cap = dl.cap_gan_giong(A, p_max=6, d_max=8)
cac_bo = nd.cac_bo
nd, nhay, nguong = dl.gom_cum(nd, ten, cap)
nd["cac_bo"] = cac_bo
TT.update(nguong=list(nguong), so_anh=len(nd), so_cum=int(nd.cum.nunique()), cum_lon_nhat=int(nd.cum.value_counts().max()))
print(nhay.round(4).to_string(index=False))
print(f"Ngưỡng dùng: pHash ≤ {nguong[0]}, dHash ≤ {nguong[1]}: {len(nd):,} ảnh → {TT['so_cum']:,} cụm | {time.time()-T0:.0f} giây")
# %% [markdown]
## Bước 3. Các cách chia và kiểm tự động
# %%
train, test, cham, chia, dat = g1.dung(nd, ten)
print("\n".join("ĐẠT: " + x for x in dat))
print("\nPhần 1, hợp A + B + C (10 cặp chia):"); print(pd.DataFrame(chia["abc"]).to_string(index=False))
print("\nPhần 2, riêng bộ A theo giờ chụp (10 phần):"); print(pd.DataFrame(chia["A"]).to_string(index=False))
q = cham[cham.nhom == "abc"]
q = q.assign(nhom_qua=(nd.loai + "/" + nd.nhan).values[q.vt], lien_quan=q.muc != "khong")
bang = q.groupby(["nhom_qua", "lien_quan"]).size().unstack(fill_value=0)
print("\nSố lượt chấm theo nhóm (cộng 10 cặp):"); print(bang.to_string())
TT.update(chia=chia, da_kiem=dat, cham_theo_nhom={str(k): {str(a): int(b) for a, b in v.items()} for k, v in bang.to_dict("index").items()}, theo_bo=nd.cac_bo.value_counts().to_dict(), theo_nhom=(nd.loai + "/" + nd.nhan).value_counts().sort_index().to_dict())
TT["ma_goi"] = g1.ma_goi(nd, train, cham)
dl.ghi(nd, RA / "anh.csv"); dl.ghi(cham, RA / "cham.csv"); dl.ghi(nhay, RA / "do_nhay_nguong.csv")
dl.ghi(cap.assign(sha_a=nd.sha256.values[cap.i], sha_b=nd.sha256.values[cap.j])[["sha_a", "sha_b", "dp", "dd", "huong"]], RA / "cap_gan_giong.csv")
np.savez_compressed(RA / "chia.npz", **{k: v.astype(np.int32) for k, v in train.items()}, **{f"test__{k:02d}": v.astype(np.int32) for k, v in test.items()})
TT["giay"] = round(time.time() - T0)
(RA / "tom_tat_goi1.json").write_text(json.dumps(TT, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
shutil.make_archive(str(RA.parent / "dg37_goi1_du_lieu"), "zip", RA)
print("\nMã gói:", TT["ma_goi"])
print(f"XONG NOTEBOOK 3 sau {TT['giay']//60} phút. Tải dg37_goi1_du_lieu.zip về 3_ket_qua để kiểm trước khi chạy notebook 4.")
