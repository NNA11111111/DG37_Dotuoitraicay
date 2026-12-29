# Duplicate and near-duplicate images in fresh–rotten produce classification

*Tiếng Việt: xem [README_VI.md](README_VI.md).*

Code, data lists, splits, predictions and results for the study

> **Duplicate and near-duplicate images in fresh–rotten produce classification: what they add to test scores and why deleting them does not show it**
> Nguyen Ngoc Anh, Tran Van Triet, Huynh Phuong Linh, Huynh Huu Hung

Public image collections of fresh and rotten fruit and vegetables reuse one another's images. Copies and altered versions of a test image therefore often end up in the training set, and the test score rises for the wrong reason. This repository holds everything needed to

1. find such *relatives* in three public Kaggle datasets,
2. measure how much they raise the test score, on fixed test images and with matched training sets,
3. check whether deleting the related images from the test set, a common shortcut, measures the same thing. It does not.

**There are no photographs in this repository.** Images are identified by their SHA-256 hash and by their path inside the Kaggle datasets.

## Contents

- [Main results](#main-results)
- [How the effect is measured](#how-the-effect-is-measured)
- [Folder guide](#folder-guide)
- [Data](#data)
- [Reproduce the numbers without a GPU](#reproduce-the-numbers-without-a-gpu)
- [Train again](#train-again)
- [Use the lists for your own work](#use-the-lists-for-your-own-work)
- [File formats and vocabulary](#file-formats-and-vocabulary)
- [Limits you should know](#limits-you-should-know)
- [Analysis plans](#analysis-plans)
- [Licence and citation](#licence-and-citation)

## Main results

### 1. The datasets overlap, and random splits leak

Dataset B contains **all** 13,599 distinct images of dataset A. In the test folders supplied with A and B, **every** test image has a copy or another version in the training folder. A random 80:20 split does not help, even after identical files are removed:

![Share of test images with a relative in training](4_hinh/overlap.png)

*Test images with a relative in training under random 80:20 splits, after removal of identical files, by the evidence used. File names give the most certain evidence. The other bars also include very similar shots.*

### 2. Relatives raise the score

![Gain from relatives in training](4_hinh/gains.png)

| Setting | Gain in Macro-F1 (points) | 95% interval |
|---|---|---|
| Hash experiment, 2 classes, mean of four configurations (**the main result by our plans**) | 0.64 | 0.39 to 0.89 |
| Main experiment, 24 classes, mean of ResNet18 and ConvNeXt-Tiny (**main measurement of the paper**, chosen for its design after both results were known, against the plans) | 1.72 | 1.35 to 2.18 |
| ResNet18, 24 classes, 45 epochs with validation | 2.53 | 2.03 to 3.09 |
| Vision transformer (DeiT-S/16) trained in full, 24 classes, five of the ten splits | 1.51 | 1.07 to 2.02 |
| Supplied folders of dataset A (single split) | 1.19 | 0.75 to 1.70 |
| Supplied folders of dataset B (single split) | 5.63 | 4.81 to 6.55 |

With 24 classes, relatives removed 85% to 95% of the errors of four networks on the affected images. **Do not compare the rows directly.** They differ in classes, images and share of affected images.

The vision transformer was added last, when all other results were known, and does not enter the mean of 1.72. The computing time left allowed five splits; the runs stopped by the clock. On the same five splits ResNet18 gained 1.87, ConvNeXt-Tiny 1.20 and MobileNetV2 2.00 points, and the corrected intervals of all differences from DeiT-S/16 include zero.

**What the value for 24 classes depends on.** Each row changes one thing; all are exploratory:

| Mean of ResNet18 and ConvNeXt-Tiny, 24 classes | Gain (points) | 95% interval | Corrected *t* interval |
|---|---|---|---|
| As reported | 1.72 | 1.35 to 2.18 | 1.19 to 2.26 |
| Images with wrong labels left out | 1.57 | 1.22 to 1.98 | 1.06 to 2.08 |
| Wrong labels corrected for scoring, without retraining | 1.42 | 1.04 to 1.87 | 0.89 to 1.96 |
| All cases left out that every model misclassified | 1.20 | 0.95 to 1.48 | 0.95 to 1.44 |
| Images of okra left out | 1.15 | 0.88 to 1.45 | 0.86 to 1.43 |
| Links by name or a score of at least 0.92 only | 1.89 | 1.41 to 2.50 | 1.14 to 2.65 |

Two viewers looked at 123 images without seeing labels or predictions: the 83 images that all four models misclassified without relatives, and 40 control images. Of the 83, they judged 19 to be wrongly labelled and 46 to be labelled correctly; 18 remained unclear. Only images missed by every model were checked, so this is **not** the share of wrong labels in the datasets.

**Certainty of the relatives.** Accuracy (%) on related images by the evidence for a relative in training:

| Evidence | Images scored | Without relatives | With relatives | Gain (points) | Errors removed (%) |
|---|---|---|---|---|---|
| Main experiment: file name | 7,311 | 98.42 | 99.95 | 1.53 (1.05 to 2.09) | 97 (92 to 100) |
| Main experiment: no file name, but SSCD match | 4,884 | 96.49 | 99.70 | 3.21 (2.39 to 4.13) | 92 (85 to 96) |
| Main experiment: second detector only | 343 | 95.25 | 97.24 | 1.99 (−0.65 to 5.02) | 39 (−25 to 84) |
| Hash experiment: file name | 3,941 | 97.70 | 98.79 | 1.09 (0.70 to 1.55) | 48 (36 to 58) |
| Hash experiment: no file name, but SSCD match | 1,435 | 95.57 | 96.94 | 1.37 (0.51 to 2.25) | 31 (14 to 45) |
| Hash experiment: hashes only | 154 | 91.44 | 93.97 | 2.53 (0.19 to 5.70) | 28 (2 to 50) |

*Means over the two networks with 24 classes and over the four configurations of the hash experiment. Images are counted over the ten splits. 95% intervals in brackets. Exploratory.*

### 3. Deleting test images does not measure this

![Deletion compared with the true gain](4_hinh/deletion.png)

For accuracy, the error of the shortcut can be written down. Let *w* be the weight of the deleted images, *d* and *r* the accuracy on the deleted and on the remaining images for a model without relatives in training, and Δᵣ what relatives still add on the remaining images. For the same pair of models,

> drop − gain = *w* (*d* − *r*) − Δᵣ

- **Random splits, all related images deleted:** the drop in accuracy is 2.3 to 2.9 times the gain, for all four networks and in every split, because the images that remain are harder. The factor is 2.9 to 3.8 on the six classes of dataset A with only relatives proven by file name counted as related, and 2.8 to 3.5 without the control images that have an SSCD match in training.
- **Supplied folders of B, only identical files deleted:** accuracy does not fall, although relatives raised it by 4.79 points. The images that remain still have other versions in training, and they are easier than the deleted ones.
- **A published study of skin lesions** ([doi:10.3390/app162311866](https://doi.org/10.3390/app162311866)): from its numbers we compute a drop of 2.6 points against a gain of 11.6.

The only reliable check is to train again without the relatives and to score the same test images.

## How the effect is measured

![Design of the main experiment](4_hinh/design.png)

*Relatives* are images that are copies or versions of each other, or that are so similar that they may be. All images linked in this way form a *cluster*. Test clusters with relatives in training are paired by size and divided at random into two halves, T and X. Each training set keeps the relatives of one half only. Both sets have the same number of images and of clusters for every kind of produce and label. Every test image is then scored by a model that has seen its relatives and by one that has not.

| Experiment in the paper | Name in the files | Runs | What it does |
|---|---|---|---|
| Hash experiment (run first) | `abc` in `notebook_4`; "Thí nghiệm 1" | 100 | 2 classes, 10 random splits, DINOv2 and ResNet18, clusters from names and hashes |
| Capture-time experiment | `A` in `notebook_4`; "Thí nghiệm 2" | 90 | Dataset A: copies, neighbouring screenshots, distant screenshots |
| Main experiment | `goi_cd`; "Thí nghiệm 3" | 80 | 2 and 24 classes, 10 new splits, ResNet18 and ConvNeXt-Tiny, clusters from the second detector |
| Runs added later, first group | `goi_G` | 100 | Ordinary splits, MobileNetV2, second seed |
| Runs added later, last group | `goi_H` | 80 | Supplied folders of A and B; 45 epochs |
| Vision transformer | `goi_V` | 10 | DeiT-S/16 trained in full with 24 classes on the training sets of the main experiment, splits 0 to 4 |

## Folder guide

Folder and file names are in Vietnamese without accents, because the analysis code reads them under these names and their hashes were stored with every run.

```
├── README.md, README_VI.md      this guide in English and Vietnamese
├── LICENSE, LICENSE-DATA.md     licences of the code and of the lists
├── CITATION.cff                 how to cite
├── requirements.txt             packages for the analysis (no GPU)
├── requirements-train.txt       packages for training
├── SHA256SUMS.txt, kiem_goi.py  integrity check
├── 1_du_lieu/                   plans, splits, clusters, scored images
├── 2_kaggle/                    notebooks and source code
├── 3_ket_qua/                   hashes, predictions, results
└── 4_hinh/                      charts of this README and the script that draws them
```

### `1_du_lieu/`: plans and splits

| Path | Content |
|---|---|
| `KE_HOACH_PHAN_TICH_GOI1.md` | Plan of the first and the capture-time experiments (in Vietnamese, like all plans) |
| `KE_HOACH_GOI_E.md` | Plan of the second detector |
| `KE_HOACH_GOI_CD.md` | Plan of the main experiment |
| `KE_HOACH_GOI_F.md` | Plan of the check with SSCD |
| `KE_HOACH_GOI_G.md`, `KE_HOACH_GOI_H.md` | Plans of the runs added later |
| `KE_HOACH_GOI_V.md` | Plan of the vision transformer runs, published before any of their results were known |
| `KE_HOACH_SOAT_CAP.md` | Plan of a review of image pairs by eye. The review failed its own test and is not used (see [Analysis plans](#analysis-plans)) |
| `KE_HOACH_XEM_NHAN.md` | Plan of the label check of 123 images, written after all training results were known |
| `xem_nhan_danh_sach.csv`, `xem_nhan_khoa.csv` | Label check: list of the images, and key with group and label |
| `goi_cd/chia_cd.npz` | Main experiment: cluster of every image (`cum`), test part and both training sets of each split (`00__test`, `00__1`, `00__2`, …) |
| `goi_cd/cham_cd.csv` | Main experiment: scored images with group (`T`, `X`, `khong`), weight and type of evidence |
| `goi_f/` | Pairs compared with SSCD |
| `goi_h/chia_h.npz`, `cham_h.csv` | The same for the supplied folders, and the validation images of the 45-epoch runs |

### `2_kaggle/`: notebooks and code

| Notebook | What it does | Needs |
|---|---|---|
| `dg37-3-du-lieu-goi1.ipynb` | Hashes, name groups, clusters, splits | CPU |
| `dg37-4-huan-luyen-goi1.ipynb` | First and capture-time experiments (190 runs) | GPU |
| `dg37-6-do-anh-trung.ipynb` | Second detector | GPU |
| `dg37-7-goi-cd.ipynb` | Main experiment (80 runs) | GPU |
| `dg37-8-kiem-sscd.ipynb` | Check with SSCD | GPU |
| `dg37-9-goi-g.ipynb` | Runs added later, first group (100 runs) | GPU |
| `dg37-10-goi-h.ipynb` | Runs added later, last group (80 runs) | GPU |
| `dg37-11-xem-nhan.ipynb` | Builds the page for the label check. Keep its output private, because it contains photographs | CPU |
| `dg37-12-goi-v.ipynb` | Vision transformer (planned for up to 20 runs, 10 were made). Stops by the clock, not by the scores | GPU |

`2_kaggle/ma_nguon/` holds the source:

| File | Purpose |
|---|---|
| `dg37_du_lieu.py`, `dg37_goi1_du_lieu.py` | Hashing, grouping by file name, clusters, splits |
| `dg37_huan_luyen.py`, `dg37_goi1_huan_luyen.py` | Training for the first and capture-time experiments |
| `dg37_do_trung.py` | The second detector: alignment over rotations, scales and shifts, and local correlation |
| `dg37_goi_cd_chia.py`, `dg37_goi_cd.py` | Splits and training of the main experiment |
| `dg37_goi_F_du_lieu.py`, `dg37_goi_F.py` | Pair list and similarity with SSCD |
| `dg37_goi_G.py`, `dg37_goi_H_chia.py`, `dg37_goi_H.py` | The runs added later |
| `dg37_goi_V.py`, `phan_tich_goi_V.py` | Vision transformer: training with the functions of the main experiment, and the planned analysis, written before the runs |
| `chon_xem_nhan.py`, `trang_xem_nhan.html`, `phan_tich_xem_nhan.py` | Label check: choice of the images, viewing page without photographs, planned analysis |
| `nb3.py` … `nb12.py` | Cells of the notebooks as plain Python |
| `dg37_goi1_phan_tich.py`, `phan_tich_goi_*.py` | Planned analyses, with bootstrap intervals |
| `kiem_goi_G.py`, `kiem_goi_H.py` | The same mean values, computed independently with scikit-learn |
| `tham_do_*.py`, `kiem_gop_y_v*.py` | Exploratory analyses, made after results were known |

### `3_ket_qua/`: hashes, predictions, results

| Path | Content |
|---|---|
| `notebook_1/bam_ba_bo_cong_khai.csv` | SHA-256 hash of all 69,555 files with dataset and path |
| `notebook_3/anh.csv` | **The central table:** one row for each of the 33,981 distinct images |
| `notebook_3/chia.npz`, `cham.csv`, `cap_gan_giong.csv.gz` | Splits, scored images and hash links of the hash experiment |
| `notebook_4/` | Predictions, losses and settings of 190 runs; `ket_qua_goi1.json` |
| `goi_cd/`, `goi_G/`, `goi_H/`, `goi_V/` | The same for the later runs, one folder for each run |
| `goi_E/`, `goi_F/` | Scores of the second detector and of SSCD |
| `xem_nhan/` | Answers of the two viewers (`nguoi_1`, `nguoi_2`) and the result of the label check |
| `so_lieu_*.json` | Further numbers used in the paper |

Each run folder holds `metrics.json` (settings, seed, plan hash, training loss) and `du_doan.npz` or `du_doan.npy` (predictions).

## Data

Download the datasets from Kaggle. They are not redistributed here.

| Name | Kaggle dataset | Files | Distinct images | Licence stated on Kaggle |
|---|---|---|---|---|
| A | `sriramr/fruits-fresh-and-rotten-for-classification` | 27,198 | 13,599 | unknown |
| B | `swoyam2609/fresh-and-stale-classification` | 30,357 | 23,070 | CDLA-Permissive 1.0 |
| C | `muhriddinmuxiddinov/fruits-and-vegetables-dataset` | 12,000 | 11,768 | CC0 |

## Reproduce the numbers without a GPU

Python 3.11 or later. No images are needed.

```bash
git clone https://github.com/NNA11111111/DG37_Dotuoitraicay.git
cd DG37_Dotuoitraicay
pip install -r requirements.txt
python -B kiem_goi.py truoc          # check all files and keep a copy of the stored results
cd 2_kaggle/ma_nguon
python -B phan_tich_goi_cd.py        # main experiment, about 2 min
python -B phan_tich_goi_F.py         # SSCD check, also gives the main value of the hash experiment
python -B phan_tich_goi_G.py         # runs added later, first group, a few minutes
python -B phan_tich_goi_H.py         # supplied folders and 45 epochs, a few minutes
python -B kiem_goi_G.py              # independent check with scikit-learn
python -B kiem_goi_H.py
python -B tham_do_goi_H.py           # exploratory checks of the last group
python -B kiem_gop_y_v9.py           # results by certainty of the link
python -B kiem_gop_y_v12.py          # overlap by evidence, six classes of dataset A
python -B kiem_gop_y_v13.py          # deletion with ordinary models, control images, SSCD check of the folders
python -B kiem_gop_y_v14.py          # labels of another study, folders of B by type of copy, gain by SSCD similarity (reads two small files online)
python -B phan_tich_xem_nhan.py      # label check
python -B kiem_gop_y_v15.py          # gain without wrong labels, without single kinds of produce, with links of at least 0.92
python -B phan_tich_goi_V.py         # vision transformer, about 1 min
python -B kiem_gop_y_v16.py          # kinds of produce, what drives the drop after deletion, sources of the images, 45 against 15 epochs
python -B kiem_gop_y_v17.py          # deletion against gain from the same pairs of models, several minutes
python -B kiem_gop_y_v18.py          # the same with proven copies and without doubtful control images, unchecked labels, bitter gourd, several minutes
cd ../..
python -B kiem_goi.py sau            # prints the largest difference between stored and new numbers (expected: 0.0)
python -B 4_hinh/ve_hinh.py          # draws the charts of this README
```

Each analysis script overwrites its own JSON file in `3_ket_qua/`.

| In the paper | File | Script |
|---|---|---|
| Overlap by evidence (Table 3) | `so_lieu_kiem_gop_y_v12.json` | `kiem_gop_y_v12.py` |
| Hash experiment (Section 3.3) | `notebook_4/ket_qua_goi1.json` | `dg37_goi1_phan_tich.py`, called in notebook 4 |
| Main experiment (Table 4) | `goi_cd/ket_qua_goi_cd.json`, `goi_G/ket_qua_goi_G.json` | `phan_tich_goi_cd.py`, `phan_tich_goi_G.py` |
| Vision transformer (Table 4, Section 3.2) | `goi_V/ket_qua_goi_V.json` | `phan_tich_goi_V.py` |
| Label check (Section 3.2) | `xem_nhan/ket_qua_xem_nhan.json` | `phan_tich_xem_nhan.py` |
| Exploratory rows of Table 4, gain without single kinds of produce (Section 3.2) | `so_lieu_kiem_gop_y_v15.json` | `kiem_gop_y_v15.py` |
| Gain by kind of produce (Figure 3), okra and the sources of the images (Sections 3.2, 3.5), 45 against 15 epochs (Section 3.4) | `so_lieu_kiem_gop_y_v16.json` | `kiem_gop_y_v16.py` |
| Certainty of the relatives (Section 3.2) | `so_lieu_kiem_gop_y_v9.json` | `kiem_gop_y_v9.py` |
| Supplied folders, longer training (Table 5) | `goi_H/ket_qua_goi_H.json` | `phan_tich_goi_H.py` |
| Deletion against gain from the same pairs of models (Table 6, Figure 4), share of errors removed, images missed by one to four models (Section 3.2) | `so_lieu_kiem_gop_y_v17.json` | `kiem_gop_y_v17.py` |
| Bitter gourd (Section 2.3), gain if unchecked labels were wrong as well (Section 3.2), deletion with proven copies and without control images that have an SSCD match (Section 3.5) | `so_lieu_kiem_gop_y_v18.json` | `kiem_gop_y_v18.py` |
| Deletion with ordinary models (Section 3.5) | `so_lieu_kiem_gop_y_v13.json` | `kiem_gop_y_v13.py` |
| Gain by SSCD similarity (Section 3.2), folders of B by type of copy (not in the paper), check against published labels (Section 3.7) | `so_lieu_kiem_gop_y_v14.json` | `kiem_gop_y_v14.py` |
| Detectors (Table 7) | `goi_E/*.json`, `goi_F/ket_qua_goi_F.json` | `phan_tich_goi_E.py`, `phan_tich_goi_F.py` |

## Train again

The notebooks were written for Kaggle with two Tesla T4 GPUs. The whole study needs several sessions; the last group alone took about 13 GPU hours.

1. Create a notebook on Kaggle and import the `.ipynb` file.
2. Add datasets A, B and C under *Add input*. For notebooks 4 and later, also add the output of the earlier notebooks that the first cell asks for.
3. Switch on *GPU T4 x2* and *Internet*, then run all cells.
4. Notebooks with many runs save after each run and continue from saved runs when their output is added as input.

All settings (15 or 45 epochs, AdamW, batch size 32, learning rates 10⁻³ and 10⁻⁴, seeds) are stored in each `metrics.json`. Small differences between GPUs are to be expected.

## Use the lists for your own work

**Find out which of your images are in the three datasets, and keep relatives together when you split:**

```python
import hashlib, pandas as pd
from pathlib import Path

images = pd.read_csv("3_ket_qua/notebook_3/anh.csv", dtype=str).set_index("sha256")
rows = []
for path in Path("my_images").rglob("*"):
    if path.is_file():
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h in images.index:
            rows.append((str(path), images.loc[h, "cum_ten"], images.loc[h, "cum"]))
found = pd.DataFrame(rows, columns=["file", "name_group", "cluster"])
print(found.groupby("cluster").size().sort_values(ascending=False).head())
```

`cum_ten` groups versions of one photograph by file name. `cum` is the wider cluster of the hash experiment, which also uses hashes and contains false links. The clusters of the main experiment are better and are stored as `cum` in `1_du_lieu/goi_cd/chia_cd.npz`, in the row order of `anh.csv`:

```python
import numpy as np
clusters = np.load("1_du_lieu/goi_cd/chia_cd.npz")["cum"]     # one value for each row of anh.csv
```

They can be passed as `groups` to `GroupShuffleSplit` or `StratifiedGroupKFold` of scikit-learn.

**Four recommendations from the study**

1. Do not take a supplied test folder on trust. Hash all files and compare folders and sources.
2. Link versions and near-duplicates and put whole clusters into one set, before any augmentation.
3. Report scores with one image per cluster.
4. To learn what duplicates added, train again without them. Do not only delete them from the test set.

## File formats and vocabulary

Rows of `anh.csv` are numbered from 0. The number is the image index (`vt`) used in all other files.

| Word | Meaning | Word | Meaning |
|---|---|---|---|
| `anh` | image | `nhan` | label (Fresh or Rotten) |
| `loai` | kind of produce | `tep` | file path |
| `cac_bo` | datasets that hold the image | `cum`, `cum_ten` | cluster, name group |
| `chia`, `cap` | split, number of the split (0 to 9) | `cham` | scored image |
| `ro`, `sach` | leaky, clean training set | `trong_so` | weight |
| `lien_quan` | related image | `khong`, `doi_chung` | control image |
| `cung_anh_goc` | same source photograph | `gan_giong` | near-duplicate |
| `ban_sao`, `khac_anh`, `xa_gio` | copies, other screenshots, distant screenshots | `thuong`, `goc` | ordinary training set |
| `du_doan`, `doan` | predictions | `muc_tang` | gain |
| `xoa` | deletion from the test set | `ket_qua` | results |
| `ke_hoach` | plan | `tham_do` | exploratory |
| `tung_cap` | value of each split | `t_hieu_chinh` | corrected *t* interval |
| `xem_nhan`, `nguoi_xem` | label check, viewer | `luon_sai` | misclassified by all models |
| `trang_thai` | freshness | `KhongChac`, `chua_ro` | not sure, unclear |

Values such as `[1.72, 1.35, 2.18]` are estimate, lower and upper limit of the 95% interval, in percentage points.

## Limits you should know

- Relatives were inferred. Neither detector is a gold standard. On 161 pairs of screenshots of dataset A that another study labelled by eye ([doi:10.5281/zenodo.25125422](https://doi.org/10.5281/zenodo.25125422)), 41 of the 42 links of the second detector at 0.80 show the same picture, and it misses 18 of 59 such pairs. The pairs were chosen by similarity and cover one dataset only. SSCD still found matches for 27% (hash experiment) and 11% (main experiment) of the related images in training sets meant to be clean.
- By SSCD, 60% of the control images of the hash experiment also have a match in training. Without them the gain is 0.56 points, and the cautious interval then includes zero.
- Labels come from folder names. Only 123 were checked by eye, by two viewers, one of them an author. When the labels judged wrong were corrected for scoring, the gain with 24 classes fell from 1.72 to 1.42 points. Another 588 images, missed by one to three models, were not checked. If wrong labels were as frequent among them as among the 83 checked images that all models missed, the gain would be about 0.9 points, and about 0.4 if the unclear images were counted as wrong as well. These two values are estimates, not measurements.
- Okra contributes about a third of the gain with 24 classes. Without it the gain is 1.15 points. It is a small and hard kind, and none of its scored images has a relative proven by a file name.
- The vision transformer is small, was pretrained on ImageNet-1K only and covers five splits. No large network and no network pretrained on more data was trained in full.
- The three datasets share many images. No independently collected test set was used.
- The value for dataset B rests on a single split. There 64% of the scored images have an identical file in training; on the random splits identical files were removed first.
- With 24 classes only 22 are scored, because all images of bitter gourd belong to clusters that are too large: by file name, its 684 images are versions of only 25 photographs.
- No published model was run again, so nothing here says how far a published score is inflated.

## Analysis plans

Each step had a written plan. Its hash is stored in the `metrics.json` of every run (`ma_ke_hoach`), and the analysis scripts refuse results with another hash. Except for the last one, the plans were **not** published before the runs, and later plans were written when earlier results were known. The plan of the vision transformer runs (`KE_HOACH_GOI_V.md`) was published here before any of their results were known. The plans are unchanged and therefore also contain working notes in Vietnamese.

**The paper departs from the plans in its main result.** The plans of the main experiment, of the check with SSCD and of the two groups of runs added later state that the value of the hash experiment, 0.64 points, remains the main result. The paper uses the main experiment, 1.72 points, as its main measurement instead, because its links are better founded and every related image is scored both with and without its relatives. This was decided after both results were known. Both values are reported.

One error was corrected after results had been seen. In the SSCD check, negative scores had been stored as unsigned integers, so 520 pairs were counted among the links of at least 0.80. The share of confirmed links changed from 86.4% to 88.8%. No split, training run or gain was affected. The earlier output is kept as `3_ket_qua/goi_F/ket_qua_goi_F_truoc_khi_sua.json`.

**Exploratory analyses, added after results had been seen:** all comparisons of deletion and gain, also with proven copies only and without control images that have a match (except one: for the supplied folders of B, the comparison over all test files in accuracy was fixed in `KE_HOACH_GOI_H.md` before the runs); the results without control images that have a match; the SSCD check of the supplied folders and their results by type of copy; the check against labels from another study; the results by SSCD similarity and by certainty of the link; the results for the six classes of dataset A; the detector thresholds below 0.92 and the gain with links of at least 0.92; the shares of errors removed in the hash experiment and over all scored images; the comparison of networks across training sets; the check of links against labels; all calculations with other weights; the results by source of the images and by kind of produce; the comparison of scores after 45 and 15 epochs with the last epoch; and the results without single kinds of produce, without images that are always misclassified and with corrected labels, including the estimate for the unchecked labels. The label check had its own plan, written before the viewing but after all training results were known.

**Review of 300 image pairs by eye.** A viewer had to judge at least 18 of 20 known pairs correctly for the answers to count. Three rounds, two by one of the authors and a later one by a second person, reached 13, 12 and 12. The answers are therefore not used.

In the notebooks and `nb*.py`, a few on-screen messages were shortened after the runs. The training code is unchanged.

**Not included:** the photographs, a small case study on a merged collection from an earlier project, and the answers of the review of image pairs. In the answers of the label check, names were replaced by `nguoi_1` and `nguoi_2`, and the time of day was removed.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Lists, splits, predictions and results: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). The photographs belong to their owners and are not covered.

Please cite the paper and this repository; see [CITATION.cff](CITATION.cff).
