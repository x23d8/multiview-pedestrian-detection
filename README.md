# Hướng dẫn chạy thực nghiệm

5 mô hình: **MVDet**, **MVDeTr**, **SHOT**, **EarlyBird**, **TrackTacular**, cộng **BEVNet** (detector của realtime
demo, mục 9). Mỗi mô hình có thêm các biến thể backbone tuỳ chọn (mục 10); mặc định `orig` là kiến trúc gốc.
Mọi lệnh bên dưới chạy bằng bash (Linux / Git Bash), bắt đầu từ thư mục `original/`.

## 0. Cài môi trường (Kaggle / server GPU thuê / PC có GPU)

Mỗi model có một venv riêng do [uv](https://docs.astral.sh/uv/) quản lý. Quy trình giống nhau trên mọi máy:

```bash
bash setup_env.sh mvdet          # hoặc nhiều model: mvdet mvdetr shot earlybird tracktacular bevnet tools | all
bash run.sh mvdet <tham số>      # chạy main.py của model bằng đúng venv đó (tự cd vào thư mục model)
```

| venv | Dùng cho |
|---|---|
| `mvdet`, `mvdetr`, `shot`, `earlybird`, `tracktacular`, `bevnet` | train / test từng mô hình |
| `tools` | `data_tools/` (tạo nhãn drop, pseudo cache bằng YOLO) |

`setup_env.sh` tự làm:
- cài `uv` nếu chưa có, tạo venv với **Python 3.11 do uv tải về**, nên Python có sẵn trên máy là bản nào cũng được;
- đọc GPU + driver qua `nvidia-smi` rồi chọn torch 2.7.1 bản `cu128` (driver CUDA ≥ 12.8; bắt buộc với GPU Blackwell như
  RTX 50xx/B200), `cu126` (driver ≥ 12.6, kể cả P100/V100) hoặc `cu118` (driver cũ hơn);
- cài các gói còn lại theo đúng version trong `envs/lock/<model>.txt`, nên mọi máy ra cùng một môi trường;
- MVDeTr: build CUDA op `MultiScaleDeformableAttention` (cần `nvcc` cùng major CUDA với torch). Nếu build lỗi, script in
  cảnh báo và MVDeTr tự dùng MSDeformAttn bản PyTorch (cùng phép tính, chậm hơn);
- chạy `envs/check_env.py`: torch thấy GPU, có kernel cho kiến trúc GPU đó, entrypoint của model import đủ thư viện;
  với MVDeTr còn so CUDA op với bản PyTorch.

| Biến | Tác dụng |
|---|---|
| `TORCH_CUDA=cu126` | ép bản wheel torch thay vì tự chọn |
| `MVPD_ENV_ROOT=/path` | nơi đặt venv (mặc định `original/.envs`; trên Kaggle là `/tmp/mvpd_envs`) |
| `MVPD_FRESH=1` | xoá venv cũ, cài lại từ đầu |

**Kaggle**: bật Internet + GPU, trong notebook chạy `!cd original && bash setup_env.sh mvdet` rồi
`!cd original && bash run.sh mvdet ...`. `/kaggle/input` là read-only mà bước 2 cần ghi vào thư mục dataset, nên copy
dataset sang `/kaggle/working/original/Data/` trước.

**Server GPU thuê**: nên chọn image loại `devel` (ví dụ `nvidia/cuda:12.x-devel`, hoặc image PyTorch có `devel`) để có
`nvcc` build CUDA op cho MVDeTr.

**Sửa dependency**: sửa `envs/<model>.txt` → `bash envs/lock.sh <model>` → lưu cả `envs/lock/`.
Phiên bản Python/torch dùng chung khai báo ở `envs/common.sh`. Gói cài `--no-deps` (nuscenes-devkit) nằm ở
`envs/<model>.nodeps.txt`.

## 1. Đặt dataset

```
original/
├── Data/
│   ├── Wildtrack/            # tên thư mục phải chứa "wildtrack" (EarlyBird/TrackTacular dựa vào tên này)
│   │   ├── Image_subsets/
│   │   ├── annotations_positions/
│   │   └── calibrations/
│   └── MultiviewX/           # (tuỳ chọn) cấu trúc tương tự
├── data_tools/
└── models/
    └── MVDet/  MVDeTr/  shot/  EarlyBird/  TrackTacular/
```

## 2. Chuẩn bị dữ liệu (chạy 1 lần)

Cần venv `tools`: `bash setup_env.sh tools`.

**a. Tạo nhãn bị drop** (partial supervision) → ghi vào `Data/Wildtrack/drop_annotations/drop_XX/`:

```bash
bash run.sh tools data_tools/simulate_dropped_annotations.py -d Wildtrack -r ./Data -s drop20 drop45 drop60 --seed 1
```

**a'. (Tuỳ chọn) Tạo nhãn drop theo frame** (dùng cho cụm 6). Frame train bị drop ngẫu nhiên 20/45/60% *số frame*;
frame còn lại giữ đủ nhãn → ghi vào `Data/Wildtrack/drop_annotations/frame_drop_XX/`:

```bash
bash run.sh tools data_tools/simulate_dropped_annotations.py -d Wildtrack -r ./Data -s drop20 drop45 drop60 --mode frame --seed 1
```

Frame bị drop không có file JSON trong `annotations_positions/`, nên loader bỏ hẳn chúng khỏi tập train (bản đầy đủ nằm
ở `hidden_annotations_positions/`, danh sách frame trong `stats.json` → `dropped_frame_ids`). Số frame giữ lại luôn
chẵn (sampler của EarlyBird cần), với Wildtrack/MultiviewX là 288 / 198 / 144 trên 360 frame train.

**b. Tạo pseudo cache** từ YOLO, dùng chung cho cả 5 mô hình:

```bash
bash run.sh tools data_tools/generate_pseudo_cache.py --dataset wildtrack --data_root ./Data/Wildtrack \
    --output ./Data/pseudo_cache/wildtrack_yolo26s.json --weights yolo26s.pt --device 0
```

## 3. Biến dùng chung

### Chọn ngưỡng AABL bằng validation

Giữ nguyên mốc test hiện có (Wildtrack/MultiviewX: 10% cuối; WaveTrack: 20% cuối). `--val-ratio 0.1` lấy 10% **trong phần train cũ** làm validation theo thứ tự thời gian. Train dùng phần đầu; validation và test đọc nhãn đầy đủ, không đọc nhãn drop hoặc pseudo cache. Dùng validation MODA để chọn `tau_conf` và `tau_pos`, sau đó chạy lại cấu hình đã chọn với toàn bộ train và báo cáo test **một lần**.

```bash
python data_tools/tune_aabl_validation.py --dataset wildtrack --model mvdetr \
  --data-path ./Data/Wildtrack --drop 60 --val-ratio 0.1 \
  --tau-conf 0.3 0.4 0.5 --tau-pos 0.05 0.1 0.2 --gpu 0
```

Script chạy lưới kết hợp hai ngưỡng, ghi MODA/MODP từng điểm và lựa chọn theo MODA vào `validation_tuning/wildtrack_mvdetr/summary.json`. Có `--dry-run` để xem lệnh, `--output` để đổi thư mục kết quả, `--epochs` và `--seed` nếu cần. Cần dataset và nhãn drop đã chuẩn bị như mục 2. Script chỉ đánh giá validation; nếu ngắt giữa chừng, chạy lại cùng lệnh sẽ bỏ qua các điểm đã có kết quả.

Khi đã chọn ngưỡng, chạy thí nghiệm cuối trên train đầy đủ bằng `--brl_confuse_thr` và `--brl_pos_thr` (MVDet/MVDeTr/SHOT), hoặc `--model.brl_confuse_thr` và `--model.brl_pos_thr` (EarlyBird/TrackTacular). Mặc định `--val_ratio 0` và `--eval_split test` giữ cách chạy cũ. Với Lightning, hai tuỳ chọn tương ứng là `--data.init_args.val_ratio` và `--data.init_args.eval_split`.

Khai báo một lần trong terminal (đứng ở `original/`) trước khi chạy các cụm bên dưới:

```bash
export CUDA_VISIBLE_DEVICES=0
WT=$PWD/Data/Wildtrack
CACHE=$PWD/Data/pseudo_cache/wildtrack_yolo26s.json
DROP=60          # mức drop nhãn: 20 / 45 / 60
```

`--drop_mode` (EarlyBird/TrackTacular: `--data.init_args.drop_mode`) chọn kiểu drop khi `drop_ratio > 0`:
`instance` (mặc định, cụm 2–5) đọc `drop_XX/`, `frame` (cụm 6) đọc `frame_drop_XX/`.

Ghi chú:
- **AABL** trong code có tên là `brl`. Loss gốc: MVDet/SHOT = `mse`, MVDeTr/EarlyBird/TrackTacular = `focal`.
- Ở chế độ `instance`, cụm 4 và 5 mặc định chỉ giảm phạt nền theo pseudo label. Peak loss mặc định tắt và `pseudo_loss_weight` bằng 0.
- Để bật lại peak loss với trọng số cũ, thêm `--pseudo_peak_loss --pseudo_loss_weight 0.01` (MVDet/MVDeTr/SHOT) hoặc `--model.pseudo_no_peak_loss false --model.pseudo_loss_weight 0.01` (EarlyBird/TrackTacular). Khi dùng pseudo labels cho frame bị drop, cũng cần truyền hai tham số này vì trọng số áp dụng cho toàn bộ pseudo BEV loss.
- MVDet, MVDeTr, SHOT **tự test sau khi train**; kết quả nằm trong `logs/.../log.txt` (trong thư mục của model).
- EarlyBird, TrackTacular cần **chạy lệnh test riêng** (mục 5).

## 4. Lệnh train theo cụm ablation

### Cụm 1 — Full supervision + loss gốc

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio 0 --loss mse
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio 0 --loss focal
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio 0 --loss mse
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio 0 --model.heatmap_loss focal
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio 0 --model.heatmap_loss focal
```

### Cụm 2 — Partial supervision + loss gốc

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio $DROP --loss mse
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio $DROP --loss focal
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio $DROP --loss mse
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss focal
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss focal
```

### Cụm 3 — Partial supervision + AABL

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss brl
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss brl
```

### Cụm 4 — Partial supervision + pseudo (loss gốc)

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio $DROP --loss mse \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio $DROP --loss focal \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio $DROP --loss mse \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss focal \
    --data.init_args.pseudo_cache $CACHE --model.use_pseudo_labels true
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss focal \
    --data.init_args.pseudo_cache $CACHE --model.use_pseudo_labels true
```

### Cụm 5 — Partial supervision + pseudo + AABL

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio $DROP --loss brl \
    --use_pseudo_labels --pseudo_cache $CACHE
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss brl \
    --data.init_args.pseudo_cache $CACHE --model.use_pseudo_labels true
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --model.heatmap_loss brl \
    --data.init_args.pseudo_cache $CACHE --model.use_pseudo_labels true
```

### Cụm 6 — Frame-drop + loss gốc

Cần chạy bước 2a' trước. Mỗi frame còn lại có đủ nhãn (không có người bị thiếu nhãn), chỉ có tập train nhỏ đi.

```bash
bash run.sh mvdet  -d wildtrack --data_path $WT --drop_ratio $DROP --drop_mode frame --loss mse
bash run.sh mvdetr -d wildtrack --data_path $WT --drop_ratio $DROP --drop_mode frame --loss focal
bash run.sh shot   -d wildtrack --data_path $WT --drop_ratio $DROP --drop_mode frame --loss mse
bash run.sh earlybird fit -c configs/t_fit.yml -c configs/d_wildtrack.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --data.init_args.drop_mode frame \
    --model.heatmap_loss focal
bash run.sh tracktacular fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.data_dir $WT --data.init_args.drop_ratio $DROP --data.init_args.drop_mode frame \
    --model.heatmap_loss focal
```

Ghi chú:
- Log của MVDet/MVDeTr/SHOT nằm ở `logs/.../frame_drop_XX/...`. EarlyBird/TrackTacular ghi `drop_mode: frame` trong
  `config.yaml`.
- Số iteration mỗi epoch giảm theo tỉ lệ drop (cùng số epoch thì model được train ít bước hơn).
- TrackTacular dùng frame liền trước làm temporal context. Nếu frame đó bị drop, model coi frame hiện tại như frame
  đầu chuỗi (`pre_frame = frame`).

## 5. Test EarlyBird và TrackTacular

Mỗi lần train tạo một thư mục `lightning_logs/version_N/` (N tăng dần, nằm trong `models/EarlyBird/EarlyBird/` hoặc
`models/TrackTacular/WorldTrack/`) chứa `config.yaml` và `checkpoints/last.ckpt`.
Luôn test **`last.ckpt`** (không dùng checkpoint có `val_loss` tốt nhất, vì tập val trùng tập test).
Đường dẫn bên dưới tính từ thư mục của model, vì `run.sh` tự `cd` vào đó.

```bash
N=0   # số version của lần train cần test

bash run.sh earlybird test \
    -c lightning_logs/version_$N/config.yaml \
    --ckpt_path lightning_logs/version_$N/checkpoints/last.ckpt

bash run.sh tracktacular test \
    -c lightning_logs/version_$N/config.yaml \
    --ckpt_path lightning_logs/version_$N/checkpoints/last.ckpt
```

Mẹo: ghi lại version ứng với từng cụm ngay sau khi train, hoặc mở `config.yaml` để xem `drop_ratio`, `heatmap_loss`, `use_pseudo_labels`.

## 6. Dùng MultiviewX

Thay `wildtrack` → `multiviewx` ở mọi chỗ:
- Bước 2: `-d MultiviewX`, `--dataset multiviewx`, `--data_root ./Data/MultiviewX`, cache `multiviewx_yolo26s.json`.
- Bước 3: `WT=$PWD/Data/MultiviewX`, `CACHE=$PWD/Data/pseudo_cache/multiviewx_yolo26s.json`.
- MVDet/MVDeTr/SHOT: `-d multiviewx`. EarlyBird/TrackTacular: `-c configs/d_multiviewx.yml`.

## 7. Dùng WaveTrackNew (5 camera, tự gán nhãn)

WaveTrackNew có `Cam1..Cam5`, calibration trong `calibrations/calibration.json` (K, R, `tvec_m` theo mét, ảnh đã khử méo)
và lưới BEV 7.82 × 6.02 m ô 2.5 cm (313 × 241 ô, đệm thành 320 × 248 để chia hết cho 8, điều kiện của world encoder `deform_trans` trong MVDeTr). Cả 5 mô hình nhận
`wavetrack` như một dataset: `-d wavetrack` (MVDet/MVDeTr/SHOT), `-c configs/d_wavetrack.yml` (EarlyBird/TrackTacular).

**a. Chuẩn hoá dataset** (chạy 1 lần; không sửa dataset gốc). Nhiều nhãn chỉ có `position_m` mà `positionID = null`, và
`annotations_positions/` có file `*.review-backup`, `review_log.jsonl`; tool này điền `positionID = col + row * 313`
(`col, row = round(position_m / 0.025)`), bỏ các file lạ, symlink ảnh:

```bash
python data_tools/prepare_wavetrack.py --src F:	hesis_dataset\WaveTrackNew --dst ./Data/WaveTrackNew
```

Tên thư mục đích phải chứa `wavetrack` (EarlyBird/TrackTacular dựa vào tên này). Sau đó dùng các bước 2a/2a'/2b với
`-d WaveTrackNew`, `--dataset wavetrack`, cache `wavetrack_yolo26s.json`, hoặc chạy thẳng:

```bash
bash run_experiments.sh --dataset wavetrack --data-path $PWD/Data/WaveTrackNew --pseudo both
```

Chi tiết quy ước:
- Frame id là 0, 30, ..., 26070 (870 frame). **WaveTrack chia train/test 80/20** (Wildtrack/MultiviewX vẫn 90/10): tỉ lệ nằm
  ở `train_ratio` của lớp dataset, và `num_frame = 26071` đặt mốc cắt giữa id 20850 và 20880, cho **696 frame train,
  174 frame test**, dùng đủ cả 870 frame. Số frame train chẵn là điều kiện của `RandomPairSampler` (EarlyBird).
- Nhãn drop phụ thuộc mốc chia train/test (MVDet/MVDeTr/SHOT nạp nhãn drop cả cho tập test), nên
  `simulate_dropped_annotations.py` tự lấy đúng tỉ lệ theo dataset, và `run_experiments.sh` / notebook xoá rồi sinh lại các
  thư mục `drop_*` đã sinh với mốc khác (đọc `train_cutoff_frame_id` trong `stats.json`).
- Camera WaveTrack dùng quy ước OpenCV (độ sâu dương, Z hướng lên), khác MultiviewX (độ sâu âm). Vì vậy
  `d_wavetrack.yml` dùng `depth` dương và không đặt `z_sign: -1`. SHOT dùng `depth_margin = 0.1` m.
- TrackTacular dùng `frame_step = 30` (khoảng cách giữa hai frame liên tiếp).
- Kiểm tra hình học: chiếu `position_m` về ảnh rơi cách đáy bbox khoảng 10-28 px (trung vị theo camera), không có điểm nào
  nằm sau camera.

## 8. Notebook Kaggle

`kaggle_train.ipynb`: ô đầu chọn dataset + đường dẫn, model, mức drop (0 = full), cấu hình (loss orig/aabl,
pseudo on/off), epoch, seed, lưu weight. Các ô sau tự lấy mã, cài venv, chuẩn bị dataset, sinh nhãn drop và pseudo cache,
chạy `run_experiments.sh --collect`, rồi gom log.txt / test / weight / config và bảng `summary.csv` vào
`/kaggle/working/output`. Cần Internet + GPU; mã phải có thay đổi WaveTrack (push nhánh hoặc attach làm dataset).
Ô đầu cũng chọn biến thể backbone cho từng model (`BACKBONES`) và tham số BEVNet (`BEVNET_*`).

## 9. BEVNet (detector của realtime demo)

`models/BEVNet`: ResNet-18 → chiếu `grid_sample` từng camera lên lưới BEV theo calibration → gộp mean/max qua các camera
→ head dilated → heatmap người (focal loss kiểu CenterNet), kèm head foot/head trên ảnh từng camera (`--aux_view 1`).
Mô hình, hình học camera và định dạng checkpoint giống hệt `MVPD_Demo` (cùng tên tham số), nên checkpoint train ở đây
chạy thẳng trong demo.

```bash
bash run.sh bevnet -d wavetrack --data_path $WT                                   # backbone gốc
bash run.sh bevnet -d wavetrack --data_path $WT --backbone l3 \
    --init /path/MVPD_Demo/checkpoints/wavetrack_best.pt --multiscale 0.667,0.8,0.875,1   # biến thể nhanh, fine-tune
bash run_experiments.sh --models bevnet --backbones orig,l3 --drops 0,45 --losses orig -- --init /path/wavetrack_best.pt
```

- Split và nhãn drop như các model khác (`--drop_ratio`, `--drop_mode`); chỉ có loss `orig` (focal), không pseudo-label.
- Test in `moda: …%, modp: …%, precision: …%, recall: …%` (ghép Hungarian trong 0.5 m trên split test).
- Lưu `logs/<dataset>/<drop>/focal/<backbone>/<thời gian>/bevnet_<dataset>[_<backbone>].pt`: copy vào
  `MVPD_Demo/checkpoints`. Demo đọc biến thể backbone (`model_config.backbone`) và dataset của checkpoint.
- `--init` nạp mọi tensor khớp tên + kích thước (vd. biến thể `l3` lấy stem/layer1-3 và head từ checkpoint gốc; chỉ
  `reduce` và `aux_head` khởi tạo mới). `--multiscale` train với các kích thước ảnh nhỏ hơn mà demo cho chọn.

## 10. Biến thể backbone

`orig` (mặc định) giữ nguyên kiến trúc gốc: lệnh train và tag không đổi. Các biến thể khác là run riêng, tag thêm
`-<tên>` sau tên model (vd. `wildtrack_mvdet-l3_full_orig_nopl`).

| Model | Tham số | Biến thể |
|---|---|---|
| MVDet, MVDeTr, SHOT, BEVNet | `--backbone` | `l4nodil`, `s16`, `l3`, `l3s16` |
| EarlyBird, TrackTacular | `--model.encoder_name` (`run_experiments.sh --backbones`) | `res34`, `res50`, `res101`, `effb0`, `effb4`, `swint` (= `swin_t`) |

Biến thể trunk ResNet-18 (thời gian backbone, 5 camera 960×544, FP16):

| Tên | Thay đổi | Thời gian |
|---|---|---|
| `orig` | layer3 dilation 2 + layer4 dilation 4, stride 8 | ~64 ms |
| `l4nodil` | layer4 stride 2, không dilation (stride 16) | ~35 ms |
| `s16` | layer3 stride 2, layer4 dilation 2 (stride 16) | ~27 ms |
| `l3` | bỏ layer4, stride 8 | ~28 ms |
| `l3s16` | bỏ layer4, stride 16 | ~18 ms |

Với MVDet/MVDeTr/SHOT (`multiview_detector/models/backbone_variants.py`), đầu ra của biến thể vẫn là 512 kênh ở đúng
kích thước stride 8 của bản gốc (stride 16 được nội suy lên; bỏ layer4 thì thêm conv 1×1 256→512), nên mọi lớp sau
backbone giữ nguyên. Trọng số ImageNet của các layer còn lại vẫn được dùng. BEVNet dùng trực tiếp 256 kênh của layer3.

```bash
bash run.sh mvdet -d wildtrack --data_path $WT --loss mse --backbone l3
bash run_experiments.sh --models mvdet,shot,earlybird --backbones orig,l3,res34   # tổ hợp không hợp lệ tự bỏ qua
```
