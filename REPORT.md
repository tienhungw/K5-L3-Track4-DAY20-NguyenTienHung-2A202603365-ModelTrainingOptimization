# Nguyễn Tiến Hưng - 2A202603365 · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán:** phát hiện đồ bảo hộ (PPE) trên công trường, 12 lớp (`helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`). Model `yolo26n.pt` (2,4 M tham số, pretrained COCO), Ultralytics 8.4.226.
- **Dữ liệu:** `construction-ppe` của Ultralytics (1.000 ảnh, 14.863 box, **CC BY 4.0**, Ultralytics team, 11/2026). Chia lại bằng `tools/prepare_data.py --source construction-ppe` (seed 0) thành **600 / 200 / 200** ảnh (train / val / test), tương ứng 8.872 / 2.994 / 2.997 box.
- **Rò rỉ:** tên ảnh là hash, không có mã video/buổi chụp nên không chia theo nhóm được; tôi kiểm SHA-256 cả 1.000 ảnh: **0 ảnh trùng nội dung** giữa các split. Ảnh gần trùng (cùng cảnh, khác góc) vẫn có thể có, xem mục 8.
- **Metric:** chính là **mAP50-95 trên val**; phụ là **recall** (mean over classes, ở ngưỡng F1 tối ưu của Ultralytics).
- **Người dùng:** cán bộ an toàn công trường dùng camera để cảnh báo công nhân thiếu PPE. Với họ, **bỏ sót** (không thấy người thiếu mũ/kính) đắt hơn báo nhầm (một cảnh báo thừa chỉ tốn vài giây kiểm tra), nên tôi theo dõi recall song song với mAP.

## 2. Baseline

- `yolo26n.pt`, **10 epoch, imgsz 320, batch 16**, `optimizer=AdamW lr0=0.002` (log: `optimizer: AdamW(lr=0.002, momentum=0.937)`, weight decay 0.0005), warmup 3 epoch, lịch linear mặc định (`lrf=0.01`). **LR đỉnh thật sự là 0.00159** ở epoch 3 (cột `lr/pg0` trong `results.csv`), không phải 0.002, vì lịch linear đã giảm trong lúc warmup; LR cuối là 0.00022.
- **Thiết bị:** laptop CPU Intel i5-1135G7 (4 nhân, 7,7 GB RAM), không có GPU CUDA. Một epoch ở imgsz 416 đo được 6,4 phút (`runs/probe_s0`, 1 epoch, chỉ để đo giờ), nên tôi chọn **imgsz 320 và 10 epoch** (~24 phút/run) để chạy đủ baseline, 3 kỹ thuật và seed ghép cặp (6 run) trong một buổi. Đây là quyết định ngân sách, không phải cấu hình tối ưu.
- **Kết quả val (`base_s0`, 24,4 phút):** mAP50-95 **0.313**, mAP50 0.512, precision 0.759, recall 0.481.

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=10 imgsz=320 batch=16 workers=4 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong base_s0](runs/base_s0/n20_curves.png)

- **Chưa hội tụ / underfit, không overfit.** Train box loss giảm đều 2.03 → 1.67, val box loss giảm 3.47 → 1.63 và chưa phẳng; mAP50-95 còn tăng đến epoch cuối (0.307 → 0.311 → 0.314). Không có dấu hiệu val loss đi lên. `plots.py`: *"best mAP in the last 2 epochs … more epochs may still pay a little"*.
- **LR tắt quá sớm.** Lịch linear kéo LR từ đỉnh 0.00159 xuống 0.00022 ngay trong 7 epoch sau warmup; phần lớn ngân sách 10 epoch được chạy ở LR thấp trong khi model còn đang học.
- **Mosaic tắt hoàn toàn.** `close_mosaic=10` mặc định với `epochs=10` nên log in `Closing dataloader mosaic` trước epoch 1: baseline train không có mosaic.
- **Ảnh sai trên val** (`val_batch0`, trái: dự đoán, phải: nhãn):

| Dự đoán base_s0 | Nhãn |
|---|---|
| ![](figures/base_s0_val_pred.jpg) | ![](figures/base_s0_val_labels.jpg) |

  - `no_goggle` **AP = 0, recall 0** (68 box trên val); `goggles` AP 0.109. Đây là vùng mắt, vài pixel ở 320 px: model gần như không thấy.
  - `no_gloves` AP 0.162, recall 0.255: bàn tay nhỏ và hay bị nhầm với `gloves` (ảnh hàng 1 cột 2 và hàng 3 cột 1: tay trần được dự đoán `gloves`/`no_gloves` lẫn lộn).
  - Báo nhầm `forklift` trên cuộn cáp (hàng 3 cột 4) và máy cưa (hàng 4 cột 4): vật kim loại lớn có khung.
  - Lớp vật lớn thì tốt: `Person` AP 0.623, `vest` 0.487, `forklift` 0.442.
  - **Ma trận nhầm lẫn (chuẩn hoá theo nhãn thật):** lỗi chủ yếu là **bỏ sót** (dự đoán thành background): `no_goggle` 100%, `no_gloves` 48%, `no_helmet` 41%, `helmet` 36%, trong khi `Person` chỉ 6% và `forklift` 4%. Nhầm giữa cặp lớp "có / không có" ít hơn nhiều: `no_boots`→`boots` 16%, `no_gloves`→`gloves` 10%, `no_helmet`→`helmet` 9%. Nghĩa là vấn đề chính là *không thấy vật nhỏ*, không phải *phân biệt sai*.

![Ma trận nhầm lẫn chuẩn hoá của base_s0 trên val](figures/base_s0_confusion.png)
- **Giả thuyết kiểm được:**
  - **H1 (lịch LR):** giữ LR ở đỉnh lâu hơn rồi mới giảm (WSD) sẽ tăng mAP trong cùng 10 epoch vì model đang underfit.
  - **H2 (LR quá thấp):** với ngân sách ngắn, `lr0=0.004` học nhanh hơn `0.002`, mAP cao hơn.
  - **H3 (đặc trưng pretrained):** với 600 ảnh, fine-tune toàn bộ ngay từ đầu làm xáo trộn backbone; đóng băng 10 layer đầu trong 3 epoch rồi mở (LP-FT) sẽ giữ đặc trưng tốt hơn.
  - **H4 (độ phân giải):** vật nhỏ (`goggles`, `no_goggle`, `gloves`) mất chi tiết ở 320; imgsz 416 sẽ tăng AP của các lớp này.

## 4. Thí nghiệm

Metric chính: **val mAP50-95**. Metric phụ: **val recall**. Mọi run: `yolo26n.pt`, 10 epoch, imgsz 320, batch 16, AdamW, CPU. Mỗi kỹ thuật đổi **một** yếu tố so với baseline cùng seed. Cột "Phút" là thời gian thật trên laptop. Các run `lr4_s0`, `lpft_s0` và từ `base_s1` trở đi chậm hơn vì máy có chương trình khác chạy song song (trình duyệt), **không phải** vì kỹ thuật tốn hơn: cùng cấu hình `base`, `base_s0` mất 24,4 phút còn `base_s1` mất 47,2 phút (epoch đầu của `base_s1` chỉ 2,4 phút, các epoch sau chậm dần khi tải máy tăng).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | val mAP50-95 | val recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — (AdamW lr0 0.002, lịch linear) | — | 0.313 | 0.481 | 24.4 | mốc |
| wsd_s0 | `--schedule wsd --decay 0.2` | H1: LR tắt quá sớm | 0.307 | 0.480 | 22.6 | −0.006; không giúp ở seed 0, mAP còn đang tăng khi hết run |
| lr4_s0 | `lr0=0.004` | H2: LR quá thấp | 0.305 | 0.467 | 44.5 | −0.007; LR không phải nút thắt |
| lpft_s0 | `--lpft 3 --freeze-layers 10` | H3: fine-tune toàn bộ làm hỏng đặc trưng | 0.273 | 0.420 | 56.1 | −0.040; rõ ràng tệ hơn |
| base_s1 | — (seed 1) | — | 0.310 | 0.474 | 47.2 | mốc seed 1 |
| wsd_s1 | `--schedule wsd --decay 0.2` (seed 1) | H1 | 0.308 | 0.469 | 30.8 | −0.002 so với base_s1; cùng hướng với seed 0 |

Không chạy H4 (`imgsz=416`): một epoch ở 416 tốn 6,4 phút so với ~2,4 phút ở 320, không đủ giờ để chạy cả seed ghép cặp trước hạn nộp. H4 để ở mục 8.

![Đường cong 4 run seed 0](figures/curves_s0.png)

**Vì sao không có tác dụng** (đọc từ đường cong ở trên):

- **WSD (H1):** LR giữ 0.002 đến hết epoch 9, nhưng với `decay 0.2` của 10 epoch thì pha giảm chỉ còn 2 epoch, và LR cuối (0.0006) vẫn cao gấp 3 lần LR cuối của baseline (0.0002). Train loss ở pha LR cao dao động (1.85 ↔ 1.81 ↔ 1.86), mAP chỉ bật lên khi LR giảm (+0.012 trong 2 epoch cuối). WSD "thu hoạch" ở pha cool-down; ở 10 epoch pha này quá ngắn. Giả thuyết H1 **không được xác nhận** ở ngân sách này, nhưng đường cong còn đang lên nên không loại được ở ngân sách dài hơn.
- **lr0 0.004 (H2):** LR đỉnh thật là 0.0032. Train loss cao hơn baseline suốt 9 epoch đầu (vd. epoch 4: 1.95 so với 1.81) và chỉ đuổi kịp khi LR đã giảm. LR to hơn làm cập nhật ồn hơn chứ không học nhanh hơn: **LR không phải nút thắt**, ít nhất ở dải 0.002–0.004.
- **LP-FT (H3):** giai đoạn 1 (3 epoch, 10 layer đầu đóng băng) chỉ đạt 0.207 (baseline sau 3 epoch: 0.221). Giai đoạn 2 của `tools/train.py` mở băng **và** dùng `lr0 × 0.1 = 0.0002`, không warmup, rồi lịch linear giảm tiếp về gần 0 (LR thật 0.0002 → 0.00003 theo `lr/pg0`): LR quá nhỏ nên mAP đứng ở 0.27 dù val loss thấp nhất. Kết luận đúng mức: *LP-FT như cấu hình trong bộ công cụ* tệ hơn; vì giai đoạn 2 đổi cả LR, run này không tách riêng được tác động của việc đóng băng. Dữ liệu construction-ppe khác xa COCO (lớp `no_*` không có trong COCO), nên giữ nguyên backbone COCO cũng không có lợi rõ ràng.
- **Chi phí:** 6 run trong bảng tốn tổng 225,6 phút (≈ 3,8 giờ) CPU, cộng 7 phút đo giờ (`probe_s0`) và ~1 phút đo test; không kỹ thuật nào nhanh hơn baseline trên cùng tải máy.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

`wsd` là kỹ thuật có val mAP50-95 cao nhất trong ba kỹ thuật ở seed 0 (0.307 so với 0.305 và 0.273), nên được chọn **trên val** để chạy seed thứ hai. Nó vẫn thấp hơn baseline ở seed 0; seed 1 để xem đó là may rủi hay thật.

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.3128  B 0.3072  B-A -0.0057
  seed 1:  A 0.3102  B 0.3078  B-A -0.0024
mean B-A -0.0040   [min, max] of 2 paired differences [-0.0057, -0.0024] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B worse

$ python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.4813  B 0.4799  B-A -0.0014
  seed 1:  A 0.4745  B 0.4685  B-A -0.0060
mean B-A -0.0037   [min, max] of 2 paired differences [-0.0060, -0.0014] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B worse
```

- **Đọc đúng mức:** cả hai cặp cùng dấu âm, khoảng [−0.0057, −0.0024] **không cắt 0**, nên *hướng* là WSD kém baseline một chút trên mAP50-95. Nhưng với 2 seed, p = 0.5 là giá trị nhỏ nhất có thể: đây là **hướng nhất quán, không phải bằng chứng**. Độ lớn (~0.004) chỉ lớn hơn chút ít so với dao động giữa hai seed của chính baseline (0.3128 vs 0.3102, chênh 0.0026).
- **Metric phụ:** recall cũng giảm ở cả hai seed (trung bình −0.0037), nên WSD không đổi mAP lấy recall; nó kém nhẹ trên cả hai.
- **Kết luận:** ở ngân sách 10 epoch, imgsz 320, **không kỹ thuật nào trong ba kỹ thuật cải thiện baseline**. Nếu triển khai ngay, tôi sẽ dùng cấu hình `base`. Tôi vẫn giữ `wsd` là cấu hình chốt để đo test vì quyết định đó được khoá trên val ở seed 0 trước khi có seed 1; hai cấu hình chênh nhau chưa tới 0.006 trên val nên số test của `wsd_s0` vẫn là ước lượng hợp lý cho cả hai.

![val mAP50-95 từng run](runs/val_bars.png)

## 6. Ngưỡng

- Chọn trên **val** của run chốt `wsd_s0` bằng `tools/calibrate.py`, trước khi chạm test.
- **Quy tắc: recall ≥ 0.54, lấy ngưỡng cao nhất còn đạt.** Lý do: người dùng ở mục 1 là cán bộ an toàn, bỏ sót đắt hơn báo nhầm, nên tôi ưu tiên recall. Tôi thử mục tiêu 0.6 trước: **không đạt ở bất kỳ ngưỡng nào ≥ 0.05** (recall tối đa 0.572 ở ngưỡng 0.05 với precision chỉ 0.34). Đường P/R trên val cho thấy dưới ~0.11 precision sụp nhanh (0.57 → 0.34) mà recall chỉ thêm 0.03, nên tôi chốt mục tiêu 0.54, điểm "gãy" của đường cong.
- **Ngưỡng chốt 0.11:** precision 0.567, recall 0.542 (val). Mặc định thư viện 0.25: precision 0.752, recall 0.493. Ngưỡng F1 tối đa là 0.26 (P 0.76, R 0.49), gần như trùng mặc định.
- Người dùng nên dùng **0.11** nếu có người xem lại cảnh báo: khoảng 43% dự đoán là báo nhầm (so với ~25% ở 0.25) để đổi lấy thêm ~5 điểm recall. Nếu cảnh báo tự động không có người lọc thì 0.25 hợp lý hơn. Lưu ý recall ở đây là trung bình 12 lớp; lớp khó như `no_goggle` (recall 0 ở baseline) không được cứu bằng cách hạ ngưỡng.

![Precision / recall theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

## 7. Test (một lần)

- **Model:** `wsd_s0` (`runs/wsd_s0/weights/best.pt`, epoch 10), **ngưỡng 0.1101** khoá trên val trong `runs/wsd_s0/threshold.json`.
- **Số lượt test: 1 lần** theo `runs/TEST_LOG.txt` (`2026-12-04 20:49:52  wsd_s0  threshold=0.1101`).

```bash
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
```

| Tập | mAP50-95 | mAP50 | Precision @0.11 | Recall @0.11 |
|---|---:|---:|---:|---:|
| val (200 ảnh) | 0.307 | 0.518 | 0.567 | 0.542 |
| **test (200 ảnh)** | **0.327** | **0.536** | **0.530** | **0.560** |

- Test **cao hơn** val 0.020 mAP50-95. Đây không phải dấu hiệu tốt hơn thật: hai tập cùng nguồn, cùng phân phối, mỗi tập 200 ảnh, nên chênh vài phần trăm là dao động mẫu (ví dụ test có ít `no_boots` hơn: 124 box so với 155 ở val, và nhiều `no_helmet` hơn: 177 so với 135). Điều quan trọng là test **không tụt** so với val, tức là việc chọn kỹ thuật và ngưỡng trên val không làm số val lạc quan rõ rệt.
- Ở ngưỡng 0.11, test có precision thấp hơn (0.530) và recall cao hơn (0.560) so với val: trade-off của ngưỡng giữ đúng hướng. Mục tiêu recall 0.54 đặt trên val vẫn đạt trên test.

## 8. Hạn chế và bước tiếp

- **Ngân sách rất nhỏ:** 10 epoch, imgsz 320, trên CPU laptop. Mọi run vẫn đang tăng mAP ở epoch cuối, nên kết luận chỉ đúng cho *ngân sách này*; xếp hạng kỹ thuật có thể đổi ở 30–60 epoch (nhất là WSD, vốn cần pha cool-down dài hơn).
- **Ít seed:** 2 seed ghép cặp cho base và wsd, 1 seed cho lr4 và lpft. Các kỹ thuật bị loại ở seed 0 chỉ dựa trên một run; với lpft (−0.040) khoảng cách đủ lớn, với lr4 (−0.007) thì không.
- **Val nhỏ và đã dùng nhiều lần:** 200 ảnh, dùng để chọn kỹ thuật và ngưỡng, nên số val lạc quan nhẹ; test 200 ảnh chỉ đo một lần.
- **Một nguồn dữ liệu, có ảnh sinh:** construction-ppe gồm ảnh thật và ảnh generated; không có mã cảnh nên không chia theo nhóm được, có thể còn ảnh gần trùng giữa split. Cần ảnh từ camera công trường thật để đánh giá triển khai.
- **LP-FT bị gộp hai thay đổi** (đóng băng + LR giai đoạn 2 nhỏ 10 lần); cần thêm run `--ft-lr-mult 1.0` để tách.
- **Thời gian không so được giữa run** do máy có tải khác chạy song song.
- **Có thêm 20 giờ GPU**, tôi làm theo thứ tự: (1) **imgsz 640** (H4: vật nhỏ `goggles`, `no_goggle`, `gloves` là lỗi lớn nhất), (2) 50–60 epoch với `close_mosaic=10` để mosaic thực sự được dùng, (3) chạy lại base vs wsd ở ngân sách đó với 5 seed để có CI bootstrap, (4) thử `yolo26s`. **Có thêm 500 ảnh có nhãn**, tôi ưu tiên ảnh cận cảnh mắt/tay (kính, găng) vì `no_goggle` và `no_gloves` là hai lớp tệ nhất, rồi vẽ learning curve (mAP theo số ảnh train) để biết thêm dữ liệu còn lợi bao nhiêu.

## 9. Cách chạy lại

Thiết bị: Windows 11, Intel i5-1135G7 (CPU, 4 nhân), 7,7 GB RAM, Python 3.12.5, torch 2.15.0+cpu, ultralytics 8.4.226 (`run.json` mỗi run ghi lại phiên bản và git hash). Không có mã tự viết ngoài `tools/` của đề; mỗi lệnh dưới đây chạy từ thư mục gốc repo.

```bash
py -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt   # Windows; macOS/Linux: python3 -m venv .venv
python tools/prepare_data.py --source construction-ppe        # 600/200/200, seed 0
C="data=data/construction-ppe/data.yaml epochs=10 imgsz=320 batch=16 workers=4 optimizer=AdamW"

# baseline + 3 kỹ thuật (seed 0)
python tools/train.py --name base_s0 $C lr0=0.002 seed=0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 $C lr0=0.002 seed=0
python tools/train.py --name lr4_s0 $C lr0=0.004 seed=0
python tools/train.py --name lpft_s0 --lpft 3 --freeze-layers 10 $C lr0=0.002 seed=0
# seed 1 cho baseline và cấu hình chốt
python tools/train.py --name base_s1 $C lr0=0.002 seed=1
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 $C lr0=0.002 seed=1

# đo val (base_s0 thêm --preview để có ảnh lỗi), vẽ hình
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
for r in wsd_s0 lr4_s0 lpft_s0 base_s1 wsd_s1; do python tools/evaluate.py runs/$r --data data/construction-ppe/data.yaml; done
python tools/plots.py runs/base_s0
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/lr4_s0 runs/lpft_s0 --out figures/curves_s0.png
python tools/plots.py runs/base_s0 runs/base_s1 runs/wsd_s0 runs/wsd_s1 runs/lr4_s0 runs/lpft_s0 --bars --out runs/val_bars.png

# so sánh ghép cặp, ngưỡng trên val, test một lần
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/calibrate.py runs/wsd_s0 --rule recall --target 0.54
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```

Trên CPU, chạy `train.py` với `device=cpu` là mặc định khi không có CUDA/MPS. Với `deterministic=True` (mặc định Ultralytics), chạy lại trên CPU cùng phiên bản cho số rất gần; trên GPU số có thể lệch ở chữ số thứ ba.
