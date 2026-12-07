# WO-40 PRECOMMIT (locked before any best-val AUROC, melanoma rate, or new regression coefficient is read)

Written before GPU mục 1 and before CPU mục 2–4 numbers. Copied from WO-40 mục 1–4. Do not edit after sha256.

## Mục 1. Checkpoint best-val của model một encoder qua gate (GPU, ưu tiên cao nhất)
- Với 10 checkpoint `best-XX.ckpt`: dựng BottleneckLit như eval_only.py (cfg từ `runs/stage2/<tag>/config.json`, pretrained=False), forward bằng `r5_common.eval_isic(..., mode="full")`, ghi vào `~/midl_rev/wo40/runs_bestval/<tag>/`. Không ghi đè gì trong `~/midl_rev/wo17/`.
- Cùng code, forward lại `last.ckpt` của 2 run (λ=2 s42, λ=0 s42) trên cùng node và so với feature đã lưu: AUROC lệch quá 1e-3 thì DỪNG (kiểm tra node, như WO-07/17).
- Báo cho từng run: epoch best, epoch last (39), val/acc ở best và last (từ metrics.csv), ID balanced accuracy, V1 (heldout_probe như WO-17), và Mahalanobis, kNN-50, cosine, MSP, Energy trên pad_heldout, Fitzpatrick17k, MED-NODE, SD-198, SCIN.
- Gate ở best-val tính lại từ ID balanced accuracy của chính checkpoint best: "meets 0.528, n/5". Nếu một seed ở best-val < 0.528 thì vẫn báo, tách cột.
- Rule A cho λ=2 trên 5 tập, cùng bootstrap như stage2_bootstrap.json; thêm khoảng t theo seed (n−1 df) như WO-17. Hiệu cặp λ2−λ0 theo seed ở best-val (AUROC 5 tập và ID bal acc), khoảng t như stage2_paired_delta.csv.
- Hiệu last − best theo seed cho pad_heldout và Fitzpatrick17k.
- Đọc kết quả (khóa trước): "đảo ở best-val" nếu Rule A đạt trên pad_heldout tại λ=2. Báo verdict cho cả 5 tập. Nếu best-epoch = 39 ở một seed thì ghi rõ best = last cho seed đó. Không đổi monitor (val/acc), không chọn lại checkpoint theo balanced accuracy.

## Mục 2. Melanoma→nevus và hệ quả lâm sàng trên model qua gate (CPU, từ feature)
Trên 10 run stage 2, ở checkpoint last (feature đã lưu) và ở best-val (feature của mục 1):
- Ngưỡng τ = percentile 95 của điểm Mahalanobis trên isic_val của từng run (cách của clinical_t1last và WO-07). Chấp nhận là ID nếu điểm ≤ τ.
- Fitzpatrick17k và SD-198, ảnh ác tính MEL, BCC, SCC, AK (label map như clinical_t1last): tỉ lệ được chấp nhận và tỉ lệ dự đoán NV với p_NV > 0.9. MEL theo skin type cho Fitzpatrick17k như WO-07 (nhóm nhỏ, chỉ in).
- Khoảng: in cả hai loại để so được với bài: (i) khoảng như clinical_t1last (cùng code), (ii) Wilson như WO-07.
- pad_heldout toàn bộ: tỉ lệ chấp nhận với ngưỡng percentile 95 trên ISIC test (bài in 91.1% → 96.1% cho model hai encoder).
- Đọc từ summary.json, không tính lại: zero-shot balanced accuracy 6 lớp trên pad_heldout (`xfer_pad_heldout_6class`) và ECE trên pad_heldout, ở λ 0 và 2. Nếu mục 1 có summary best-val thì đọc thêm ở best-val.
- Bảng cuối: model hai encoder (dưới gate) và model một encoder (qua gate) cạnh nhau, ghi gate ở mỗi cột.

## Mục 3. Hệ số label shift trên pad_heldout: vì sao 79 run và 6 ô ngược dấu (CPU, chỉ từ pool.csv và summary đã lưu)
Không chọn phiên bản "đúng". Chạy đủ các biến thể khóa dưới đây, cùng mô hình OLS AUROC ~ shift_level + leakage (+ recipe nếu có nhiều recipe), cho 4 tập (Fitzpatrick17k, MED-NODE, SD-198, pad_heldout):
- R0: đúng bảng in. 79 run (Table1 35, R1 29, A4 15), leakage = probe pad_full (`leakage` trong pool.csv), có recipe, wild cluster bootstrap Webb theo 16 ô (recipe, λ, shift), 2000 lần, rng 20261005.
- R1: như R0 nhưng bỏ các run λ=0 (Table1 λ0 và A4 λ0, 10 run; λ=0 thì adversary tắt mà vẫn mã shift=1). Còn 69 run.
- R2: chỉ R1 (29 run, 6 ô), shift + leakage, không recipe (bản WO-08).
- R3: chỉ R1, chỉ shift.
- R4: như R0 nhưng leakage = probe held-out (V1, cùng định nghĩa Table 1) thay cho pad_full, nếu V1 có cho đủ 79 run. Thiếu run nào thì "not run: V1 missing for <tags>", không ước lượng.
- R5: như R2 nhưng leakage = trong lớp (c) của WO-21 (cột c_within), nếu có cho đủ 29 run; thiếu thì "not run".
Với mỗi biến thể và mỗi tập: n run, số cluster, hệ số shift, hệ số leakage, CI bằng (i) Webb theo ô, (ii) pairs bootstrap với 5 seed làm cluster (như WO-08). VIF shift|leakage. Thêm bảng mô tả: trung bình AUROC pad_heldout và leakage của từng ô trong pool (16 ô), để thấy các run λ=0 nằm ở đâu.
Ghi rõ trong REPORT.md: hệ số shift chỉ được xác định từ 6 ô của R1; các run khác chỉ đổi độ dốc leakage; n nhỏ; Webb trên 6 cluster không đáng tin. Không viết "label shift gây ra".

## Mục 4. Leakage trong lớp của model qua gate (CPU, từ feature)
Tính (c) within-class leakage bằng đúng code wo21_slices.py (probe held-out, không all-PAD), cùng (a) unweighted và (b) class-balanced, cho 10 run stage 2 ở last, và ở best-val nếu mục 1 xong. Chỉ in, cạnh hàng r12 prior100 của slice1.csv (0.7467 / 0.6175 / 0.6185) để so mức. Đây là số tham chiếu cho WO-41; không suy ra cơ chế.
