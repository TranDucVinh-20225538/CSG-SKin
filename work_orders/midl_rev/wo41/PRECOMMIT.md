# WO-41 PRECOMMIT (locked before any train job)

Written before submit. Includes WO-40 supplement: save+forward epoch 9/19/29. Do not edit after sha256.

## Thứ tự ưu tiên (đã đổi trước khi băm sha)
**C → A → B → D** (không còn A → B → C → D).

Lý do đổi: WO-40 cho thấy kết luận đảo/không đảo của model một encoder phụ thuộc checkpoint (đảo ở last/epoch 39, không đảo ở best-val epoch 4–17). Cần biết trước tiên config qua ngưỡng thứ hai **s07** có lặp lại trên ISIC→PAD hay không, kèm bảng mô tả theo epoch 9/19/29/best/39 (last). Các phần A/B/D giữ nguyên nội dung; chỉ đổi thứ tự submit.

Hạn báo cáo: 22:00 ngày 8/12 (giờ Việt Nam). Cell nào chưa đủ 5 seed ghi **partial**, không gộp vào bảng chính. Mỗi khi đủ 5 seed của một cell: dán bảng tạm theo epoch 9/19/29/best/39 (ID bal acc, gate, Mahalanobis 5 tập).

## Extra checkpoints (WO-40 follow-up; all parts A–D)
- Every run saves `epoch-09.ckpt`, `epoch-19.ckpt`, `epoch-29.ckpt` in addition to `best-*.ckpt` and `last.ckpt` (epoch 39 = last).
- After train, forward best, last, and epoch-09/19/29 with the same eval code; report Mahalanobis AUROC on 5–6 panels, ID bal acc, gate, by epoch, per run.
- Descriptive only: primary checkpoint remains **last**; do not pick a checkpoint by AUROC.
- Estimate +~0.3 GPU-h per run for the three extra forwards. No added runs.
- 2 process/GPU allowed if a 1-epoch trial is not >1.6× slower than 1 process/GPU; else stay 1 process/GPU. Cap: ≤2 GPU / 48 CPU total (do not scancel other jobs).

## Phần C. Config qua gate thứ hai, ISIC→PAD (10 run) — ưu tiên 1
- Theo đúng luật chọn của WO-17 (V1 thấp nhất trong các config qua screen), config kế tiếp sau s09 là s07: gw_lr30_d1, K16, recipe p8 (screen V1 0.5113, ID 0.5844). Lấy config từ `runs/screen/single_effb3_k16_gw_lr30_d1_ladv2_s42_recp8/config.json`, không chỉnh.
- λ ∈ {0, 2} × 5 seed, hai stream như WO-17 stage 2. Tag: `wo41C_single_k16_s07_ladv{0,2}_s{seed}`.
- Báo như stage2_table1.csv, stage2_bootstrap.json, stage2_seed_ci.csv, stage2_paired_delta.csv của WO-17, cùng code; **và** bảng theo epoch 9/19/29/best/39.
- Đọc kết quả: Rule A trên 5 tập ở λ=2, chỉ với seed qua gate (ở checkpoint **last**). Cả hai kết quả (đảo hay không) đều báo như nhau; không chạy config thứ ba nếu s07 không đảo.

## Phần A. Cặp miền thứ hai: ISIC→MILK10k, model một encoder s09 (10 run) — ưu tiên 2
- Cell: λ ∈ {0, 2} × 5 seed. Miền đích: milk_adv (stream adversary), giữ milk_heldout cho đánh giá. Stream ISIC hai stream như WO-17 (không lấy lại mẫu, tức prior100). Tag: `wo41A_single_k16_s09_milk_ladv{0,2}_s{seed}`.
- Đánh giá: eval_isic mode full, thêm milk_heldout (đặt tên milk_heldout, không gán alias pad_heldout) và pad_heldout (lúc này PAD là miền chưa thấy). Mahalanobis, kNN-50, cosine, MSP, Energy trên milk_heldout, pad_heldout, Fitzpatrick17k, MED-NODE, SD-198, SCIN.
- Bootstrap: milk_heldout dùng đơn vị lesion như R14; các tập khác như WO-17.
- V1: probe held-out ISIC test vs milk_heldout, nhóm theo lesion, như `v1_group` của R14.
- Gate: ID bal acc ≥ 0.528 ở từng seed; không degraded. Thêm ngưỡng V1 ≤ 0.60 như R14 chỉ để báo, không loại run.
- Đọc kết quả (khóa trước): "đảo trên cặp thứ hai" chỉ khi λ=2 qua gate ở ≥ 4/5 seed và Rule A đạt trên milk_heldout (last). Báo verdict cho cả 6 tập. Hiệu cặp λ2−λ0 theo seed cho ID bal acc, khoảng t. Nếu λ=2 dưới gate thì ghi "below gate, not interpretable", không đọc AUROC thành kết luận.
- Luật dừng: sau seed 42 của λ=2, nếu ID bal acc < 0.45 hoặc degraded thì dừng 4 seed còn lại của phần A, ghi lại, chuyển sang B.
- Kèm bảng epoch 9/19/29/best/39 như phần C.

## Phần B. Bỏ label shift ở adversary, ISIC→PAD, model một encoder s09 (10 run) — ưu tiên 3
- Ba stream (isic_cls, isic_adv, pad_adv) như R1/R14. Hai cell λ=2: prior100 (isic_adv giữ phân bố ISIC) và prior0 (isic_adv lấy lại mẫu theo phân bố lớp của pad_adv; DF/VASC vắng ở PAD nên có trọng số 0, giống R1). 5 seed mỗi cell. Tag: `wo41B_single_k16_s09_three_ladv2_prior{100,0}_s{seed}`. Không train λ=0 mới; 5 run λ0 của WO-17 chỉ in làm mốc tham khảo, không dùng làm đối chứng cặp, vì ảnh isic_adv vẫn đi qua encoder ở chế độ train và đổi thống kê BatchNorm. Phép so chính là prior0 với prior100, cả hai ở λ=2 và ba stream.
- prior100 ba stream là đối chứng đúng cho prior0 (cùng cách bố trí stream). So với WO-17 hai stream chỉ để tham khảo.
- Đánh giá như WO-17 (5 tập), V1, và leakage trong lớp (a)/(b)/(c) bằng wo21_slices.py.
- Đọc kết quả (khóa trước): mỗi cell một verdict Rule A trên pad_heldout và 4 tập kia, chỉ với seed qua gate (last). Hiệu prior0 − prior100 theo seed (AUROC pad_heldout, ID bal acc, V1, (c)), khoảng t. Nếu |(c) prior0 − (c) prior100| > 0.02 thì ghi: "hai cell khác nhau cả prior lẫn mức alignment trong lớp; phép so không tách được label shift" (như WO-21). Đây không phải phép thử nhân quả có khớp leakage; không viết "label shift gây ra" hay "không phải do label shift".
- Luật dừng: nếu prior0 seed 42 dưới gate thì vẫn chạy đủ 5 seed (để biết tỉ lệ qua gate), nhưng không chạy thêm seed bù.
- Kèm bảng epoch 9/19/29/best/39 như phần C.

## Phần D (tùy chọn) — ưu tiên 4
- Chỉ chạy khi C, A, B đã submit hết và còn trước 12:00 ngày 8/12. λ=0.5 cho s09, ISIC→PAD, 5 seed, hai stream. Tag `wo41D_single_k16_s09_ladv0.5_s{seed}`. Báo như phần C (kèm epoch table). Không đọc thành đường liều theo λ.
