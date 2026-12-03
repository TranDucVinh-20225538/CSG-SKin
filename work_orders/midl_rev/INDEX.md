# Work orders: extra numbers the MIDL reviewers asked for (paper B / DANN #13)

Soạn 3/12/2026 (Asia/Saigon). Branch này (`paperb/midl-rev-wo`) tách từ `paperb/final-numbers`. Không đụng `.tex` hay `results/`. Output mới ghi vào `~/midl_rev/woNN/` trên HPC, rồi commit báo cáo/CSV/JSON (không phải embedding, checkpoint hay ảnh thô) vào thư mục này và push.

Hạn nộp bài 12/12 18:59 ICT. Kết quả cần về **muộn nhất tối 8/12**, giờ Asia/Saigon.

Quy tắc chung: `RULES.md` (cũng được gắn cuối mỗi WO). Đi thẳng vào việc. Dùng env có sẵn (`.venv` của repo này) và checkpoint, split, file `.npz`/JSON đã có trên cluster. Không tạo env mới, không tải lại data. Đọc file kết quả đã lưu trước; chỉ tính lại số chưa có. In mọi sbatch. Job CPU: in rồi được submit. Job GPU: submit luôn; in sbatch và job id vào STATUS.md. Không force-push.

Loại: **R** = chỉ đọc file đã lưu; **G** = cần GPU (submit luôn, in sbatch và job id vào STATUS).

| WO | Việc | Điểm reviewer | Loại | Thời gian | Ưu tiên |
|---|---|---|---|---|---|
| 02 | CI mức seed cho mọi ô, tính lại "inverted" theo CI seed, 3 số cho abstract (0.381 hiện là mean ± sd chứ không phải CI) | R3 (điểm 1, Q1–2), R2 | R | 2–3 giờ | **P1** |
| 07 | Cột thêm cho Table 1: class-macro AUROC theo mọi λ, tỉ lệ chấp nhận ở ngưỡng 95% (ngưỡng val vs ngưỡng test), lỗi MEL→NV theo skin type, ECE/accuracy ID | R2, R1, R3 (Q6) | R | 3–4 giờ | P2 |
| 08 | Hiệu cặp theo seed của label shift (0.361/0.243/0.372), hồi quy trên 6 ô, độ nhiễu giữa 2 lần train (0.368 vs 0.381) | R3, R2 | R | 2 giờ | P2 |
| 09 | λ=0.25 và checkpoint: giá trị từng seed, epoch chọn, ngày commit quy tắc | R3 (Q4), R2 (Q6), R1 (Q6) | R | 1 giờ | P2 |
| 17 | Single-encoder DANN có bottleneck 16/64 chiều (chưa từng thử) để thử luận điểm ở tiêu đề. **Rủi ro cao.** | cả 3 reviewer (tiêu đề chưa được chứng minh) | **G** | ~16–20 GPU-giờ, 2–3 ngày | **P1** (tác động), có thể thất bại |
| 18 | Refit riêng head phân loại trên latent đã đóng băng xem có chạm ngưỡng competent 0.528 không | R1, R2, R3 | G ngắn | ~1.5 GPU-giờ | P3 (vẫn chạy) |

## Thứ tự chạy
- Phần A (rẻ, vài giờ): 02, 07, 08, 09. Làm 02 trước.
- Phần C (GPU): chạy cả WO-17 và WO-18. Submit GPU luôn; in sbatch và job id vào STATUS.md. Sau màn hình screen của WO-17, nếu có config qua cổng thì submit stage 2 luôn. WO-18 xếp hàng nếu 17 đang chiếm đủ 2 GPU, không bỏ.

Ghi chú (cần xác nhận ở WO-08): các độ chênh 0.361, 0.243, 0.372 có vẻ là hiệu cặp theo seed trên 4 seed (bỏ seed 52 hỏng), còn hiệu của bảng lấy trung bình shift 100% trên 5 seed. Nếu file trên cluster khớp thì chỉ cần ghi rõ "paired, 4 seeds".

Sau mỗi WO: viết `~/midl_rev/woNN/REPORT.md`, thêm một dòng vào `work_orders/midl_rev/STATUS.md` (thời gian, WO, kết quả một dòng), commit author `vinhtranduc` (không Co-Authored-By), push nhánh `paperb/midl-rev-wo`. Báo số đúng và đường dẫn file nguồn. Không sửa số cho khớp bài.

## WO bổ sung (3/12 chiều)

Estimand đã khóa. Không mở rộng. WO-02..18 giữ nguyên. WO-17 đang chạy thì không dừng.

| WO | Việc | Loại | Ưu tiên |
|---|---|---|---|
| 21 | Hai lát. (1) Prior cố định hỗn hợp ISIC, chỉ đổi λ, ghi leakage trong lớp và AUROC. (2) Giữ leakage trong lớp trong ±0.02 viết trước, prior 100% vs 0%. Probe trên held-out, không all-PAD. Không lấy λ làm độ mạnh, không lấy probe không trọng số làm alignment. AUROC gộp và macro theo lớp. Inverted = khoảng theo seed. Một lưới seed bắt cặp. Ngưỡng 95% chỉ từ validation. | R+C, G chỉ khi ô đã lưu không đủ lát | **P1** |
| 25 | Cặp source–target thứ hai chỉ khi đã có trên cluster và qua cổng viết trước OOD. Single-encoder đã qua cổng thì chạy trước dual-encoder thứ hai. Cả hai prior. Phải lệch prior rõ. BCN→HAM không tính. Không có thì "no pair" và dừng. Không tải dữ liệu, không train. | R | P3 |

### Thứ tự
1. Làm trước: WO-21. Không chiếm GPU đang chạy WO-17. Tối đa 2 GPU.
2. Chỉ sau khi WO-21 xong hoặc bị chặn: WO-25.
