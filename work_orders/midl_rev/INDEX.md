# Work orders: extra numbers the MIDL reviewers asked for (paper B / DANN #13)

Soạn 3/12/2026 (Asia/Saigon). Branch này (`paperb/midl-rev-wo`) tách từ `paperb/final-numbers`. Không đụng `.tex` hay `results/`. Output mới ghi vào `~/midl_rev/woNN/` trên HPC, rồi commit báo cáo/CSV/JSON (không phải embedding, checkpoint hay ảnh thô) vào thư mục này và push.

Hạn nộp bài 12/12 18:59 ICT. Kết quả cần về **muộn nhất tối 8/12**, giờ Asia/Saigon.

Quy tắc chung: `RULES.md` (cũng được gắn cuối mỗi WO). Đi thẳng vào việc. Dùng env có sẵn (`.venv` của repo này) và checkpoint, split, file `.npz`/JSON đã có trên cluster. Không tạo env mới, không tải lại data. Đọc file kết quả đã lưu trước; chỉ tính lại số chưa có. In mọi sbatch. Job CPU: in rồi được submit. Job GPU: in sbatch rồi chờ "yes" của Vinh. Không force-push.

Loại: **R** = chỉ đọc file đã lưu; **G** = cần GPU (chờ "yes").

| WO | Việc | Điểm reviewer | Loại | Thời gian | Ưu tiên |
|---|---|---|---|---|---|
| 02 | CI mức seed cho mọi ô, tính lại "inverted" theo CI seed, 3 số cho abstract (0.381 hiện là mean ± sd chứ không phải CI) | R3 (điểm 1, Q1–2), R2 | R | 2–3 giờ | **P1** |
| 07 | Cột thêm cho Table 1: class-macro AUROC theo mọi λ, tỉ lệ chấp nhận ở ngưỡng 95% (ngưỡng val vs ngưỡng test), lỗi MEL→NV theo skin type, ECE/accuracy ID | R2, R1, R3 (Q6) | R | 3–4 giờ | P2 |
| 08 | Hiệu cặp theo seed của label shift (0.361/0.243/0.372), hồi quy trên 6 ô, độ nhiễu giữa 2 lần train (0.368 vs 0.381) | R3, R2 | R | 2 giờ | P2 |
| 09 | λ=0.25 và checkpoint: giá trị từng seed, epoch chọn, ngày commit quy tắc | R3 (Q4), R2 (Q6), R1 (Q6) | R | 1 giờ | P2 |
| 17 | Single-encoder DANN có bottleneck 16/64 chiều (chưa từng thử) để thử luận điểm ở tiêu đề. **Rủi ro cao.** | cả 3 reviewer (tiêu đề chưa được chứng minh) | **G** | ~16–20 GPU-giờ, 2–3 ngày | **P1** (tác động), có thể thất bại |
| 18 | (tùy chọn) refit riêng head phân loại trên latent đã đóng băng xem có chạm ngưỡng competent 0.528 không | R1, R2, R3 | G ngắn | ~1.5 GPU-giờ | P3 |

## Thứ tự chạy
- Phần A (rẻ, vài giờ): 02, 07, 08, 09. Làm 02 trước.
- Phần C (GPU): WO-17 chỉ sau khi Vinh nói "yes" với sbatch đã in. WO-17 có hai điểm dừng: sau màn hình screen, và trước stage 2. WO-18 là tùy chọn; bỏ qua nếu 17 đang dùng GPU, hoặc nếu Vinh không hỏi.

Ghi chú (cần xác nhận ở WO-08): các độ chênh 0.361, 0.243, 0.372 có vẻ là hiệu cặp theo seed trên 4 seed (bỏ seed 52 hỏng), còn hiệu của bảng lấy trung bình shift 100% trên 5 seed. Nếu file trên cluster khớp thì chỉ cần ghi rõ "paired, 4 seeds".

Sau mỗi WO: viết `~/midl_rev/woNN/REPORT.md`, thêm một dòng vào `work_orders/midl_rev/STATUS.md` (thời gian, WO, kết quả một dòng), commit author `vinhtranduc` (không Co-Authored-By), push nhánh `paperb/midl-rev-wo`. Báo số đúng và đường dẫn file nguồn. Không sửa số cho khớp bài.
