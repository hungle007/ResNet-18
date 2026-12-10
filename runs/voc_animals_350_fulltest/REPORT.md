# Báo cáo: ResNet-18 phân loại sáu loài động vật trên PASCAL VOC

## Tóm tắt thí nghiệm

Thí nghiệm chỉ giữ ảnh có ít nhất một trong sáu lớp: bird, cat, cow, dog, horse, sheep. Từ pool 4,176 ảnh có nhãn động vật, chọn một nhóm phát triển cân bằng gồm 350 ảnh. Trong đó dùng đúng **270 ảnh train** và **70 ảnh validation**; 10 ảnh còn lại không được dùng để học/chọn checkpoint. Test là toàn bộ ảnh animal-containing còn lại (**3,836 ảnh**), bao gồm 10 ảnh dự trữ, không giao với train/validation.

Hai mô hình được khởi tạo riêng từ cùng ResNet-18 ImageNet-1K weights: head-only và fine-tune toàn mạng. Checkpoint được chọn theo **validation BCE loss thấp nhất**, theo yêu cầu; sau đó checkpoint cố định được đánh giá trên validation và unseen test.

## Cân bằng mẫu

Sampler ưu tiên các ảnh còn thiếu lớp so với quota cân bằng; ảnh có thể đóng góp cho nhiều lớp. Do đó số nhãn dương không thể luôn bằng nhau tuyệt đối. Phân bố thực tế:

| Lớp | Train positive | Validation positive | Unseen test positive |
|---|---:|---:|---:|
| bird | 50 | 19 | 698 |
| cat | 52 | 16 | 1012 |
| cow | 49 | 20 | 236 |
| dog | 54 | 17 | 1218 |
| horse | 54 | 14 | 414 |
| sheep | 49 | 19 | 258 |

## Cấu hình

- ResNet-18 ImageNet-1K V1; lớp cuối có 6 logits độc lập.
- Multi-label loss: `BCEWithLogitsLoss`; optimizer: AdamW.
- Input 224×224; batch 16; tối đa 20 epoch; early stopping patience 5 theo validation loss.
- Macro-F1, precision, recall và confusion dùng sigmoid threshold 0.5; mAP/AP dùng confidence ranking và không phụ thuộc threshold.

## Kết quả theo định dạng so sánh

| Training mode | Evaluation set | mAP | Macro F1 | AP Bird | AP Cat | AP Cow | AP Dog | AP Horse | AP Sheep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| head-only | Validation (70 images) | 0.7584 | 0.5811 | 0.6188 | 0.8968 | 0.8131 | 0.5848 | 0.7531 | 0.8835 |
| head-only | Unseen test (3,836 images) | 0.8708 | 0.7811 | 0.9793 | 0.9172 | 0.7246 | 0.8652 | 0.8970 | 0.8417 |
| finetune | Validation (70 images) | 0.7325 | 0.5004 | 0.5695 | 0.8344 | 0.8543 | 0.6531 | 0.6607 | 0.8231 |
| finetune | Unseen test (3,836 images) | 0.8276 | 0.6867 | 0.9677 | 0.8506 | 0.6755 | 0.8259 | 0.8262 | 0.8196 |

## Checkpoint và metric tổng hợp

| Training mode | Best epoch (lowest val loss) | Lowest val loss | Validation mAP | Validation Macro-F1 | Test mAP | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| head-only | 14 | 0.3989 | 0.7584 | 0.5811 | 0.8708 | 0.7811 |
| finetune | 3 | 0.4446 | 0.7325 | 0.5004 | 0.8276 | 0.6867 |

## Kết luận

Với tiêu chí checkpoint là validation loss thấp nhất, **head-only cho kết quả tốt hơn trên tập holdout**: test mAP 0.8708 so với 0.8276, chênh 0.0433; test Macro-F1 0.7811 so với 0.6867, chênh 0.0944. Trên validation, head-only cũng cao hơn về mAP (0.7584 so với 0.7325) và Macro-F1 (0.5811 so với 0.5004).

Fine-tune giảm train loss mạnh hơn nhưng chọn được checkpoint tốt nhất theo validation loss ở epoch 3; head-only được chọn ở epoch 14. Điều này gợi ý rằng với chỉ 270 ảnh train, cập nhật toàn bộ backbone có thể học quá sát mẫu nhỏ. Đây là kết luận cho đúng split/seed và ngưỡng 0.5 của thí nghiệm này, không khẳng định head-only luôn tốt hơn trên mọi split.

Checkpoint được chọn theo validation loss thấp nhất theo kế hoạch thí nghiệm. Vì vậy các số trên mô tả checkpoint đó; chúng không nhất thiết là epoch đạt mAP/F1 cao nhất. Validation chỉ có 70 ảnh nên metric dao động, còn test holdout lớn hơn hữu ích hơn để so sánh tổng quát hóa.

## Precision, recall, F1 và confusion matrix

- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean of precision and recall.
- Macro averages each class equally. Micro pools the class counts before calculating the metric.
- Đây là bài toán multi-label, nên mỗi lớp có ma trận 2×2 riêng; hàng là nhãn thật, cột là dự đoán, các ô lần lượt là TN, FP, FN, TP.

![Confusion matrices validation](confusion_matrix_validation.png)

![Confusion matrices unseen test](confusion_matrix_unseen_test.png)

## Diễn biến huấn luyện và theo lớp

![Training loss, mAP and F1 by epoch](training_curves.png)

![Validation AP by class](class_ap_validation.png)

![Test AP by class](class_ap_unseen_test.png)

## Đọc các lỗi dự đoán

`validation_predictions.html` hiển thị toàn bộ ảnh validation, nhãn thật, confidence và kết quả của hai mô hình. `test_examples.html` đưa ra 96 ví dụ test: các false negative, false positive và một số dự đoán đúng theo lớp/mô hình, kèm thumbnail, box target lớn nhất và ghi chú khả dĩ.

Ghi chú “possible reason” dựa trên confidence, bbox area và cờ difficult/truncated trong VOC XML. Đây là **giả thuyết để hỗ trợ xem ảnh**, không phải nguyên nhân nhân quả do mạng tự giải thích. Với false positive không có bbox mục tiêu, cần kiểm tra trực quan vì nhãn image-level không cho biết chính xác vùng gây nhầm.

- **head-only:** test mAP 0.8708, Macro-F1 0.7811; AP thấp nhất là cow (0.7246). Horse confusion trên test: FN=127, TP=287.
- **finetune:** test mAP 0.8276, Macro-F1 0.6867; AP thấp nhất là cow (0.6755). Horse confusion trên test: FN=252, TP=162.

## Giới hạn

Test là holdout tự tạo từ các ảnh có annotation trong Kaggle VOC, không phải hidden official VOC challenge test. Tập này không chồng lấp train/validation, nhưng vẫn thuộc cùng bộ dữ liệu và cùng phân phối ảnh. Các lớp có ít support có metric biến động cao. Checkpoint chọn theo validation loss; vì vậy checkpoint có thể không tối ưu mAP hoặc F1.

## Tệp đầu ra

- `model_comparison.csv`: bảng bốn hàng head-only/fine-tune × validation/test.
- `metrics_validation.csv`, `metrics_unseen_test.csv`: AP, precision, recall, F1 và TN/FP/FN/TP theo lớp.
- `predictions_validation.csv`, `predictions_unseen_test.csv`: confidence và nhãn dự đoán trên toàn split.
- `validation_predictions.html`, `test_examples.html`: ảnh minh họa đúng/sai.
- `split_manifest.csv`, `curated_350.csv`: ID ảnh và split dùng trong thí nghiệm.
- `head_only/best.pt`, `finetune/best.pt`: checkpoint có validation loss thấp nhất.
