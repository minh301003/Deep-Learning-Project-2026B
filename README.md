# BTL Học sâu — Đề tài 3: khảo sát kỹ thuật tối ưu hóa khi huấn luyện

ResNet-18 nhỏ (width 32, ~2,8M tham số) huấn luyện **từ đầu** trên CIFAR-10 (45k train / 5k val / 10k test).
Bốn thí nghiệm, mỗi cấu hình chạy 20 epoch với seed 0 và 1:

| Notebook                              | Nội dung                                                                                       | Số lượt |
| ------------------------------------- | ----------------------------------------------------------------------------------------------- | ---------: |
| `notebooks/01_optimizers.ipynb`     | E1: SGD, SGD+momentum, Nesterov, RMSProp, Adam, AdamW (+1 lượt lặp kiểm tra tái lập)      |         13 |
| `notebooks/02_lr_schedules.ipynb`   | E2: const / step / cosine × có/không warm-up; ghi loss theo bước                           |         12 |
| `notebooks/02b_warmup_lr_schedules.ipynb` | E2W: warm-up ở η = 0.4 / 0.8 / 1.6 (bổ sung E2); ghi loss theo bước                        |         12 |
| `notebooks/03_regularization.ipynb` | E3: weight decay, dropout (0.1/0.3/0.5), flip/crop/jitter, early stopping; riêng và kết hợp |         20 |
| `notebooks/04_normalization.ipynb`  | E4: BN/LN/GN × batch 8/32/128 + chẩn đoán D1 (nhiễu thống kê batch của BN)              |         18 |

## Cấu trúc

```text
btl.py                 toàn bộ code huấn luyện (dữ liệu, mô hình, optimizer/LR, run(), chỉ số, D1)
notebooks/             notebook cho từng thí nghiệm, chỉ cấu hình + vòng chạy
```

## Hướng dẫn cách chạy

1. Kaggle → import notebook từ repo → bật GPU **T4**  và Internet.
2. Sửa `OWNER` (tên người chạy; `SEEDS` để nguyên là 0 và 1).
3. *Save & Run All*.
4. Lưu lại file `.zip` kết quả, giải nén vào `results/<tên>/`.

## Nguồn tham khảo

- Kiến trúc ResNet kiểu CIFAR (BasicBlock, stem conv3×3, không maxpool): theo [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar), viết lại gọn.
- Dropout trong block: theo Wide-ResNet (Zagoruyko & Komodakis, 2016).
