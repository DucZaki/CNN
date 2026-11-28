# CIFAR-10 ResNet-18 Baseline & Gradio Demo

Bài tập lớn môn **Deep Neural Networks**: phân loại 10 lớp ảnh CIFAR-10 (5.000 train / 5.000 val / 10.000 test) với **ResNet-18 pretrained ImageNet (Linear Probe)**.

## Kết quả Baseline

- **Best Val Accuracy:** `81.68%` (Epoch 9)
- **Test Accuracy:** `81.32%`
- **Trainable params:** `5,130 / 11,181,642` (`0.05%`)

## Cấu trúc thư mục

```text
.
├── baseline.ipynb                 # Notebook baseline đã chạy đầy đủ kết quả
├── demo/
│   ├── app_gradio.py              # Giao diện web demo Gradio (Top-k Softmax)
│   └── examples/                  # 5 ảnh mẫu từ tập CIFAR-10 Test
├── outputs/
│   ├── baseline_resnet18.pt       # Checkpoint tốt nhất (42.7 MB)
│   └── baseline_results.json      # Log lịch sử huấn luyện & accuracy từng lớp
├── requirements.txt
└── README.md
```

## Cách chạy trên máy khác

```bash
git clone https://github.com/DucZaki/CNN.git
cd CNN
pip install -r requirements.txt
python demo/app_gradio.py
```

Mở trình duyệt tại `http://127.0.0.1:7860/`.

Để tạo link public tạm thời (72 giờ) chia sẻ cho máy khác:

```bash
GRADIO_SHARE=1 python demo/app_gradio.py
```
