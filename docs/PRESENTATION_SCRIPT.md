# Kịch Bản Thuyết Trình & Ôn Vấn Đáp (Slide 01 – 09)

> **Bài tập lớn Deep Neural Networks:** Phân loại 10 lớp ảnh CIFAR-10 (5.000 ảnh train) với ResNet-18  
> **Tổng thời lượng:** ~9–10 phút trình bày + 5 phút vấn đáp

### Link mở nhanh lúc demo
- **Web Demo trực tiếp 24/7 (khuyên dùng khi chiếu):** https://duczaki-cnn.static.hf.space/
- **Trang Hugging Face Space:** https://huggingface.co/spaces/duczaki/CNN
- **Mã nguồn GitHub:** https://github.com/DucZaki/CNN

---

## Checklist 6 lỗi nhỏ trên Slide cần sửa trước khi chiếu

1. **Slide 01:** Nhãn `Test` bị lặp 2 lần ở phần quy mô dữ liệu → sửa lại đúng 3 nhãn `Train (5.000)` – `Val (5.000)` – `Test (10.000)`.
2. **Slide 02:** Chú thích đồ thị viết nhầm `Ir=0,01` (chữ `I` hoa) → sửa thành `lr=0,01` (chữ `l` thường).
3. **Slide 04 (quan trọng):** Đang ghi `N(0.1)` → **phải sửa thành `N(0, 1)`** (trung bình 0, phương sai 1 mới làm gradient nổ lên $10^7$).
4. **Slide 05:** Ô `Scratch` thiếu chữ `f` (`(rom Scratch)`) → sửa thành `(from Scratch)`.
5. **Slide 06:** Trục ngang đồ thị Overfit 1 batch ghi `Epoch` (`0..300`) → sửa thành **`Step`**.
6. **Slide 09:** Ảnh mockup bên phải bị rớt chữ (`bir/d`, `do/g`, `truc/k`, `Dự/đoán`) → thay bằng ảnh chụp màn hình thật từ https://duczaki-cnn.static.hf.space/.

---

## Phần 1: Kịch bản thuyết trình từng Slide

### Slide 01 — Bài toán, Luật dữ liệu & Thiết lập *(~45 giây)*
> *"Thưa thầy, bài tập lớn của nhóm em giải quyết bài toán phân loại 10 lớp ảnh CIFAR-10 trong điều kiện dữ liệu gán nhãn hạn chế: chỉ được dùng **5.000 ảnh train** (500 ảnh/lớp), **5.000 ảnh val** cố định theo `make_splits(seed=42)`, và **10.000 ảnh test** mở đúng 1 lần cuối cùng.*
> *Về tiền xử lý, ảnh gốc `32×32` được phóng lên `224×224`, chuyển về `[0, 1]` và chuẩn hóa theo `mean/std` của ImageNet để khớp phân phối đầu vào của ResNet-18.*
> *Mô hình Baseline là **ResNet-18 Linear Probe** — đóng băng toàn bộ backbone, chỉ train lớp `fc` cuối với SGD thuần `lr=0.01`, đạt mốc chuẩn **81,32% Test Accuracy**. Nhiệm vụ của nhóm là phân tích các thành phần huấn luyện và vượt qua mốc này."*

### Slide 02 — Tự cài đặt & So sánh 4 Thuật toán tối ưu *(~1 phút)*
> *"Ở Phần A, nhóm tự cài đặt 4 thuật toán **SGD, Momentum, RMSProp và Adam** kế thừa trực tiếp `torch.optim.Optimizer`. Trước khi chạy trên CIFAR-10, nhóm đã kiểm chứng song song 100 bước với PyTorch: cả 4 bản tự cài đều đạt sai số tham số bằng **`0.0`**, thấp hơn rất nhiều so với ngưỡng `< 1e-5`.*
> *Khi đưa vào huấn luyện 10 epoch trên CIFAR-10:*
> - ***SGD thuần (`lr=0.01`)** chậm nhất (`81,68%`) vì dùng 1 bước nhảy cố định cho mọi tham số.*
> - ***Momentum (`lr=0.1`)** tăng lên `83,10%` nhờ tích lũy vận tốc giúp vượt vùng phẳng và giảm dao động.*
> - ***RMSProp (`lr=0.001`)** đạt `83,28%` nhờ tự điều chỉnh bước nhảy riêng theo độ lớn gradient từng tham số.*
> - ***Adam (`lr=0.01`)** tốt nhất với **`84,92%`** (vượt Baseline **+3,24%**) và hội tụ cực nhanh ngay từ **epoch 1 (`82,02%`)**, vì kết hợp cả 2 moment (vận tốc $m_t$ + độ lớn $v_t$) kèm hiệu chỉnh độ chệch **bias correction** ở các bước đầu."*

### Slide 03 — LR Range Test & Lịch giảm tốc độ học *(~45 giây)*
> *"Chọn learning rate bằng cách đoán mò rất dễ làm mô hình học quá chậm hoặc nổ loss. Vì vậy nhóm chạy **LR Range Test** — tăng dần LR theo cấp số nhân từ `1e-7` đến `10` trong 1 epoch để tìm vùng đồ thị loss dốc xuống mạnh nhất, rồi chọn LR tối ưu nhỏ hơn điểm loss bắt đầu vọt lên khoảng 3–10 lần.*
> *Kết hợp với **LR Schedule** (so sánh Constant, Step Decay và Warmup + Cosine), việc khởi động nhẹ ở đầu (**Warmup**) rồi giảm mượt theo đường cong **Cosine** giúp mô hình đi nhanh ở giai đoạn đầu và hội tụ êm vào đáy loss ở giai đoạn cuối."*

### Slide 04 — Khởi tạo trọng số & Điều chuẩn (Regularization) *(~1 phút 15 giây)*
> *"Ở Phần B3–B4, nhóm kiểm chứng vai trò của **Khởi tạo trọng số** trên mạng CNN tự xây 6 lớp **không dùng BatchNorm**:*
> - *Khởi tạo **toàn 0**: gradient ở cả 6 lớp đều bằng **`0.0`** — mọi neuron tính giống hệt nhau (mất phá vỡ đối xứng) nên mạng không học được.*
> - *Khởi tạo **$\mathcal{N}(0, 1)$**: phương sai khuếch đại theo cấp số nhân qua 6 lớp khiến gradient norm **bùng nổ lên tới $1.1 \times 10^7$**.*
> - ***Xavier** và đặc biệt là **He/Kaiming** ($\text{Var}(W) = 2/n_{\text{in}}$) giữ gradient norm cực kỳ ổn định quanh **`1.0 – 6.7`** xuyên suốt 6 lớp, vì công thức He bù đúng 50% tín hiệu bị hàm **ReLU** triệt tiêu về 0.*
> *Bên phải là thí nghiệm **Regularization**: thêm **BatchNorm** giúp CNN 6 lớp nhảy vọt Val Accuracy từ **`29,98%`** lên **`42,42% – 44,86%`** sau 3 epoch; còn trên ResNet-18, **Data Augmentation (`RandomHorizontalFlip`)** giúp đạt **`84,78%`** với khoảng cách `train – val` chỉ **`+1,32%`**, giảm overfit rõ rệt."*

### Slide 05 — Transfer Learning & Đường cong dữ liệu *(~1 phút 15 giây)*
> *"Sang Phần C về Transfer Learning, nhóm so sánh 4 chiến lược trên các mức dữ liệu từ **1% (50 ảnh)** đến **100% (5.000 ảnh)** (trục x dạng logarit):*
> - ***Training from Scratch** (xanh lá) đạt rất thấp (chỉ **39,14%** ở 5.000 ảnh), chứng minh 5.000 ảnh quá ít để học đặc trưng từ đầu.*
> - ***Linear Probe** (xanh dương) rất ổn định khi dữ liệu cực ít (50–500 ảnh) vì giữ nguyên đặc trưng ImageNet, nhưng chạm trần khoảng **84,40%** ở 5.000 ảnh.*
> - ***Full Fine-tune (`87,82%`)** và đặc biệt là **Discriminative LR (`88,68%`)** bứt phá mạnh nhất khi đủ dữ liệu, nhờ đặt LR nhỏ cho các lớp đầu để giữ đặc trưng nền tảng và LR lớn cho lớp `fc` để thích nghi nhanh với CIFAR-10.*
> *Góc dưới phải là thí nghiệm **BatchNorm khi fine-tune với batch nhỏ (`BS = 8`)**: bật `BN train` đạt **77,46%**, cao hơn đóng băng BN (`72,34%`) **+5,12 điểm %**, cho thấy khi mở khóa toàn mạng, việc cập nhật thống kê BN giúp mô hình thích nghi với phân phối CIFAR-10 tốt hơn."*

### Slide 06 — Kiểm tra an toàn (Sanity Checks) & Gỡ lỗi *(~1 phút)*
> *"Trước khi huấn luyện mô hình cuối, nhóm chạy đủ **4 Sanity Checks**:*
> 1. *Loss ban đầu **`2,434`**, rất sát kỳ vọng lý thuyết $\ln(10) \approx 2,303$.*
> 2. *Overfit 1 batch 32 ảnh: loss giảm mượt từ **`2,440` về sát `0,0000`**, chứng minh luồng forward/backward/step không có bug.*
> 3. *Shuffled-label test (xáo trộn nhãn train): Val Accuracy chỉ **`14,88%`** (xấp xỉ đoán ngẫu nhiên 10%), khẳng định không có rò rỉ dữ liệu.*
> *Nhóm cũng ghi lại **3 lỗi thật** đã tự phát hiện và sửa: trùng khóa `batch_size` trong `DataLoader`, lệch chỉ số `IndexError` khi lồng `Subset`, và tách riêng `final_ckpt_path` tránh ghi đè checkpoint ở bước Demo."*

### Slide 07 — Mô hình cuối cùng (3 Seed) & Độ chính xác từng lớp *(~1 phút)*
> *"Tuân thủ yêu cầu chạy tối thiểu 3 seed độc lập, mô hình cuối cùng (**ResNet-18 mở khóa toàn mạng + Adam Discriminative LR**: backbone `1e-4`, head `1e-2`) đạt **`87,68%`**, **`87,78%`**, **`88,13%`** trên tập Test — trung bình **`87,86% ± 0,24%`**.*
> - *Độ lệch chuẩn rất nhỏ (`±0,24%`) cho thấy kết quả cực kỳ ổn định.*
> - *So với Baseline (`81,32%`), mô hình tăng **`+6,54%`** và cải thiện trên **9/10 lớp**, mạnh nhất là `bird` (**+19,0%**), `horse` (**+13,4%**), `cat` (**+12,6%**) và `automobile` (**+9,6%**).*
> *(Mở rộng thêm: khi chạy đủ 12 epoch kèm Data Augmentation + Warmup/Cosine LR + AdamW, bản web demo trực tiếp của nhóm đạt tới **92,76% Test Accuracy** — vượt Baseline **+11,44%**!)"*

### Slide 08 — Ma trận nhầm lẫn (Confusion Matrix) *(~45 giây)*
> *"Trên 10.000 ảnh Test:*
> - *Các lớp phương tiện và hình khối đặc trưng như **`truck` (94,2%)**, **`ship` (93,5%)**, **`automobile` (91,6%)** và **`frog` (91,4%)** đều đạt trên 91%.*
> - *Điểm nghẽn chính nằm ở **`cat` (77,6%)**, hay nhầm hai chiều với **`dog` (`8,4%` mèo → chó và `7,2%` chó → mèo)**.*
> - *Nguyên nhân gốc rễ: ảnh gốc CIFAR-10 chỉ **`32×32` pixel**; khi phóng lên `224×224`, chi tiết mịn (tai, mõm, bộ lông) giữa chó và mèo bị mờ nhòe trong bối cảnh phức tạp."*

### Slide 09 — Demo trực tiếp, Kết luận & Hướng phát triển *(~1 phút + mở web)*
> *"Cuối cùng, nhóm đã đóng gói mô hình và triển khai công khai lên Hugging Face Spaces tại **https://duczaki-cnn.static.hf.space/** — sau đây em xin phép mở trực tiếp để demo tải ảnh và xem Top-5 xác suất dự đoán tức thì.*
> *Tóm lại, nhóm đã làm chủ trọn vẹn quy trình tối ưu, gỡ lỗi, Fine-tuning trên dữ liệu nhỏ và triển khai thành sản phẩm thực tế. Hướng phát triển tiếp theo là áp dụng thêm `RandAugment`/`Mixup` và tối ưu kiến trúc để giảm nhầm lẫn cặp `cat – dog`. Em xin cảm ơn thầy đã lắng nghe ạ!"*

---

## Phần 2: Tóm tắt nhanh các Công thức cần nhớ (đọc 30 giây trước khi lên)

| Khái niệm | Công thức | Ý nghĩa ngắn gọn |
|---|---|---|
| **Chuẩn hóa ảnh (Z-score)** | $x_{\text{norm}}^{(c)} = \frac{x^{(c)} - \mu_c}{\sigma_c}$ | Đưa từng kênh RGB về phân phối ImageNet ($\mu=(0.485,0.456,0.406)$, $\sigma=(0.229,0.224,0.225)$). |
| **Residual Connection** | $y = F(x) + x$ | Cộng tắt đầu vào giúp gradient truyền xuyên 18 lớp, chống *vanishing gradient*. |
| **Softmax & Cross-Entropy** | $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\quad \mathcal{L} = -\ln(p_y)$ | Đổi logits thành xác suất; đoán đều 10 lớp ($p_y = 0.1$) cho loss ban đầu $\ln(10) \approx 2.303$. |
| **SGD** | $\theta_t = \theta_{t-1} - \eta g_t$ | Đi ngược chiều dốc gradient từng bước cố định. |
| **Momentum** | $v_t = \mu v_{t-1} + g_t,\quad \theta_t = \theta_{t-1} - \eta v_t$ | Tích lũy vận tốc giúp vượt vùng phẳng và giảm dao động. |
| **RMSProp** | $s_t = \alpha s_{t-1} + (1-\alpha)g_t^2,\quad \theta_t = \theta_{t-1} - \eta \frac{g_t}{\sqrt{s_t}+\epsilon}$ | Tự co giãn LR theo từng tham số; $\epsilon$ tránh chia cho 0. |
| **Adam** | $\hat{m}_t = \frac{m_t}{1-\beta_1^t},\; \hat{v}_t = \frac{v_t}{1-\beta_2^t},\; \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ | Kết hợp Momentum + RMSProp + *bias correction* khắc phục khởi tạo $m_0=v_0=0$. |
| **He / Kaiming Init** | $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ | Giữ phương sai ổn định qua nhiều lớp dùng **ReLU** (bù 50% neuron bị cắt về 0). |

---

## Phần 3: 6 Câu hỏi Vấn đáp thầy hay hỏi nhất & Cách trả lời gọn

1. **Khi nào nên chọn Linear Probe thay vì Full Fine-tuning? *(Câu C5.1)***
   - Khi dữ liệu mới **rất nhỏ** (vài chục – vài trăm ảnh, mở khóa sẽ dễ overfit), miền dữ liệu **giống ImageNet**, hoặc tài nguyên GPU/thời gian hạn chế.
2. **Vì sao LR tốt khi train từ đầu lại phá hỏng mô hình Pretrained? *(Câu C5.2)***
   - Trọng số pretrained đã ở rất gần cực tiểu tốt từ ImageNet. LR lớn kết hợp gradient lớn từ lớp `fc` mới khởi tạo ngẫu nhiên sẽ đẩy văng trọng số backbone ra khỏi vùng tối ưu (*catastrophic forgetting*).
3. **Nhóm quyết định số lớp cần unfreeze như thế nào? *(Câu C5.3)***
   - Dựa vào **lượng dữ liệu** và **độ lệch miền**: lớp đầu học đặc trưng chung (cạnh/màu) cần giữ nhỏ hoặc đóng băng; lớp sâu học ngữ nghĩa nên unfreeze trước. Với 5.000 ảnh, mở khóa toàn mạng kèm **Discriminative LR** (backbone nhỏ hơn head 10–100 lần) cho kết quả tốt nhất.
4. **Tại sao phải khóa BatchNorm về `.eval()` khi Linear Probe?**
   - `requires_grad=False` chỉ khóa $\gamma, \beta$, không ngăn `BatchNorm2d` cập nhật `running_mean/running_var` theo CIFAR-10 khi để `model.train()`, làm lệch phân phối với các lớp Conv đang bị đóng băng theo ImageNet.
5. **Tại sao Adam cần bias correction?**
   - Do khởi tạo $m_0 = v_0 = 0$, các bước đầu $t=1,2$ bị kéo lệch về gần 0; chia $(1-\beta^t)$ hiệu chỉnh lại đúng kỳ vọng không chệch.
6. **Tại sao He/Kaiming tốt hơn Xavier cho ReLU?**
   - ReLU cắt toàn bộ nửa âm về 0 làm giảm 50% phương sai mỗi lớp; He nhân đôi phương sai khởi tạo ($\frac{2}{n_{\text{in}}}$) để bù đúng phần bị mất đó.
