import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path

import gradio as gr
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent
_IMPROVED = BASE_DIR / "outputs" / "improved_resnet18.pt"
_BASELINE = BASE_DIR / "outputs" / "baseline_resnet18.pt"
DEFAULT_CKPT = Path(
    os.environ.get("CKPT_PATH", _IMPROVED if _IMPROVED.exists() else _BASELINE)
)
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def load_checkpoint(path: Path, map_location: str = "cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = getattr(torchvision.models, ckpt["arch"])(
        weights=None, num_classes=ckpt["num_classes"]
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = T.Compose(
        [
            T.Resize((ckpt["img_size"], ckpt["img_size"])),
            T.ToTensor(),
            T.Normalize(ckpt["mean"], ckpt["std"]),
        ]
    )
    return model, tf, ckpt["classes"], ckpt


MODEL, TRANSFORM, CLASSES, CKPT_META = load_checkpoint(DEFAULT_CKPT)


@torch.no_grad()
def predict(img: Image.Image | None, top_k: int = 5):
    if img is None:
        return {}
    x = TRANSFORM(img.convert("RGB")).unsqueeze(0)
    probs = MODEL(x).softmax(1)[0]
    k = min(int(top_k), len(CLASSES))
    top = probs.topk(k)
    return {CLASSES[i]: float(p) for p, i in zip(top.values, top.indices)}


def build_demo() -> gr.Blocks:
    val_acc = CKPT_META.get("val_acc")
    test_acc = CKPT_META.get("test_acc")
    meta_line = (
        f"**Mô hình:** `{CKPT_META['arch']}` (Linear Probe) | "
        f"**Input:** `{CKPT_META['img_size']}×{CKPT_META['img_size']}` | "
        f"**Val Acc:** `{val_acc * 100:.2f}%` | **Test Acc:** `{test_acc * 100:.2f}%`"
        if val_acc is not None and test_acc is not None
        else f"**Mô hình:** `{CKPT_META['arch']}`"
    )

    example_files = (
        [[str(p)] for p in sorted(EXAMPLES_DIR.glob("*.png"))]
        if EXAMPLES_DIR.exists()
        else []
    )

    with gr.Blocks(title="CIFAR-10 ResNet-18 Baseline Demo") as demo:
        gr.Markdown("# Demo Phân Loại Ảnh CIFAR-10 (ResNet-18 Baseline)")
        gr.Markdown(
            f"{meta_line}\n\n"
            "Kéo thả hoặc tải lên một ảnh bất kỳ (10 lớp: *airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck*) "
            "để xem Top-k dự đoán kèm xác suất Softmax."
        )
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Ảnh đầu vào")
                topk_slider = gr.Slider(
                    minimum=1,
                    maximum=len(CLASSES),
                    value=5,
                    step=1,
                    label="Số lớp hiển thị (Top-k)",
                )
                run_btn = gr.Button("Dự đoán", variant="primary")
            with gr.Column():
                label_out = gr.Label(num_top_classes=10, label="Top-k Dự đoán (Softmax)")

        run_btn.click(fn=predict, inputs=[img_in, topk_slider], outputs=label_out)
        img_in.change(fn=predict, inputs=[img_in, topk_slider], outputs=label_out)

        if example_files:
            gr.Examples(
                examples=example_files,
                inputs=[img_in],
                label="Ảnh mẫu từ CIFAR-10 Test (bấm để thử ngay)",
            )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(server_name="127.0.0.1", server_port=7860, share=share)
