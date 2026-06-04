import argparse
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from spikingjelly.clock_driven import functional
from torchvision import transforms
from tqdm import tqdm

import models
from vis_utils import overlay_map


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"


def get_args():
    parser = argparse.ArgumentParser("Sample ImageNet classes and visualize Original/SAM/SMG")
    parser.add_argument("--val_dir", required=True, help="ImageNet val directory in ImageFolder format")
    parser.add_argument("--output_dir", default="outputs/imagenet_sample_vis")
    parser.add_argument("--num_classes", default=20, type=int, help="number of classes to sample")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--checkpoint", default="", help="model checkpoint")
    parser.add_argument("--model", default="metaspikformer_8_512")
    parser.add_argument("--num_model_classes", default=1000, type=int)
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--time_steps", default=4, type=int)
    parser.add_argument("--sam_mode", default="isi", choices=["rate", "isi"])
    parser.add_argument("--sam_tau", default=2.0, type=float)
    parser.add_argument("--smg_sign", default="positive", choices=["positive", "abs"])
    parser.add_argument("--target_layers", default="cnn1", help="single target layer name")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image_weight", default=0.5, type=float)
    return parser.parse_args()


def build_transform(input_size):
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def load_font(size, bold=False):
    font_path = FONT_BOLD_PATH if bold else FONT_PATH
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


def load_model(args, device):
    model = models.__dict__[args.model](num_classes=args.num_model_classes)
    model.T = args.time_steps
    model.set_target_layers(args.target_layers)
    model.enable_sam(True, tau=args.sam_tau, mode=args.sam_mode)
    model.enable_grad_cam(True)
    model.set_smg_options(sign=args.smg_sign)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        state_dict = {
            k.replace("module.", ""): v
            for k, v in state_dict.items()
            if k.replace("module.", "") in model.state_dict()
            and model.state_dict()[k.replace("module.", "")].shape == v.shape
        }
        print(model.load_state_dict(state_dict, strict=False))
    else:
        print("Warning: no checkpoint loaded; using random weights.")

    model.to(device)
    model.eval()
    return model


def sample_one_image_per_class(val_dir, n, seed):
    rng = random.Random(seed)
    class_dirs = sorted([d for d in Path(val_dir).iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No class directories found in {val_dir}")
    if n > len(class_dirs):
        n = len(class_dirs)

    chosen = rng.sample(class_dirs, n)
    samples = []
    for class_dir in chosen:
        imgs = sorted([p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
        if not imgs:
            continue
        samples.append((class_dir.name, rng.choice(imgs)))
    if not samples:
        raise FileNotFoundError("No images found in sampled class directories.")
    return samples


def make_panel(image, sam_img, smg_img, class_name, pred):
    w, h = image.size
    top_h = 54
    header_h = 56
    pad = 10
    cell_w = w + pad * 2
    cell_h = h + pad * 2
    panel = Image.new("RGB", (cell_w * 3, top_h + header_h + cell_h), "white")
    draw = ImageDraw.Draw(panel)
    title_font = load_font(24, bold=True)
    header_font = load_font(22, bold=True)
    draw.rectangle([0, 0, panel.size[0], top_h], fill=(245, 245, 245))
    draw.rectangle([0, top_h, panel.size[0], top_h + header_h], fill=(252, 252, 252))
    draw.text((12, 12), f"Class: {class_name}    Prediction: {pred}", fill=(20, 20, 20), font=title_font)

    for idx, text in enumerate(["Original", "SAM", "SMG"]):
        x0 = idx * cell_w
        bbox = draw.textbbox((0, 0), text, font=header_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((x0 + (cell_w - tw) / 2, top_h + (header_h - th) / 2 - 1), text, fill=(25, 25, 25), font=header_font)

    y = top_h + header_h
    panel.paste(image, (pad, y + pad))
    panel.paste(sam_img, (cell_w + pad, y + pad))
    panel.paste(smg_img, (2 * cell_w + pad, y + pad))
    draw.line([(0, top_h + header_h), (panel.size[0], top_h + header_h)], fill=(210, 210, 210), width=2)
    draw.line([(cell_w, top_h), (cell_w, panel.size[1])], fill=(235, 235, 235), width=1)
    draw.line([(2 * cell_w, top_h), (2 * cell_w, panel.size[1])], fill=(235, 235, 235), width=1)
    return panel


def main():
    args = get_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args, device)
    transform = build_transform(args.input_size)
    samples = sample_one_image_per_class(args.val_dir, args.num_classes, args.seed)

    for class_name, img_path in tqdm(samples, desc="Visualize"):
        image = Image.open(img_path).convert("RGB")
        resized = image.resize((args.input_size, args.input_size), Image.BICUBIC)
        x = transform(image).unsqueeze(0).to(device)

        model.zero_grad(set_to_none=True)
        out = model(x)
        pred = int(out.argmax(dim=1).item())
        out[0, pred].backward()

        layer_name = args.target_layers.split(",")[0].strip()
        sam_map = model.sam_maps[layer_name][:, 0].sum(dim=0)
        smg_maps = model.build_smg_maps()
        smg_key = "SMG+" if args.smg_sign == "positive" else "SMG-abs"
        smg_map = smg_maps[smg_key][layer_name][:, 0].sum(dim=0)

        sam_img = overlay_map(
            resized,
            sam_map,
            image_weight=args.image_weight,
        )
        smg_img = overlay_map(
            resized,
            smg_map,
            image_weight=args.image_weight,
        )
        panel = make_panel(resized, sam_img, smg_img, class_name, pred)
        panel.save(out_dir / f"{class_name}_{img_path.stem}_pred{pred}.jpg", quality=95)

        functional.reset_net(model)

    print(f"Saved {len(samples)} visualizations to {out_dir}")


if __name__ == "__main__":
    main()
