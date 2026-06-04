import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from spikingjelly.clock_driven import functional
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import models
from vis_utils import overlay_map


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"


def get_args():
    parser = argparse.ArgumentParser("Meta-SpikeFormer SAM visualization")
    parser.add_argument("--input_dir", default="", help="folder of input images")
    parser.add_argument("--output_dir", default="outputs/sam", help="folder for visualizations")
    parser.add_argument("--val_dir", default="", help="validation folder or CIFAR10 root")
    parser.add_argument(
        "--eval_dataset",
        default="imagefolder",
        choices=["imagefolder", "cifar10"],
        help="validation dataset type",
    )
    parser.add_argument("--download", action="store_true", help="download CIFAR10")
    parser.add_argument("--checkpoint", default="", help="model checkpoint")
    parser.add_argument("--model", default="metaspikformer_8_512")
    parser.add_argument("--num_classes", default=1000, type=int)
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--time_steps", default=4, type=int)
    parser.add_argument("--sam_mode", default="isi", choices=["rate", "isi"])
    parser.add_argument("--sam_time_view", default="sum", choices=["sum", "step"])
    parser.add_argument("--sam_tau", default=2.0, type=float)
    parser.add_argument(
        "--visuals",
        default="sam",
        choices=["sam", "gradcam", "smg", "both", "all"],
        help="visualization type for --input_dir",
    )
    parser.add_argument("--smg_sign", default="positive", choices=["positive", "abs", "all"])
    parser.add_argument(
        "--target_layers",
        default="cnn,attn3_0,attn3_1,attn4_0",
        help="comma-separated layer groups/names: cnn, attn, cnn1, cnn2, attn3_0...",
    )
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--norm", default="imagenet", choices=["imagenet", "cifar10"])
    parser.add_argument("--image_weight", default=0.5, type=float)
    return parser.parse_args()


def find_images(input_dir):
    return sorted(
        p for p in Path(input_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_font(size, bold=False):
    font_path = FONT_BOLD_PATH if bold else FONT_PATH
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


def build_transform(input_size, norm):
    if norm == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def load_model(args, device, collect_sam=False):
    model = models.__dict__[args.model](num_classes=args.num_classes)
    model.T = args.time_steps
    if collect_sam:
        model.enable_sam(True, tau=args.sam_tau, mode=args.sam_mode)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        state_dict = {
            k.replace("module.", ""): v
            for k, v in state_dict.items()
            if k.replace("module.", "") in model.state_dict()
            and model.state_dict()[k.replace("module.", "")].shape == v.shape
        }
        msg = model.load_state_dict(state_dict, strict=False)
        print(msg)
    else:
        print("Warning: no checkpoint is loaded; visualizations use random weights.")

    model.to(device)
    model.eval()
    return model


def build_val_dataset(args, transform):
    if args.eval_dataset == "cifar10":
        return datasets.CIFAR10(
            args.val_dir, train=False, transform=transform, download=args.download
        )
    return datasets.ImageFolder(args.val_dir, transform=transform)


def accuracy(output, target, topk=(1, 5)):
    maxk = min(max(topk), output.shape[1])
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    results = []
    for k in topk:
        k = min(k, output.shape[1])
        correct_k = correct[:k].reshape(-1).float().sum(0)
        results.append(correct_k.mul_(100.0 / batch_size))
    return results


def overlay_sam(image, sam, alpha=0.45, timestep=None):
    sam = sam.detach().float()
    if timestep is None:
        sam = sam.sum(dim=0)
    else:
        sam = sam[timestep]
    return overlay_map(
        image,
        sam,
        image_weight=alpha,
    )


def add_grid_cell(panel, image, x, y):
    panel.paste(image, (x, y))


def make_grid_panel(image, layer_panels, method_names, pred):
    w, h = image.size
    label_w = 170
    top_h = 54
    header_h = 56
    cell_pad = 10
    cell_h = h + cell_pad * 2
    cell_w = w + cell_pad * 2
    columns = ["Original"] + method_names
    rows = list(layer_panels.keys())
    panel = Image.new(
        "RGB",
        (label_w + cell_w * len(columns), top_h + header_h + cell_h * len(rows)),
        "white",
    )
    draw = ImageDraw.Draw(panel)
    title_font = load_font(24, bold=True)
    header_font = load_font(22, bold=True)
    row_font = load_font(20, bold=True)
    draw.rectangle([0, 0, panel.size[0], top_h], fill=(245, 245, 245))
    draw.text((12, 12), f"Prediction: {pred}", fill=(20, 20, 20), font=title_font)

    draw.rectangle([0, top_h, panel.size[0], top_h + header_h], fill=(252, 252, 252))
    for col, method in enumerate(columns):
        x0 = label_w + col * cell_w
        bbox = draw.textbbox((0, 0), method, font=header_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x0 + (cell_w - tw) / 2
        ty = top_h + (header_h - th) / 2 - 1
        draw.text((tx, ty), method, fill=(25, 25, 25), font=header_font)

    for row, layer_name in enumerate(rows):
        y = top_h + header_h + row * cell_h
        draw.line([(0, y), (panel.size[0], y)], fill=(220, 220, 220), width=2)
        bbox = draw.textbbox((0, 0), layer_name, font=row_font)
        th = bbox[3] - bbox[1]
        draw.text((12, y + (cell_h - th) / 2 - 2), layer_name, fill=(35, 35, 35), font=row_font)
        add_grid_cell(panel, image, label_w + cell_pad, y + cell_pad)
        for col, method in enumerate(method_names, start=1):
            img = layer_panels[layer_name].get(method)
            if img is not None:
                x = label_w + col * cell_w + cell_pad
                add_grid_cell(panel, img, x, y + cell_pad)

    draw.line([(label_w, 0), (label_w, panel.size[1])], fill=(215, 215, 215), width=2)
    for col in range(len(columns) + 1):
        x = label_w + col * cell_w
        draw.line([(x, top_h), (x, panel.size[1])], fill=(235, 235, 235), width=1)
    draw.line([(0, top_h + header_h), (panel.size[0], top_h + header_h)], fill=(210, 210, 210), width=2)
    return panel


def visualize_folder(args, model, transform, device):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start : start + args.batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = torch.stack([transform(img) for img in images]).to(device)

        model.zero_grad(set_to_none=True)
        outputs = model(inputs)
        preds = outputs.argmax(dim=1).cpu().tolist()

        sam_maps = None
        grad_cam_maps = None
        smg_maps = None
        if args.visuals in ("sam", "both", "all"):
            sam_maps = model.sam_maps
        needs_grad = args.visuals in ("gradcam", "smg", "both", "all")
        if needs_grad:
            targets = outputs[torch.arange(outputs.shape[0], device=device), outputs.argmax(dim=1)]
            targets.sum().backward()
        if args.visuals in ("gradcam", "both", "all"):
            grad_cam_maps = model.build_grad_cam_maps()
        if args.visuals in ("smg", "all"):
            smg_maps = model.build_smg_maps()

        for i, path in enumerate(batch_paths):
            resized = images[i].resize((args.input_size, args.input_size), Image.BICUBIC)
            layer_panels = {}
            if sam_maps is not None:
                for name, sam in sam_maps.items():
                    if args.sam_time_view == "step":
                        for timestep in range(sam.shape[0]):
                            layer_panels.setdefault(name, {})[
                                f"SAM-t{timestep}"
                            ] = overlay_sam(
                                resized, sam[:, i], alpha=args.image_weight, timestep=timestep
                            )
                    else:
                        layer_panels.setdefault(name, {})["SAM"] = overlay_sam(
                            resized, sam[:, i], alpha=args.image_weight
                        )
            if grad_cam_maps is not None:
                for name, grad_cam in grad_cam_maps.items():
                    layer_panels.setdefault(name, {})["Grad-CAM"] = overlay_sam(
                        resized, grad_cam[:, i], alpha=args.image_weight
                    )
            if smg_maps is not None:
                for smg_label, per_layer_maps in smg_maps.items():
                    for name, smg in per_layer_maps.items():
                        layer_panels.setdefault(name, {})[smg_label] = overlay_sam(
                            resized, smg[:, i], alpha=args.image_weight
                        )
            sam_methods = (
                [f"SAM-t{t}" for t in range(args.time_steps)]
                if args.sam_time_view == "step"
                else ["SAM"]
            )
            smg_methods = []
            if smg_maps is not None:
                smg_methods = list(smg_maps.keys())
            method_order = sam_methods + ["Grad-CAM"] + smg_methods
            method_names = [
                method
                for method in method_order
                if any(method in layer for layer in layer_panels.values())
            ]
            panel = make_grid_panel(resized, layer_panels, method_names, preds[i])
            panel.save(output_dir / f"{path.stem}_pred{preds[i]}.jpg", quality=95)

        functional.reset_net(model)

    print(f"Saved {len(image_paths)} visualizations to {output_dir}")


@torch.no_grad()
def evaluate_valset(args, model, transform, device):
    dataset = build_val_dataset(args, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    total = 0
    top1_sum = 0.0
    top5_sum = 0.0
    for images, targets in tqdm(loader, desc="Validate"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))

        batch_size = images.size(0)
        total += batch_size
        top1_sum += acc1.item() * batch_size
        top5_sum += acc5.item() * batch_size
        functional.reset_net(model)

    print(f"Validation images: {total}")
    print(f"Top-1: {top1_sum / total:.2f}%")
    print(f"Top-5: {top5_sum / total:.2f}%")


def main():
    args = get_args()
    if not args.input_dir and not args.val_dir:
        raise ValueError("Set --input_dir for visualization or --val_dir for validation.")

    device = torch.device(args.device)
    transform = build_transform(args.input_size, args.norm)
    model = load_model(args, device, collect_sam=False)

    if args.val_dir:
        evaluate_valset(args, model, transform, device)
    if args.input_dir:
        model.set_target_layers(args.target_layers)
        model.enable_sam(
            args.visuals in ("sam", "both", "all"), tau=args.sam_tau, mode=args.sam_mode
        )
        model.enable_grad_cam(args.visuals in ("gradcam", "smg", "both", "all"))
        model.set_smg_options(sign=args.smg_sign)
        visualize_folder(args, model, transform, device)


if __name__ == "__main__":
    main()
