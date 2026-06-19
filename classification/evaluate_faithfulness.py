import argparse
import csv
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from spikingjelly.clock_driven import functional
from torchvision import datasets, transforms
from tqdm import tqdm

import models


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_args():
    parser = argparse.ArgumentParser("Deletion/Insertion faithfulness metrics")
    parser.add_argument("--input_dir", default="", help="folder of images")
    parser.add_argument("--val_dir", default="", help="ImageFolder validation dir")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_csv", default="outputs/faithfulness.csv")
    parser.add_argument("--model", default="metaspikformer_8_512")
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--time_steps", type=int, default=4)
    parser.add_argument("--target_layers", default="cnn1,cnn2")
    parser.add_argument("--methods", default="sam,gradcam,smg")
    parser.add_argument("--target", default="pred", choices=["pred", "label"])
    parser.add_argument("--fixed_target", type=int, default=-1)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--num_classes_sample", type=int, default=0)
    parser.add_argument("--samples_per_class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--score", default="prob", choices=["prob", "logit"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="use mixed precision for perturbation scoring")
    parser.add_argument("--sam_tau", type=float, default=2.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def find_images(input_dir):
    return [(p, None) for p in sorted(Path(input_dir).rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]


def sample_imagefolder(dataset, num_classes, samples_per_class, seed):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for path, label in dataset.samples:
        by_class[label].append(path)
    labels = sorted(by_class)
    if num_classes > 0:
        labels = sorted(rng.sample(labels, min(num_classes, len(labels))))
    count = max(1, samples_per_class) if num_classes > 0 else samples_per_class
    records = []
    for label in labels:
        paths = sorted(by_class[label])
        chosen = rng.sample(paths, min(count, len(paths))) if count > 0 else paths
        records.extend((Path(path), label) for path in chosen)
    return records


def build_records(args):
    if args.val_dir:
        dataset = datasets.ImageFolder(args.val_dir)
        if args.num_classes_sample > 0 or args.samples_per_class > 0:
            records = sample_imagefolder(
                dataset, args.num_classes_sample, args.samples_per_class, args.seed
            )
        else:
            records = [(Path(path), label) for path, label in dataset.samples]
    else:
        records = find_images(args.input_dir)
    if args.max_images > 0:
        records = records[: args.max_images]
    if not records:
        raise FileNotFoundError("No images found. Set --input_dir or --val_dir.")
    return records


def build_transform(input_size):
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def load_model(args, device):
    model = models.__dict__[args.model](num_classes=args.num_classes)
    model.T = args.time_steps
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = {
        k.replace("module.", ""): v
        for k, v in state_dict.items()
        if k.replace("module.", "") in model.state_dict()
        and model.state_dict()[k.replace("module.", "")].shape == v.shape
    }
    print(model.load_state_dict(state_dict, strict=False))
    model.to(device).eval()
    return model


def target_score(output, target, score_type):
    output = output.float()
    if score_type == "logit":
        return output[:, target]
    return output.softmax(dim=1)[:, target]


@torch.no_grad()
def score_batch(model, images, target, score_type, batch_size, amp=False):
    scores = []
    for start in range(0, images.shape[0], batch_size):
        functional.reset_net(model)
        amp_context = torch.amp.autocast("cuda") if amp and images.is_cuda else nullcontext()
        with amp_context:
            output = model(images[start : start + batch_size])
        scores.append(target_score(output, target, score_type).detach().cpu())
    functional.reset_net(model)
    return torch.cat(scores)


def resize_map(value_map, size):
    value_map = value_map.detach().float().unsqueeze(0).unsqueeze(0)
    value_map = F.interpolate(value_map, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    value_map = value_map - value_map.min()
    return value_map / (value_map.max() + 1e-7)


def patch_order(value_map, patch_size):
    if value_map.shape[-1] % patch_size != 0 or value_map.shape[-2] % patch_size != 0:
        raise ValueError("--input_size must be divisible by --patch_size")
    pooled = F.avg_pool2d(value_map[None, None], kernel_size=patch_size, stride=patch_size)[0, 0]
    return pooled.flatten().argsort(descending=True)


def patch_mask(order, keep_count, grid_size, patch_size, image_size, device):
    patch = torch.zeros(grid_size * grid_size, device=device)
    if keep_count > 0:
        patch[order[:keep_count]] = 1.0
    patch = patch.view(1, 1, grid_size, grid_size)
    return F.interpolate(patch, size=(image_size, image_size), mode="nearest")[0]


def perturbation_curves_for_maps(model, image, maps, target, args):
    model.enable_sam(False)
    model.enable_grad_cam(False)
    size = image.shape[-1]
    grid_size = size // args.patch_size
    total = grid_size * grid_size
    fractions = torch.linspace(0, 1, args.steps + 1)
    baseline = torch.zeros_like(image)
    results = {
        key: {"del": torch.empty(len(fractions)), "ins": torch.empty(len(fractions))}
        for key in maps
    }
    buffer, meta = [], []

    def flush():
        if not buffer:
            return
        batch = torch.stack(buffer)
        scores = score_batch(model, batch, target, args.score, len(buffer), args.amp)
        for (key, kind, idx), score in zip(meta, scores):
            results[key][kind][idx] = score
        buffer.clear()
        meta.clear()
        del batch

    for key, value_map in maps.items():
        order = patch_order(resize_map(value_map, size), args.patch_size).to(image.device)
        for idx, fraction in enumerate(fractions):
            keep_count = int(round(float(fraction) * total))
            mask = patch_mask(order, keep_count, grid_size, args.patch_size, size, image.device)
            buffer.append(image * (1.0 - mask) + baseline * mask)
            meta.append((key, "del", idx))
            if len(buffer) >= args.batch_size:
                flush()
            buffer.append(baseline * (1.0 - mask) + image * mask)
            meta.append((key, "ins", idx))
            if len(buffer) >= args.batch_size:
                flush()
    flush()

    curves = {}
    for key, per_kind in results.items():
        del_scores = per_kind["del"]
        ins_scores = per_kind["ins"]
        curves[key] = (
            fractions,
            del_scores,
            ins_scores,
            torch.trapz(del_scores, fractions).item(),
            torch.trapz(ins_scores, fractions).item(),
        )
    return curves


def confidence_drops(fractions, del_scores, original_score):
    drops = {}
    for pct in (0.1, 0.2, 0.3):
        idx = torch.argmin(torch.abs(fractions - pct)).item()
        drops[f"drop_{int(pct * 100)}"] = original_score - del_scores[idx].item()
    return drops


def compute_maps(model, image, label, args):
    use_sam = "sam" in args.methods or "all" in args.methods
    use_grad = any(m in args.methods for m in ("gradcam", "smg", "all"))

    model.set_target_layers(args.target_layers)
    model.enable_sam(use_sam, tau=args.sam_tau, mode="isi")
    model.enable_grad_cam(use_grad)
    model.set_smg_options(sign="all")

    functional.reset_net(model)
    model.zero_grad(set_to_none=True)
    output = model(image.unsqueeze(0))
    pred = int(output.argmax(dim=1).item())
    if args.fixed_target >= 0:
        target = args.fixed_target
    elif args.target == "label" and label is not None:
        target = int(label)
    else:
        target = pred

    original_score = target_score(output, target, args.score).item()
    if use_grad:
        model.zero_grad(set_to_none=True)
        output[0, target].backward()

    maps = {}
    if use_sam:
        for layer, sam in model.sam_maps.items():
            maps[("SAM", layer)] = sam[:, 0].sum(dim=0).detach()
    if "gradcam" in args.methods or "all" in args.methods:
        for layer, cam in model.build_grad_cam_maps().items():
            maps[("Grad-CAM", layer)] = cam[:, 0].sum(dim=0).detach()
    if "smg" in args.methods or "all" in args.methods:
        for method, per_layer in model.build_smg_maps().items():
            for layer, smg in per_layer.items():
                maps[(method, layer)] = smg[:, 0].sum(dim=0).detach()

    functional.reset_net(model)
    return pred, target, original_score, maps


def main():
    args = get_args()
    if not args.input_dir and not args.val_dir:
        raise ValueError("Set --input_dir or --val_dir.")
    args.methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
    invalid_methods = args.methods - {"sam", "gradcam", "smg", "all"}
    if invalid_methods:
        raise ValueError(f"Unknown methods: {sorted(invalid_methods)}")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)
    transform = build_transform(args.input_size)
    model = load_model(args, device)
    records = build_records(args)
    rows = []

    for path, label in tqdm(records, desc="Faithfulness"):
        image_pil = Image.open(path).convert("RGB")
        image = transform(image_pil).to(device)
        pred, target, original_score, maps = compute_maps(model, image, label, args)

        curves = perturbation_curves_for_maps(model, image, maps, target, args)
        for (method, layer), (fractions, del_scores, ins_scores, del_auc, ins_auc) in curves.items():
            row = {
                "image": str(path),
                "label": "" if label is None else int(label),
                "pred": pred,
                "target": target,
                "method": method,
                "layer": layer,
                "original_score": original_score,
                "deletion_auc": del_auc,
                "insertion_auc": ins_auc,
            }
            row.update(confidence_drops(fractions, del_scores, original_score))
            rows.append(row)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No faithfulness rows were produced. Check --methods and --target_layers.")
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["layer"])].append(row)
    print(f"\nSaved {len(rows)} rows to {output_csv}")
    image_rows = {row["image"]: row for row in rows}
    labeled = [row for row in image_rows.values() if row["label"] != ""]
    if labeled:
        correct = sum(int(row["pred"]) == int(row["label"]) for row in labeled)
        print(f"images: {len(image_rows)}, labeled accuracy: {correct}/{len(labeled)} = {correct / len(labeled):.2%}")
    print("method, layer, deletion_auc(lower), insertion_auc(higher), drop10/20/30(higher)")
    for (method, layer), items in sorted(groups.items()):
        mean = lambda key: sum(float(r[key]) for r in items) / len(items)
        print(
            f"{method}, {layer}, "
            f"{mean('deletion_auc'):.4f}, {mean('insertion_auc'):.4f}, "
            f"{mean('drop_10'):.4f}, {mean('drop_20'):.4f}, {mean('drop_30'):.4f}"
        )
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"peak cuda memory allocated: {peak_gb:.2f} GiB")


if __name__ == "__main__":
    main()
