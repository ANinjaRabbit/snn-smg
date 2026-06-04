import argparse
from pathlib import Path

import torch
from PIL import Image

from report_vis_common import (
    build_transform,
    class_name,
    compute_smg_for_target,
    guided_smg_map,
    load_model,
    make_grid,
    parse_layer_names,
    reset_model,
)
from vis_utils import overlay_map


DEFAULT_EXAMPLES = [
    ("../img/dog_with_a_cowboy_hat.JPEG", "232,515"),
    ("../img/both_243_282.png", "243,282"),
]


def get_args():
    parser = argparse.ArgumentParser("Generate Guided-SMG comparison visualization")
    parser.add_argument("--output", default="../paper/figures/report_guided_smg.jpg")
    parser.add_argument("--checkpoint", default="../55M_kd_T4.pth")
    parser.add_argument("--model", default="metaspikformer_8_512")
    parser.add_argument("--num_classes", default=1000, type=int)
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--time_steps", default=4, type=int)
    parser.add_argument("--target_layers", default="cnn1,cnn2")
    parser.add_argument("--sam_tau", default=2.0, type=float)
    parser.add_argument("--image_weight", default=0.5, type=float)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def parse_targets(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main():
    args = get_args()
    device = torch.device(args.device)
    transform = build_transform(args.input_size)
    model = load_model(args, device)
    layer_names = parse_layer_names(args.target_layers)

    rows = []
    cells = []
    col_labels = ["Original", "SMG+", "Guided-SMG+", "SMG-abs", "Guided-SMG-abs"]

    for image_path, targets_text in DEFAULT_EXAMPLES:
        image = Image.open(image_path).convert("RGB")
        resized = image.resize((args.input_size, args.input_size), Image.BICUBIC)
        for target in parse_targets(targets_text):
            pred, smg_maps, _ = compute_smg_for_target(
                model, image, transform, device, target, guided=False
            )
            _, _, guided_grad = compute_smg_for_target(
                model, image, transform, device, target, guided=True
            )

            for layer_name in layer_names:
                smg_pos = smg_maps[layer_name]["SMG+"][:, 0].sum(dim=0)
                smg_abs = smg_maps[layer_name]["SMG-abs"][:, 0].sum(dim=0)
                guided_pos = guided_smg_map(guided_grad, smg_pos, sign="positive")
                guided_abs = guided_smg_map(guided_grad, smg_abs, sign="abs")
                rows.append(
                    f"{Path(image_path).stem}\n{layer_name}\n"
                    f"target {target}: {class_name(target)}\n"
                    f"pred {pred}: {class_name(pred)}"
                )
                cells.append(
                    [
                        resized,
                        overlay_map(resized, smg_pos, image_weight=args.image_weight),
                        overlay_map(resized, guided_pos, image_weight=args.image_weight),
                        overlay_map(resized, smg_abs, image_weight=args.image_weight),
                        overlay_map(resized, guided_abs, image_weight=args.image_weight),
                    ]
                )
    reset_model(model)

    make_grid(
        "Experiment 4: Guided Backpropagation Refinement for SMG",
        rows,
        col_labels,
        cells,
        args.output,
        cell_size=(args.input_size, args.input_size),
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
