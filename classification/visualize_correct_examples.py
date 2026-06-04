import argparse
from pathlib import Path

import torch
from PIL import Image

from report_vis_common import (
    build_transform,
    class_name,
    load_model,
    make_grid,
    parse_layer_names,
    predict_and_collect,
    reset_model,
    smg_variants_from_spikes,
)
from vis_utils import overlay_map


def get_args():
    parser = argparse.ArgumentParser("Generate correct-prediction report visualizations")
    parser.add_argument(
        "--images",
        nargs="+",
        default=[
            "data/imagenet/n02090379/ILSVRC2012_val_00001862.JPEG",
            "data/imagenet/n02088238/ILSVRC2012_val_00026622.JPEG",
        ],
    )
    parser.add_argument("--output", default="../paper/figures/report_correct_predictions.jpg")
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


def main():
    args = get_args()
    device = torch.device(args.device)
    transform = build_transform(args.input_size)
    model = load_model(args, device)

    rows = []
    cells = []
    layer_names = parse_layer_names(args.target_layers)
    for image_path in args.images:
        image = Image.open(image_path).convert("RGB")
        resized = image.resize((args.input_size, args.input_size), Image.BICUBIC)
        output, pred = predict_and_collect(model, image, transform, device)
        output[0, pred].backward()

        grad_cam_maps = model.build_grad_cam_maps()
        smg_maps = {
            layer_name: smg_variants_from_spikes(spikes)
            for layer_name, spikes in model.selected_spikes.items()
        }

        short_name = Path(image_path).stem.replace("ILSVRC2012_", "")
        for layer_name in layer_names:
            sam = model.sam_maps[layer_name][:, 0].sum(dim=0)
            grad_cam = grad_cam_maps[layer_name][:, 0].sum(dim=0)
            smg_pos = smg_maps[layer_name]["SMG+"][:, 0].sum(dim=0)
            smg_abs = smg_maps[layer_name]["SMG-abs"][:, 0].sum(dim=0)
            rows.append(f"{short_name}\n{layer_name}\npred {pred}: {class_name(pred)}")
            cells.append(
                [
                    resized,
                    overlay_map(resized, sam, image_weight=args.image_weight),
                    overlay_map(resized, grad_cam, image_weight=args.image_weight),
                    overlay_map(resized, smg_pos, image_weight=args.image_weight),
                    overlay_map(resized, smg_abs, image_weight=args.image_weight),
                ]
            )
        reset_model(model)

    make_grid(
        "Experiment 1: Correct Predictions (CNN-1 and CNN-2, T=4)",
        rows,
        ["Original", "SAM-ISI", "Grad-CAM", "SMG+", "SMG-abs"],
        cells,
        args.output,
        cell_size=(args.input_size, args.input_size),
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
