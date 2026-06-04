import argparse
from pathlib import Path

import torch
from PIL import Image

from report_vis_common import (
    build_transform,
    class_name,
    clear_spike_grads,
    load_model,
    make_grid,
    parse_layer_names,
    predict_and_collect,
    reset_model,
    smg_from_spikes,
)
from vis_utils import overlay_map


DEFAULT_EXAMPLES = [
    ("../img/dog_with_a_cowboy_hat.JPEG", "232,515"),
    ("../img/both_243_282.png", "243,282"),
]


def get_args():
    parser = argparse.ArgumentParser("Generate class-specific multi-object report visualizations")
    parser.add_argument("--output", default="../paper/figures/report_multiclass_targets.jpg")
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
    col_labels = ["Original", "SAM-ISI"]
    target_lists = [parse_targets(targets) for _, targets in DEFAULT_EXAMPLES]
    col_labels += ["Grad-CAM A", "SMG+ A", "SMG-abs A", "Grad-CAM B", "SMG+ B", "SMG-abs B"]

    for (image_path, _), targets in zip(DEFAULT_EXAMPLES, target_lists):
        image = Image.open(image_path).convert("RGB")
        resized = image.resize((args.input_size, args.input_size), Image.BICUBIC)
        output, pred = predict_and_collect(model, image, transform, device)

        target_text = "\n".join([f"{t}: {class_name(t)}" for t in targets])
        per_target_maps = []
        for target in targets:
            model.zero_grad(set_to_none=True)
            clear_spike_grads(model)
            output[0, target].backward(retain_graph=True)
            grad_cam_maps = model.build_grad_cam_maps()
            smg_maps = {
                layer_name: {
                    "SMG+": smg_from_spikes(spikes, sign="positive"),
                    "SMG-abs": smg_from_spikes(spikes, sign="abs"),
                }
                for layer_name, spikes in model.selected_spikes.items()
            }
            per_target_maps.append((grad_cam_maps, smg_maps))

        for layer_name in layer_names:
            sam = model.sam_maps[layer_name][:, 0].sum(dim=0)
            row_cells = [resized, overlay_map(resized, sam, image_weight=args.image_weight)]
            for grad_cam_maps, smg_maps in per_target_maps:
                grad_cam = grad_cam_maps[layer_name][:, 0].sum(dim=0)
                smg_pos = smg_maps[layer_name]["SMG+"][:, 0].sum(dim=0)
                smg_abs = smg_maps[layer_name]["SMG-abs"][:, 0].sum(dim=0)
                row_cells.append(overlay_map(resized, grad_cam, image_weight=args.image_weight))
                row_cells.append(overlay_map(resized, smg_pos, image_weight=args.image_weight))
                row_cells.append(overlay_map(resized, smg_abs, image_weight=args.image_weight))
            while len(row_cells) < len(col_labels):
                row_cells.append(None)
            rows.append(f"{Path(image_path).stem}\n{layer_name}\npred {pred}: {class_name(pred)}\n{target_text}")
            cells.append(row_cells)
        reset_model(model)

    make_grid(
        "Experiment 2: Class-Specific Attribution on Multi-Object Images",
        rows,
        col_labels,
        cells,
        args.output,
        cell_size=(args.input_size, args.input_size),
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
