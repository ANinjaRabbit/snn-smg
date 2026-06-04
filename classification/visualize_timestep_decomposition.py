import argparse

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


def get_args():
    parser = argparse.ArgumentParser("Generate per-timestep SAM/SMG report visualization")
    parser.add_argument("--image", default="../img/dog_with_a_cowboy_hat.JPEG")
    parser.add_argument("--target_class", default=232, type=int)
    parser.add_argument("--output", default="../paper/figures/report_timestep_decomposition.jpg")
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
    layer_names = parse_layer_names(args.target_layers)

    image = Image.open(args.image).convert("RGB")
    resized = image.resize((args.input_size, args.input_size), Image.BICUBIC)
    output, pred = predict_and_collect(model, image, transform, device)
    target = pred if args.target_class < 0 else args.target_class

    model.zero_grad(set_to_none=True)
    clear_spike_grads(model)
    output[0, target].backward()

    rows = []
    col_labels = [f"t={t}" for t in range(args.time_steps)]
    cells = []
    for layer_name in layer_names:
        sam_steps = model.sam_maps[layer_name][:, 0]
        smg_steps = smg_from_spikes(
            model.selected_spikes[layer_name], sign="positive", per_timestep=True
        )[:, 0]
        smg_abs_steps = smg_from_spikes(
            model.selected_spikes[layer_name], sign="abs", per_timestep=True
        )[:, 0]
        rows.append(f"{layer_name}\nSAM-ISI\nclass-agnostic")
        cells.append(
            [overlay_map(resized, sam_steps[t], image_weight=args.image_weight) for t in range(args.time_steps)]
        )
        rows.append(f"{layer_name}\nSMG+\ntarget {target}: {class_name(target)}")
        cells.append(
            [overlay_map(resized, smg_steps[t], image_weight=args.image_weight) for t in range(args.time_steps)]
        )
        rows.append(f"{layer_name}\nSMG-abs\ntarget {target}: {class_name(target)}")
        cells.append(
            [
                overlay_map(resized, smg_abs_steps[t], image_weight=args.image_weight)
                for t in range(args.time_steps)
            ]
        )
    make_grid(
        f"Experiment 3: Per-Timestep Decomposition (CNN-1 and CNN-2, pred {pred}: {class_name(pred)})",
        rows,
        col_labels,
        cells,
        args.output,
        cell_size=(args.input_size, args.input_size),
    )
    reset_model(model)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
