from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from torchvision import transforms
from torchvision.models._meta import _IMAGENET_CATEGORIES

import models
from vis_utils import overlay_map


FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"


def load_font(size, bold=False):
    font_path = FONT_BOLD_PATH if bold else FONT_PATH
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


def class_name(index):
    return _IMAGENET_CATEGORIES[index] if 0 <= index < len(_IMAGENET_CATEGORIES) else str(index)


def parse_layer_names(target_layers):
    return [layer.strip() for layer in target_layers.split(",") if layer.strip()]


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
    model.set_target_layers(args.target_layers)
    model.enable_sam(True, tau=args.sam_tau, mode="isi")
    model.enable_grad_cam(True)
    model.set_smg_options(sign="positive")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = {
        k.replace("module.", ""): v
        for k, v in state_dict.items()
        if k.replace("module.", "") in model.state_dict()
        and model.state_dict()[k.replace("module.", "")].shape == v.shape
    }
    print(model.load_state_dict(state_dict, strict=False))
    model.to(device)
    model.eval()
    return model


def clear_spike_grads(model):
    for spikes in model.selected_spikes.values():
        spikes.grad = None


def smg_from_spikes(spikes, sign="positive", per_timestep=False):
    grads = spikes.grad
    if grads is None:
        raise RuntimeError("Gradients are missing. Run backward() before SMG.")
    activations = spikes.detach().float()
    grads = grads.detach().float()
    if sign == "positive":
        masked = torch.relu(activations * grads)
    elif sign == "abs":
        masked = activations * grads.abs()
    else:
        raise ValueError(f"Unsupported SMG sign: {sign}")
    if per_timestep:
        return masked.sum(dim=2)
    return masked.sum(dim=(0, 2)).unsqueeze(0)


def smg_variants_from_spikes(spikes, per_timestep=False):
    return {
        "SMG+": smg_from_spikes(spikes, sign="positive", per_timestep=per_timestep),
        "SMG-abs": smg_from_spikes(spikes, sign="abs", per_timestep=per_timestep),
    }


def predict_and_collect(model, image, transform, device):
    x = transform(image).unsqueeze(0).to(device)
    model.zero_grad(set_to_none=True)
    output = model(x)
    pred = int(output.argmax(dim=1).item())
    return output, pred


def register_guided_spike_hooks(model):
    handles = []

    def forward_hook(module, inputs, output):
        if not torch.is_tensor(output) or not output.requires_grad:
            return
        spike_mask = output.detach() > 0

        def guided_hook(grad):
            return grad.clamp(min=0.0) * spike_mask.to(dtype=grad.dtype)

        output.register_hook(guided_hook)

    for module in model.modules():
        if isinstance(module, MultiStepLIFNode):
            handles.append(module.register_forward_hook(forward_hook))
    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()


def compute_smg_for_target(model, image, transform, device, target, guided=False):
    reset_model(model)
    handles = register_guided_spike_hooks(model) if guided else []
    try:
        x = transform(image).unsqueeze(0).to(device)
        if guided:
            x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        output = model(x)
        pred = int(output.argmax(dim=1).item())
        target = pred if target < 0 else target

        model.zero_grad(set_to_none=True)
        clear_spike_grads(model)
        output[0, target].backward()

        smg_maps = {
            name: smg_variants_from_spikes(spikes)
            for name, spikes in model.selected_spikes.items()
        }
        input_grad = x.grad.detach()[0] if guided and x.grad is not None else None
        return pred, smg_maps, input_grad
    finally:
        remove_hooks(handles)


def guided_smg_map(input_grad, smg_map, sign="positive"):
    if input_grad is None:
        raise RuntimeError("Input gradients are missing. Run guided backprop first.")

    grad = input_grad.detach().float()
    if sign == "positive":
        saliency = grad.clamp(min=0.0).sum(dim=0)
    elif sign == "abs":
        saliency = grad.abs().sum(dim=0)
    else:
        raise ValueError(f"Unsupported guided SMG sign: {sign}")

    smg = smg_map.detach().float().unsqueeze(0).unsqueeze(0)
    smg = F.interpolate(
        smg,
        size=saliency.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    smg = smg - smg.min()
    smg = smg / (smg.max() + 1e-7)
    return saliency * smg


def make_grid(title, row_labels, col_labels, cells, output_path, cell_size=(224, 224)):
    cell_w, cell_h = cell_size
    label_w = 250
    top_h = 62
    header_h = 60
    pad = 10
    slot_w = cell_w + pad * 2
    slot_h = cell_h + pad * 2
    width = label_w + slot_w * len(col_labels)
    height = top_h + header_h + slot_h * len(row_labels)

    panel = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(panel)
    title_font = load_font(26, bold=True)
    header_font = load_font(22, bold=True)
    row_font = load_font(19, bold=True)

    draw.rectangle([0, 0, width, top_h], fill=(245, 245, 245))
    draw.text((14, 15), title, fill=(20, 20, 20), font=title_font)
    draw.rectangle([0, top_h, width, top_h + header_h], fill=(252, 252, 252))

    for col, label in enumerate(col_labels):
        x0 = label_w + col * slot_w
        bbox = draw.textbbox((0, 0), label, font=header_font)
        tx = x0 + (slot_w - (bbox[2] - bbox[0])) / 2
        ty = top_h + (header_h - (bbox[3] - bbox[1])) / 2 - 1
        draw.text((tx, ty), label, fill=(25, 25, 25), font=header_font)

    for row, label in enumerate(row_labels):
        y0 = top_h + header_h + row * slot_h
        draw.line([(0, y0), (width, y0)], fill=(220, 220, 220), width=2)
        bbox = draw.textbbox((0, 0), label, font=row_font)
        ty = y0 + (slot_h - (bbox[3] - bbox[1])) / 2 - 2
        draw.multiline_text((14, ty), label, fill=(35, 35, 35), font=row_font, spacing=4)
        for col, image in enumerate(cells[row]):
            x = label_w + col * slot_w + pad
            y = y0 + pad
            if image is not None:
                panel.paste(image.resize(cell_size, Image.BICUBIC), (x, y))
                draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(80, 80, 80), width=1)

    draw.line([(label_w, 0), (label_w, height)], fill=(215, 215, 215), width=2)
    draw.line([(0, top_h + header_h), (width, top_h + header_h)], fill=(210, 210, 210), width=2)
    for col in range(len(col_labels) + 1):
        x = label_w + col * slot_w
        draw.line([(x, top_h), (x, height)], fill=(235, 235, 235), width=1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output_path, quality=95)
    return panel


def reset_model(model):
    functional.reset_net(model)
