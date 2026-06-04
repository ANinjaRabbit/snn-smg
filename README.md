# Spike-Driven Transformer V2 SAM Visualization

This is a simplified inference-only version of the original classification code.
It loads images from a folder and saves Spike Activation Map visualizations from
the first two CNN blocks. It can also evaluate a full labeled validation set.

## Usage

```shell
cd classification

python test_visualize.py \
  --input_dir /path/to/images \
  --output_dir outputs/sam \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 1000 \
  --time_steps 4 \
  --visuals both \
  --target_layers cnn,attn3_0
```

For CIFAR-10 checkpoints, use:

```shell
python test_visualize.py \
  --input_dir /path/to/images \
  --output_dir outputs/sam \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 10 \
  --norm cifar10
```

Each output image is a grid: rows are layers, columns are visualization methods
(`Original`, `SAM`, `Grad-CAM`, `SMG`).

`--visuals` can be `sam`, `gradcam`, `smg`, `both`, or `all`. The Grad-CAM
option implements the SNN-crafted Grad-CAM definition used as a comparison
method in the SAM paper: target-class gradients are averaged over time and
space to weight spike activations, followed by ReLU and normalization.

`smg` means Sum of Masked Gradient: spike activations are multiplied pointwise by
their target-class gradients, then summed over time and channels to form a
heatmap. SMG can be adjusted with `--smg_sign positive|abs`.
Use `--smg_grad_norm mean` to normalize gradients by their mean absolute value
before multiplication.

`--sam_mode` can be `rate` or `isi`. The default `rate` mode visualizes the spike
firing probability, which is usually more stable for models with few timesteps.
`--sam_time_view sum|step` controls whether SAM is shown as one time-summed map
or one column per timestep. Per-timestep display is most useful with `isi`.

`--target_layers` defaults to `cnn,attn3_0`, which visualizes the first two CNN
blocks plus the shallowest attention block. You can choose specific layers such
as `cnn`, `attn3_0`, `attn4_1`, or all attention layers with `attn`.

## Full Validation

Prepare the official ImageNet-1K validation tarball first:

```shell
cd classification

python prepare_imagenet_val.py \
  --val_tar /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --output_dir /path/to/imagenet_val
```

For ImageFolder-style validation data:

```shell
cd classification

python test_visualize.py \
  --val_dir /path/to/val \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 1000 \
  --time_steps 4
```

The validation folder should follow the standard `ImageFolder` structure:

```text
val/
  class_0/
    image.jpg
  class_1/
    image.jpg
```

For CIFAR-10 validation:

```shell
python test_visualize.py \
  --val_dir /path/to/cifar10_root \
  --eval_dataset cifar10 \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 10 \
  --norm cifar10
```

You can pass both `--val_dir` and `--input_dir` in one run; validation runs first,
then visualization images are saved.

## Main Files

- `classification/models.py`: Meta-SpikeFormer model and SAM collection.
- `classification/test_visualize.py`: folder-based inference and visualization.
- `classification/prepare_imagenet_val.py`: ImageNet validation-set organizer.
