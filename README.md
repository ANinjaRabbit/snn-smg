# Spike-Driven Transformer V2 Visualization

This repository is a compact inference and visualization workspace for
Spike-Driven Transformer V2. Training and finetuning code has been removed. The
main entry points are:

- folder/image visualization with SAM, SNN-crafted Grad-CAM, and SMG
- ImageFolder or CIFAR-10 validation
- ImageNet-1K validation-set preparation
- deletion/insertion faithfulness evaluation

## Visualization

```shell
cd classification

python test_visualize.py \
  --input_dir /path/to/images \
  --output_dir outputs/vis \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 1000 \
  --time_steps 4 \
  --visuals all \
  --sam_mode isi \
  --smg_sign all \
  --target_layers cnn
```

Each output image is a grid. Rows are target layers and columns are methods
(`Original`, `SAM`, `Grad-CAM`, `SMG+`, `SMG-abs`). The default target layer
group is `cnn`, which expands to `cnn1,cnn2`. Attention layers can still be
requested explicitly, for example `--target_layers attn3_0`.

Useful options:

- `--visuals sam|gradcam|smg|both|all`
- `--smg_sign positive|abs|all`
- `--sam_mode isi|rate`
- `--sam_time_view sum|step`
- `--image_weight 0.5`

## Validation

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

For CIFAR-10 checkpoints:

```shell
python test_visualize.py \
  --val_dir /path/to/cifar10_root \
  --eval_dataset cifar10 \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 10 \
  --norm cifar10
```

## Prepare ImageNet-1K Validation

```shell
cd classification

python prepare_imagenet_val.py \
  --val_tar /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --output_dir /path/to/imagenet_val
```

The output is an ImageFolder-compatible validation directory.

## Faithfulness Metrics

`evaluate_faithfulness.py` computes deletion AUC, insertion AUC, and confidence
drop at 10/20/30 percent removed patches.

```shell
cd classification

python evaluate_faithfulness.py \
  --val_dir /path/to/imagenet_val \
  --checkpoint /path/to/checkpoint.pth \
  --model metaspikformer_8_512 \
  --num_classes 1000 \
  --time_steps 4 \
  --target_layers cnn1,cnn2 \
  --methods sam,gradcam,smg \
  --num_classes_sample 1000 \
  --samples_per_class 1 \
  --steps 10 \
  --batch_size 4 \
  --output_csv outputs/faithfulness.csv
```

The script prints averaged metrics by method/layer and saves all per-image rows
to CSV.

## Main Files

- `classification/models.py`: Meta-SpikeFormer model and attribution hooks.
- `classification/test_visualize.py`: folder visualization and validation.
- `classification/evaluate_faithfulness.py`: deletion/insertion metrics.
- `classification/prepare_imagenet_val.py`: ImageNet validation organizer.
- `classification/vis_utils.py`: heatmap normalization and overlay rendering.
