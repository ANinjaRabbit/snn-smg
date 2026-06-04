import argparse
import shutil
import tarfile
from pathlib import Path

import scipy.io


def get_args():
    parser = argparse.ArgumentParser("Prepare ImageNet-1K validation set")
    parser.add_argument("--val_tar", required=True, help="ILSVRC2012_img_val.tar")
    parser.add_argument("--devkit", required=True, help="ILSVRC2012_devkit_t12.tar.gz")
    parser.add_argument("--output_dir", required=True, help="output ImageFolder val dir")
    parser.add_argument("--keep_flat", action="store_true", help="keep extracted flat images")
    return parser.parse_args()


def extract_val_images(val_tar, flat_dir):
    flat_dir.mkdir(parents=True, exist_ok=True)
    if (flat_dir / "ILSVRC2012_val_00000001.JPEG").exists():
        print("Flat validation images already exist; skipping extraction.")
        return
    with tarfile.open(val_tar) as tar:
        tar.extractall(flat_dir)


def field(record, name):
    value = getattr(record, name, None)
    if value is None and getattr(record, "dtype", None) is not None:
        value = record[name]
    if hasattr(value, "item"):
        value = value.item()
    return value


def read_meta(devkit_path, work_dir):
    devkit_dir = work_dir / "devkit"
    if not devkit_dir.exists():
        devkit_dir.mkdir(parents=True)
        with tarfile.open(devkit_path) as tar:
            tar.extractall(devkit_dir)

    root = devkit_dir / "ILSVRC2012_devkit_t12"
    meta = scipy.io.loadmat(root / "data" / "meta.mat", squeeze_me=True)
    gt_path = root / "data" / "ILSVRC2012_validation_ground_truth.txt"

    synsets = meta["synsets"]
    id_to_wnid = {
        int(field(s, "ILSVRC2012_ID")): str(field(s, "WNID"))
        for s in synsets
        if int(field(s, "num_children")) == 0
    }
    labels = [int(x) for x in gt_path.read_text().splitlines()]
    return [id_to_wnid[label] for label in labels]


def organize(flat_dir, output_dir, wnids):
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, wnid in enumerate(wnids, start=1):
        image = flat_dir / f"ILSVRC2012_val_{index:08d}.JPEG"
        if not image.exists():
            raise FileNotFoundError(image)
        target_dir = output_dir / wnid
        target_dir.mkdir(exist_ok=True)
        shutil.move(str(image), target_dir / image.name)


def main():
    args = get_args()
    output_dir = Path(args.output_dir)
    work_dir = output_dir.parent / f".{output_dir.name}_prepare"
    flat_dir = work_dir / "flat"

    print("Extracting validation images...")
    extract_val_images(args.val_tar, flat_dir)

    print("Reading devkit labels...")
    wnids = read_meta(args.devkit, work_dir)

    print("Organizing ImageFolder validation set...")
    organize(flat_dir, output_dir, wnids)

    if not args.keep_flat:
        shutil.rmtree(flat_dir, ignore_errors=True)

    print(f"Done: {output_dir}")


if __name__ == "__main__":
    main()
