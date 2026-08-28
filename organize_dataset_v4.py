"""
File structure transfer script (V4)
====================
copy file from  smart_augmented_dataset_wounbed and  smart_augmented_dataset_granulation to training_set and validation_set

source structure:
  smart_augmented_dataset_wounbed/
    ├── train/
    │   ├── original/   {images/, labels/}
    │   ├── brightness/  {images/, labels/}
    │   ├── flip/        {images/, labels/}
    │   ├── histogram/   {images/, labels/}
    │   ├── mosaic/      {images/, labels/}
    │   ├── rotation/    {images/, labels/}
    │   └── zoom/        {images/, labels/}
    └── val/
        └── original/   {images/, labels/}

Destination structure:
  training_set/
    ├── original/    {images/, woundbed/, granulation/}
    ├── brightness/  {images/, woundbed/, granulation/}
    ├── flip/        {images/, woundbed/, granulation/}
    ├── histogram/   {images/, woundbed/, granulation/}
    ├── mosaic/      {images/, woundbed/, granulation/}
    ├── rotation/    {images/, woundbed/, granulation/}
    └── zoom/        {images/, woundbed/, granulation/}

  validation_set/
    └── original/    {images/, woundbed/, granulation/}

notice:
  - both smart_augmented_dataset_wounbed and  smart_augmented_dataset_granulation has same original image
  - _wounbed labels → woundbed
  - _granulation labels → granulation
"""

import os
import shutil
from pathlib import Path

# ===== path setting =====
BASE_DIR = Path(r"D:\Diabiet")

# source path (notice for recursive nameing )
WOUNDBED_SRC = BASE_DIR / "smart_augmented_dataset_aiselect_woundbed" / "smart_augmented_dataset_aiselect_woundbed"
GRANULATION_SRC = BASE_DIR / "smart_augmented_dataset_aiselect_granulation" / "smart_augmented_dataset_aiselect_granulation"

# destination path
TRAINING_SET = BASE_DIR / "training_set"
VALIDATION_SET = BASE_DIR / "validation_set"

# augmentation type
AUGMENTATION_TYPES = ["original", "brightness", "flip", "histogram", "mosaic", "rotation", "zoom","elastic","perspective"]


def clear_directory(dir_path: Path):
    """recreate destination folder"""
    if dir_path.exists():
        print(f"  [Cleanup] {dir_path}")
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)


def copy_files(src_dir: Path, dst_dir: Path, description: str = ""):
    """copy all file from source folder to distination folder"""
    if not src_dir.exists():
        print(f"  [Skip] source not exist: {src_dir}")
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    files = list(src_dir.iterdir())
    count = 0
    for f in files:
        if f.is_file():
            shutil.copy2(f, dst_dir / f.name)
            count += 1

    if description:
        print(f"  [Copy] {description}: {count} file(s)")
    return count


def organize_split(split_name: str, src_split: str, target_dir: Path, augmentations: list):
    """
    restructure split (train 或 val) data

    Parameters:
        split_name: display name (eg. "training set" 或 "validation set")
        src_split: name of source sub dir  ("train" or "val")
        target_dir: distination root (training_set or validation_set)
        augmentations: agumentation type to process
    """
    print(f"\n{'='*60}")
    print(f"Process {split_name} → {target_dir}")
    print(f"{'='*60}")

    total_images = 0
    total_woundbed = 0
    total_granulation = 0

    for aug in augmentations:
        print(f"\n--- {aug} ---")

        # source path
        wb_images_src = WOUNDBED_SRC / src_split / aug / "images"
        wb_labels_src = WOUNDBED_SRC / src_split / aug / "labels"
        gr_labels_src = GRANULATION_SRC / src_split / aug / "labels"

        # destination path
        images_dst = target_dir / aug / "images"
        woundbed_dst = target_dir / aug / "woundbed"
        granulation_dst = target_dir / aug / "granulation"

        # copy images（both dataset images are same，only need to copy once）
        n_img = copy_files(wb_images_src, images_dst, f"{aug}/images")
        total_images += n_img

        # copy woundbed labels（wounbed labels）
        n_wb = copy_files(wb_labels_src, woundbed_dst, f"{aug}/woundbed")
        total_woundbed += n_wb

        # copy granulation labels（granulation labels）
        n_gr = copy_files(gr_labels_src, granulation_dst, f"{aug}/granulation")
        total_granulation += n_gr

    print(f"\n{split_name} summerize:")
    print(f"  Images:      {total_images}")
    print(f"  Woundbed:    {total_woundbed}")
    print(f"  Granulation: {total_granulation}")

    return total_images, total_woundbed, total_granulation


def verify_integrity(target_dir: Path, augmentations: list, name: str):
    """validate source integrity"""
    print(f"\n{'='*60}")
    print(f"validate {name} integrity")
    print(f"{'='*60}")

    all_ok = True
    for aug in augmentations:
        images_dir = target_dir / aug / "images"
        woundbed_dir = target_dir / aug / "woundbed"
        granulation_dir = target_dir / aug / "granulation"

        n_img = len(list(images_dir.glob("*"))) if images_dir.exists() else 0
        n_wb = len(list(woundbed_dir.glob("*"))) if woundbed_dir.exists() else 0
        n_gr = len(list(granulation_dir.glob("*"))) if granulation_dir.exists() else 0

        # check if file count match
        status = "✓" if n_img == n_wb == n_gr else "✗"
        if status == "✗":
            all_ok = False

        print(f"  [{status}] {aug:12s}: images={n_img}, woundbed={n_wb}, granulation={n_gr}")

        # check if file name match
        if images_dir.exists() and woundbed_dir.exists() and granulation_dir.exists():
            img_names = set(f.name for f in images_dir.iterdir() if f.is_file())
            wb_names = set(f.name for f in woundbed_dir.iterdir() if f.is_file())
            gr_names = set(f.name for f in granulation_dir.iterdir() if f.is_file())

            missing_wb = img_names - wb_names
            missing_gr = img_names - gr_names

            if missing_wb:
                print(f"      ⚠ woundbed missing: {list(missing_wb)[:3]}...")
                all_ok = False
            if missing_gr:
                print(f"      ⚠ granulation missing: {list(missing_gr)[:3]}...")
                all_ok = False

    return all_ok


def check_no_leakage(training_dir: Path, validation_dir: Path):
    """check if training and validation data missing"""
    print(f"\n{'='*60}")
    print("training vs validation")
    print(f"{'='*60}")

    # collect all training image name
    train_original = training_dir / "original" / "images"
    val_original = validation_dir / "original" / "images"

    if not train_original.exists() or not val_original.exists():
        print("  [Slip] Source dir not exist")
        return

    train_names = set(f.name for f in train_original.iterdir() if f.is_file())
    val_names = set(f.name for f in val_original.iterdir() if f.is_file())

    overlap = train_names & val_names
    if overlap:
        print(f"  [✗] Discover {len(overlap)} duplicate!")
        for name in list(overlap)[:5]:
            print(f"      - {name}")
    else:
        print(f"  [✓] no data missing (training: {len(train_names)}, validate: {len(val_names)})")


def main():
    print("=" * 60)
    print("organize dataset V4")
    print("=" * 60)

    # check if source dir exist
    for src, name in [(WOUNDBED_SRC, "wounbde"), (GRANULATION_SRC, "granulation")]:
        if not src.exists():
            print(f"[Error] Source dir not exist: {src}")
            return
        print(f"[✓] found {name}: {src}")

    # Step 1: clean up training_set and validation_set
    print("\n--- Step 1: cleanup old data ---")
    clear_directory(TRAINING_SET)
    clear_directory(VALIDATION_SET)

    # Step 2: organize training dataset（7 kinds augmentations）
    train_stats = organize_split(
        split_name="training dataset",
        src_split="train",
        target_dir=TRAINING_SET,
        augmentations=AUGMENTATION_TYPES
    )

    # Step 3: organize validation dataset（only original）
    val_stats = organize_split(
        split_name="validation dataset",
        src_split="val",
        target_dir=VALIDATION_SET,
        augmentations=["original"]
    )

    # Step 4: validate integrity
    train_ok = verify_integrity(TRAINING_SET, AUGMENTATION_TYPES, "training set")
    val_ok = verify_integrity(VALIDATION_SET, ["original"], "validation set")

    # Step 5: check data missing
    check_no_leakage(TRAINING_SET, VALIDATION_SET)

    # summerize
    print(f"\n{'='*60}")
    print("organize finished!")
    print(f"{'='*60}")
    print(f"training dataset: {TRAINING_SET}")
    print(f"  - augmentations: {', '.join(AUGMENTATION_TYPES)}")
    print(f"  - Images: {train_stats[0]}, Woundbed: {train_stats[1]}, Granulation: {train_stats[2]}")
    print(f"validation dataset: {VALIDATION_SET}")
    print(f"  - Images: {val_stats[0]}, Woundbed: {val_stats[1]}, Granulation: {val_stats[2]}")
    print(f"training set integrity: {'✓ Pass' if train_ok else '✗ Fail'}")
    print(f"validation set integrity: {'✓ Pass' if val_ok else '✗ Fail'}")


if __name__ == "__main__":
    main()
