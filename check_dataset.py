from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image, UnidentifiedImageError


# Dataset configuration
DATA_DIR = Path("data/Metal Surface Defects Data")

SPLITS = ("train", "valid", "test")

EXPECTED_CLASSES = {
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
}

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def find_images(directory):
    """Return all supported image files inside a directory."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR.resolve()}"
        )

    print("=" * 65)
    print("METAL DEFECT DATASET VALIDATION")
    print("=" * 65)
    print(f"Dataset path: {DATA_DIR.resolve()}")

    all_images = []
    duplicate_groups = defaultdict(list)
    image_sizes = Counter()
    image_modes = Counter()
    corrupted_images = []
    split_counts = Counter()

    # 1. Check the dataset splits and their class folders.
    for split in SPLITS:
        split_dir = DATA_DIR / split

        if not split_dir.is_dir():
            print(f"\nERROR: Missing split directory: {split_dir}")
            continue

        class_dirs = {
            folder.name
            for folder in split_dir.iterdir()
            if folder.is_dir()
        }

        print(f"\n--- {split.upper()} ---")
        print(f"Class folders: {len(class_dirs)}")

        missing = EXPECTED_CLASSES - class_dirs
        unexpected = class_dirs - EXPECTED_CLASSES

        if missing:
            print(f"Missing classes: {sorted(missing)}")

        if unexpected:
            print(f"Unexpected class folders: {sorted(unexpected)}")

        for class_name in sorted(class_dirs):
            class_dir = split_dir / class_name
            images = find_images(class_dir)

            split_counts[split] += len(images)
            all_images.extend(images)

            print(f"{class_name:12s}: {len(images):4d} images")

    # 2. Open every image, inspect dimensions and detect duplicates.
    print("\n--- IMAGE INTEGRITY ---")

    for path in all_images:
        try:
            with Image.open(path) as image:
                image.load()

                size = image.size
                mode = image.mode
                pixel_data = image.convert("L").tobytes()

            image_sizes[size] += 1
            image_modes[mode] += 1

            # Hash decoded grayscale pixels, not just file bytes.
            pixel_hash = sha256(pixel_data).hexdigest()
            duplicate_key = (size, pixel_hash)

            duplicate_groups[duplicate_key].append(path)

        except (OSError, UnidentifiedImageError) as error:
            corrupted_images.append((path, str(error)))

    print(f"Total images: {len(all_images)}")
    print(f"Images by split: {dict(split_counts)}")
    print(f"Image dimensions: {dict(image_sizes)}")
    print(f"Original image modes: {dict(image_modes)}")
    print(f"Unreadable images: {len(corrupted_images)}")

    # 3. Report exact pixel duplicates.
    duplicates = [
        paths
        for paths in duplicate_groups.values()
        if len(paths) > 1
    ]

    print(f"\nDuplicate image groups: {len(duplicates)}")

    for paths in duplicates:
        print("\nIdentical image pixels:")
        for path in paths:
            print(f"  {path}")

        split_names = {
            path.relative_to(DATA_DIR).parts[0]
            for path in paths
        }

        if len(split_names) > 1:
            print("  WARNING: Duplicate images occur across splits.")

    # 4. Report unreadable files.
    if corrupted_images:
        print("\nUnreadable image details:")

        for path, error in corrupted_images:
            print(f"  {path}: {error}")

    # 5. Final summary.
    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    expected_counts = {
        "train": 1656,
        "valid": 72,
        "test": 72,
    }

    for split, expected in expected_counts.items():
        actual = split_counts.get(split, 0)
        status = "OK" if actual == expected else "CHECK"
        print(f"{split:8s}: {actual:4d} images | Expected {expected:4d} | {status}")

    if corrupted_images:
        print("ACTION REQUIRED: Investigate unreadable images.")
    elif any(
        len({
            path.relative_to(DATA_DIR).parts[0]
            for path in paths
        }) > 1
        for paths in duplicates
    ):
        print("ACTION REQUIRED: Investigate duplicates across data splits.")
    else:
        print("Image integrity check completed.")
        print("Review duplicate groups before training.")

    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()
