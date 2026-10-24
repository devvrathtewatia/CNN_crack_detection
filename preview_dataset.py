from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont, ImageOps


DATA_DIR = Path("data/Metal Surface Defects Data")
OUTPUT_PATH = Path("outputs/class_samples.png")

CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]

SAMPLES_PER_CLASS = 3
IMAGE_SIZE = (150, 150)
SEED = 42


def main():
    rng = random.Random(SEED)

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR.resolve()}"
        )

    margin = 20
    gap_x = 15
    gap_y = 12
    cell_width = 180
    cell_height = 200
    header_height = 50

    canvas_width = 2 * margin + 3 * cell_width + 2 * gap_x
    canvas_height = (
        header_height
        + 2 * margin
        + len(CLASSES) * cell_height
        + (len(CLASSES) - 1) * gap_y
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        color="white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (margin, margin),
        "Metal Surface Defect Dataset - Training Samples",
        fill="black",
        font=font,
    )

    for row, class_name in enumerate(CLASSES):
        class_dir = DATA_DIR / "train" / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}"
            )

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {
                ".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"
            }
        )

        if not image_paths:
            raise ValueError(f"No images found in {class_dir}")

        selected = rng.sample(
            image_paths,
            k=min(SAMPLES_PER_CLASS, len(image_paths)),
        )

        row_y = margin + header_height + row * (cell_height + gap_y)

        draw.text(
            (margin, row_y),
            f"{class_name} ({len(image_paths)} training images)",
            fill="black",
            font=font,
        )

        for col, image_path in enumerate(selected):
            x = margin + col * (cell_width + gap_x)
            y = row_y + 20

            with Image.open(image_path) as image:
                # Preserve the original grayscale information.
                image = image.convert("L")
                thumbnail = ImageOps.fit(image, IMAGE_SIZE)

            # Convert to RGB only for the contact-sheet canvas.
            thumbnail = thumbnail.convert("RGB")
            canvas.paste(thumbnail, (x, y))

            draw.text(
                (x, y + IMAGE_SIZE[1] + 5),
                image_path.name,
                fill="black",
                font=font,
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT_PATH)

    print(f"Contact sheet saved to: {OUTPUT_PATH.resolve()}")
    print(f"Classes displayed: {len(CLASSES)}")
    print(f"Maximum samples per class: {SAMPLES_PER_CLASS}")


if __name__ == "__main__":
    main()
