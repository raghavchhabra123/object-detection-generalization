import argparse
import random
import shutil
import zipfile
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def unzip_if_needed(zip_path: Path, out_dir: Path):  # unzip the data if not done already
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] {out_dir} already exists")
        return

    print(f"[unzipping] {zip_path} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def find_pairs(images_dir: Path, labels_dir: Path): # pair images with their labels
    stems = []

    for img in images_dir.glob("*"):
        if img.suffix.lower() not in IMG_EXTS:
            continue

        label = labels_dir / f"{img.stem}.txt"

        if label.exists():
            stems.append(img.stem)

    return stems


def copy_split(stems, src_img, src_lbl, out_dir):  # copy pairs into their splits

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    for stem in stems:

        img = list(src_img.glob(stem + ".*"))[0]
        lbl = src_lbl / f"{stem}.txt"

        shutil.copy2(img, out_dir / "images" / img.name)
        shutil.copy2(lbl, out_dir / "labels" / lbl.name)


def main(): # unzip and create splits

    parser = argparse.ArgumentParser()

    parser.add_argument("--zip", default="data.zip")
    parser.add_argument("--raw_dir", default="data")
    parser.add_argument("--out_dir", default="dataset")

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)

    args = parser.parse_args()

    zip_path = Path(args.zip)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    unzip_if_needed(zip_path, raw_dir)

    images = raw_dir / "export" / "images"
    labels = raw_dir / "export" / "labels"

    stems = find_pairs(images, labels)

    random.seed(args.seed)
    random.shuffle(stems)

    n = len(stems)

    n_train = int(n * args.train)
    n_val = int(n * args.val)

    train_stems = stems[:n_train]
    val_stems = stems[n_train:n_train + n_val]
    test_stems = stems[n_train + n_val:]

    if out_dir.exists():
        shutil.rmtree(out_dir)

    copy_split(train_stems, images, labels, out_dir / "train")
    copy_split(val_stems, images, labels, out_dir / "val")
    copy_split(test_stems, images, labels, out_dir / "test")

    print(f"Total pairs: {n}")
    print(f"Train: {len(train_stems)}")
    print(f"Val: {len(val_stems)}")
    print(f"Test: {len(test_stems)}")


if __name__ == "__main__":
    main()