from collections import Counter
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# =============================================================================
# Constants
# =============================================================================

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_TO_LABEL = {"healthy": 0, "diseased": 1}

# ImageNet channel stats expected by pretrained ResNet-18
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# 1. Load & Inspect Raw Dataset
# =============================================================================

def load_paths_and_labels(data_dir):
    """Scan healthy/ and diseased/ folders and return parallel (paths, labels) lists."""
    data_dir = Path(data_dir)
    paths = []
    labels = []

    for class_name, label in CLASS_TO_LABEL.items():
        class_folder = data_dir / class_name
        for img_path in sorted(class_folder.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in VALID_EXTENSIONS:
                paths.append(img_path)
                labels.append(label)

    return paths, labels


def inspect_dataset(paths, labels):
    """Audit class balance, color modes, image dimensions, broken files, and prefix overlap."""
    class_counts = Counter(labels)
    modes = Counter()
    widths, heights = [], []
    bad_files = []
    prefixes_by_label = {0: set(), 1: set()}

    for path, label in zip(paths, labels):
        prefixes_by_label[label].add(path.stem.split("_")[0])
        try:
            with Image.open(path) as img:
                modes[img.mode] += 1
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception as e:
            bad_files.append((path, str(e)))

    overlap = prefixes_by_label[0] & prefixes_by_label[1]

    print(f"Total images: {len(paths)}")
    print(f"Class counts (0=healthy, 1=diseased): {dict(class_counts)}")
    print(f"Color modes: {dict(modes)}")
    print(f"Unreadable files: {len(bad_files)}")
    if widths:
        print(f"Width  min/max: {min(widths)} / {max(widths)}")
        print(f"Height min/max: {min(heights)} / {max(heights)}")
    print(f"Unique prefixes - healthy: {len(prefixes_by_label[0])}, diseased: {len(prefixes_by_label[1])}")
    print(f"Overlapping prefixes across classes: {len(overlap)} ({sorted(overlap)[:10]})")


# =============================================================================
# 2. Leak-Free Stratified Train / Val / Test Split
# =============================================================================

def make_splits(paths, labels, val_size=0.15, test_size=0.15, seed=42):
    """Split paths and labels into stratified 70/15/15 train, val, and test sets."""
    # Cut 1: 85% train_val, 15% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        paths,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )

    # Cut 2: split remaining 85% into 70% train and 15% val (of original total)
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        stratify=y_train_val,
        random_state=seed,
    )

    # Guarantee zero image overlap across splits
    train_set, val_set, test_set = set(X_train), set(X_val), set(X_test)
    assert train_set.isdisjoint(val_set), "Data leakage between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage between val and test!"

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# =============================================================================
# 3. Image Transforms (PIL -> Normalized PyTorch Tensor)
# =============================================================================

def get_transforms(img_size=224):
    """Build train (with random augmentations) and eval (deterministic) image pipelines."""
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),                 # shrink every image to 224x224
        transforms.RandomHorizontalFlip(p=0.5),                  # 50% chance to mirror left-right
        transforms.RandomVerticalFlip(p=0.5),                    # 50% chance to flip upside-down
        transforms.RandomRotation(degrees=15),                   # random tilt (-15 to +15 degrees)
        transforms.ColorJitter(brightness=0.15, contrast=0.15),  # slight lighting/contrast variation
        transforms.ToTensor(),                                   # PIL (H,W,C) 0-255 -> Tensor (C,H,W) 0-1
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),       # normalize to ImageNet channel stats
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_tfms, eval_tfms


# =============================================================================
# 4. PyTorch Dataset
# =============================================================================

class LeafDataset(Dataset):
    """Lazily loads one leaf image at a time and applies the given transform."""

    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label


def build_dataloaders(data_dir, batch_size=32, img_size=224, num_workers=2, seed=42):
    paths, labels = load_paths_and_labels(data_dir)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = make_splits(paths, labels, seed=seed)

    train_tfms, eval_tfms = get_transforms(img_size=img_size)

    train_ds = LeafDataset(X_train, y_train, transform=train_tfms)
    val_ds = LeafDataset(X_val, y_val, transform=eval_tfms)
    test_ds = LeafDataset(X_test, y_test, transform=eval_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader

# =============================================================================
# 5. Sanity Check (runs only when executing `python src/data.py` directly)
# =============================================================================

if __name__ == "__main__":
    DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "leaves_healthy_or_diseased"
    paths, labels = load_paths_and_labels(DATA_DIR)
    inspect_dataset(paths, labels)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = make_splits(paths, labels)
    print("\nSplits (70/15/15):")
    print(f"  Train: {len(X_train)} {dict(Counter(y_train))}")
    print(f"  Val:   {len(X_val)} {dict(Counter(y_val))}")
    print(f"  Test:  {len(X_test)} {dict(Counter(y_test))}")

    train_loader, val_loader, test_loader = build_dataloaders(DATA_DIR)
    images, batch_labels = next(iter(train_loader))
    print("\nOne train batch:")
    print(f"  images: {images.shape} ({images.dtype}), min={images.min():.2f}, max={images.max():.2f}")
    print(f"  labels: {batch_labels.shape} ({batch_labels.dtype}), values={batch_labels[:10].tolist()}")
