import copy
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_V2_S_Weights,
    convnext_tiny,
    efficientnet_b0,
    efficientnet_v2_s,
)


ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train" / "train"
TEST_DIR = ROOT / "test" / "test"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

# Keep pretrained torchvision weights inside the workspace.
os.environ.setdefault("TORCH_HOME", str(ARTIFACT_DIR / "torch_cache"))


@dataclass
class ModelSpec:
    name: str
    size: int
    batch_size: int
    lr: float


ENSEMBLE_SPECS = [
    ModelSpec(name="efficientnet_b0", size=256, batch_size=24, lr=2e-4),
    ModelSpec(name="convnext_tiny", size=256, batch_size=16, lr=2e-4),
]

STUDENT_SPEC = ModelSpec(name="efficientnet_v2_s", size=256, batch_size=16, lr=1.5e-4)

CFG = {
    "seed": 42,
    "n_splits": 4,
    "epochs": 4,
    "patience": 2,
    "tta": True,
    "student_epochs": 4,
    "pseudo_weight": 0.35,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def get_device() -> tuple[torch.device, bool]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    return device, amp_enabled


def accuracy_from_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    return float((((y_prob >= threshold).astype(int)) == y_true).mean())


def search_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.1, 0.9, 161)
    scores = [(float(thr), accuracy_from_probs(y_true, y_prob, thr)) for thr in thresholds]
    return max(scores, key=lambda item: item[1])


def make_transforms(size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((size + 32, size + 32)),
                transforms.RandomResizedCrop(size, scale=(0.82, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.getchannel("A"))
            return background
        return img.convert("RGB")


class HouseDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: Path, transform: transforms.Compose, is_test: bool = False):
        self.df = df.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = self.transform(load_rgb(self.image_dir / row["image_name"]))
        if self.is_test:
            return image
        target = torch.tensor(float(row["target"]), dtype=torch.float32)
        return image, target


class SoftLabelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, size: int):
        self.df = df.reset_index(drop=True).copy()
        self.transform = make_transforms(size=size, train=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_dir = TEST_DIR if int(row["is_pseudo"]) == 1 else TRAIN_DIR
        image = self.transform(load_rgb(image_dir / row["image_name"]))
        target = torch.tensor(float(row["target"]), dtype=torch.float32)
        weight = torch.tensor(float(row["weight"]), dtype=torch.float32)
        return image, target, weight


def build_model(model_name: str) -> nn.Module:
    if model_name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 1))
        return model

    if model_name == "convnext_tiny":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
        return model

    if model_name == "efficientnet_v2_s":
        model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 1))
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    running_loss = 0.0
    all_targets = []
    all_probs = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).unsqueeze(1)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        probs = torch.sigmoid(logits).detach().squeeze(1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.detach().squeeze(1).cpu().numpy())
        running_loss += loss.item() * images.size(0)

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return running_loss / len(loader.dataset), y_true, y_prob


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool, use_tta: bool) -> np.ndarray:
    model.eval()
    probs = []

    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            batch_probs = torch.sigmoid(logits).squeeze(1)
            if use_tta:
                flip_logits = model(torch.flip(images, dims=[3]))
                flip_probs = torch.sigmoid(flip_logits).squeeze(1)
                batch_probs = (batch_probs + flip_probs) / 2.0

        probs.append(batch_probs.float().cpu().numpy())

    return np.concatenate(probs)


def train_teacher_ensemble(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, float]:
    device, amp_enabled = get_device()
    skf = StratifiedKFold(n_splits=CFG["n_splits"], shuffle=True, random_state=CFG["seed"])

    all_oof = {spec.name: np.zeros(len(train_df), dtype=np.float32) for spec in ENSEMBLE_SPECS}
    all_test = {spec.name: np.zeros(len(test_df), dtype=np.float32) for spec in ENSEMBLE_SPECS}
    summary_rows = []

    for spec in ENSEMBLE_SPECS:
        print(f"\nMODEL {spec.name}")
        train_transform = make_transforms(spec.size, train=True)
        eval_transform = make_transforms(spec.size, train=False)

        for fold, (train_idx, valid_idx) in enumerate(skf.split(train_df, train_df["target"]), start=1):
            print(f"Fold {fold}/{CFG['n_splits']}")
            fold_train_df = train_df.iloc[train_idx].reset_index(drop=True)
            fold_valid_df = train_df.iloc[valid_idx].reset_index(drop=True)

            train_loader = DataLoader(
                HouseDataset(fold_train_df, TRAIN_DIR, train_transform),
                batch_size=spec.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=amp_enabled,
            )
            valid_loader = DataLoader(
                HouseDataset(fold_valid_df, TRAIN_DIR, eval_transform),
                batch_size=spec.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=amp_enabled,
            )
            test_loader = DataLoader(
                HouseDataset(test_df, TEST_DIR, eval_transform, is_test=True),
                batch_size=spec.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=amp_enabled,
            )

            model = build_model(spec.name).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            best_score = -np.inf
            best_state = None
            best_threshold = 0.5
            stale_epochs = 0

            for epoch in range(1, CFG["epochs"] + 1):
                train_loss, _, _ = run_epoch(model, train_loader, device, amp_enabled, criterion, optimizer, scaler)
                valid_loss, valid_targets, valid_probs = run_epoch(model, valid_loader, device, amp_enabled, criterion)
                valid_thr, valid_score = search_best_threshold(valid_targets, valid_probs)
                valid_acc_05 = accuracy_from_probs(valid_targets, valid_probs, 0.5)
                scheduler.step()
                print(
                    f"  epoch={epoch} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} "
                    f"valid_acc05={valid_acc_05:.4f} valid_best={valid_score:.4f} thr={valid_thr:.3f}"
                )

                if valid_score > best_score:
                    best_score = valid_score
                    best_state = copy.deepcopy(model.state_dict())
                    best_threshold = float(valid_thr)
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= CFG["patience"]:
                        print("  early_stop")
                        break

            model.load_state_dict(best_state)
            fold_valid_probs = predict_probs(model, valid_loader, device, amp_enabled, use_tta=CFG["tta"])
            fold_test_probs = predict_probs(model, test_loader, device, amp_enabled, use_tta=CFG["tta"])
            all_oof[spec.name][valid_idx] = fold_valid_probs
            all_test[spec.name] += fold_test_probs / CFG["n_splits"]

            fold_metric = accuracy_from_probs(fold_valid_df["target"].to_numpy(), fold_valid_probs, best_threshold)
            ckpt_path = ARTIFACT_DIR / f"{spec.name}_fold{fold}.pth"
            torch.save(
                {
                    "model_name": spec.name,
                    "fold": fold,
                    "model_state": best_state,
                    "threshold": best_threshold,
                    "score": fold_metric,
                    "config": {**CFG, "size": spec.size, "batch_size": spec.batch_size, "lr": spec.lr},
                },
                ckpt_path,
            )
            summary_rows.append(
                {
                    "model": spec.name,
                    "fold": fold,
                    "score": fold_metric,
                    "threshold": best_threshold,
                }
            )
            print(f"  fold_score={fold_metric:.4f} saved={ckpt_path.name}")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ensemble_oof = np.mean(np.column_stack([all_oof[spec.name] for spec in ENSEMBLE_SPECS]), axis=1)
    ensemble_test = np.mean(np.column_stack([all_test[spec.name] for spec in ENSEMBLE_SPECS]), axis=1)
    ensemble_threshold, ensemble_score = search_best_threshold(train_df["target"].to_numpy(), ensemble_oof)

    pd.DataFrame(summary_rows).to_csv(ARTIFACT_DIR / "cv_summary.csv", index=False)
    pd.DataFrame(
        {
            "image_name": train_df["image_name"],
            "target": train_df["target"].astype(int),
            "oof_prob": ensemble_oof,
        }
    ).to_csv(ARTIFACT_DIR / "oof_predictions.csv", index=False)
    pd.DataFrame({"id": test_df["id"], "prob": ensemble_test}).to_csv(ARTIFACT_DIR / "test_probabilities.csv", index=False)
    with (ARTIFACT_DIR / "ensemble_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "models": [spec.name for spec in ENSEMBLE_SPECS],
                "n_splits": CFG["n_splits"],
                "epochs": CFG["epochs"],
                "threshold": ensemble_threshold,
                "oof_accuracy": ensemble_score,
            },
            file,
            indent=2,
        )

    print("\nTeacher ensemble OOF accuracy:", ensemble_score)
    print("Teacher ensemble threshold:", ensemble_threshold)
    return ensemble_test, ensemble_threshold


def train_student_with_soft_pseudo(test_df: pd.DataFrame) -> np.ndarray:
    device, amp_enabled = get_device()
    teacher_test = pd.read_csv(ARTIFACT_DIR / "test_probabilities.csv")
    teacher_map = dict(zip(teacher_test["id"], teacher_test["prob"]))

    train_df = pd.read_csv(ROOT / "train.csv").rename(columns={"class": "target"})
    train_df["target"] = train_df["target"].astype(np.float32)
    train_df["weight"] = 1.0
    train_df["is_pseudo"] = 0

    pseudo_df = test_df.copy()
    pseudo_df["target"] = pseudo_df["id"].map(teacher_map).astype(np.float32)
    pseudo_df["weight"] = CFG["pseudo_weight"]
    pseudo_df["is_pseudo"] = 1

    combined_df = pd.concat(
        [
            train_df[["image_name", "target", "weight", "is_pseudo"]],
            pseudo_df[["image_name", "target", "weight", "is_pseudo"]],
        ],
        ignore_index=True,
    )

    train_loader = DataLoader(
        SoftLabelDataset(combined_df, size=STUDENT_SPEC.size),
        batch_size=STUDENT_SPEC.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=amp_enabled,
    )
    test_loader = DataLoader(
        HouseDataset(test_df, TEST_DIR, make_transforms(STUDENT_SPEC.size, train=False), is_test=True),
        batch_size=STUDENT_SPEC.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=amp_enabled,
    )

    model = build_model(STUDENT_SPEC.name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=STUDENT_SPEC.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["student_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for epoch in range(1, CFG["student_epochs"] + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for images, targets, weights in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).unsqueeze(1)
            weights = weights.to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                loss = (loss_raw * weights).sum() / weights.sum()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        scheduler.step()
        print(f"Student epoch={epoch} loss={running_loss / seen:.4f}")

    student_probs = predict_probs(model, test_loader, device, amp_enabled, use_tta=True)
    pd.DataFrame({"id": test_df["id"], "prob": student_probs}).to_csv(ARTIFACT_DIR / "student_test_probabilities.csv", index=False)
    return student_probs


def write_submission(probabilities: np.ndarray, threshold: float, out_path: Path, sample_submission: pd.DataFrame, test_df: pd.DataFrame) -> None:
    pred_map = dict(zip(test_df["id"], (probabilities >= threshold).astype(int)))
    submission = sample_submission.copy()
    submission["answer"] = submission["id"].map(pred_map).astype(int)
    submission.to_csv(out_path, index=False)
    print(out_path.name, submission["answer"].value_counts().sort_index().to_dict())


def main() -> None:
    seed_everything(CFG["seed"])

    train_df = pd.read_csv(ROOT / "train.csv").rename(columns={"class": "target"})
    train_df["target"] = train_df["target"].astype(np.float32)
    sample_submission = pd.read_csv(ROOT / "sample_submission.csv")
    test_df = pd.DataFrame(
        {
            "image_name": sorted(
                [p.name for p in TEST_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            )
        }
    )
    test_df["id"] = test_df["image_name"].str.rsplit(".", n=1).str[0]

    teacher_probs, teacher_threshold = train_teacher_ensemble(train_df, test_df)
    student_probs = train_student_with_soft_pseudo(test_df)

    conservative_probs = 0.75 * teacher_probs + 0.25 * student_probs
    aggressive_probs = 0.60 * teacher_probs + 0.40 * student_probs

    write_submission(teacher_probs, teacher_threshold, ROOT / "Submission_teacher_ensemble.csv", sample_submission, test_df)
    write_submission(conservative_probs, teacher_threshold, ROOT / "Submission_teacher_student_conservative.csv", sample_submission, test_df)
    write_submission(aggressive_probs, teacher_threshold, ROOT / "Submission_teacher_student_aggressive.csv", sample_submission, test_df)

    # Use the conservative blend as the default artifact.
    write_submission(conservative_probs, teacher_threshold, ROOT / "Submission.csv", sample_submission, test_df)


if __name__ == "__main__":
    main()
