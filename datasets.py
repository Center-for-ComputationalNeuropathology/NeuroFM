from pathlib import Path

import pandas as pd
import torch


def get_datasets(manifest, mccv, encoder):
    manifest = Path(manifest).expanduser().resolve()
    split = f"mccv{mccv}"
    slides = pd.read_csv(manifest, dtype={"slide": str})
    required_columns = {"slide", "target", "tensor_root", "tensor_name", split}
    missing = required_columns.difference(slides.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")

    slides = slides[slides[split].isin(["train", "val"])].copy()
    if slides[list(required_columns)].isna().any().any():
        raise ValueError("Train and validation rows must have all required fields")
    if slides["slide"].duplicated().any():
        raise ValueError("Slide IDs must be unique across train and validation")
    targets = pd.to_numeric(slides["target"])
    if not ((targets >= 0) & (targets % 1 == 0)).all():
        raise ValueError("Targets must be nonnegative integer class IDs")
    slides["target"] = targets.astype(int)
    slides["tensor_path"] = [
        manifest.parent / Path(root).expanduser() / encoder / name
        for root, name in zip(slides["tensor_root"], slides["tensor_name"])
    ]
    train = SlideDataset(slides[slides[split] == "train"])
    val = SlideDataset(slides[slides[split] == "val"])
    if not len(train) or not len(val):
        raise ValueError(f"{split} must contain both train and val rows")
    return train, val


class SlideDataset:
    def __init__(self, frame):
        self.df = frame

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        features = torch.load(row.tensor_path, map_location="cpu", weights_only=True)
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or not features.numel():
            raise ValueError(f"Expected a nonempty [patches, features] tensor in {row.tensor_path}")
        return features.float(), int(row.target)
