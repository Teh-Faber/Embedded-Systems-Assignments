"""Write stratified validation folds containing whole capture groups."""

import csv


FIELDS = ("take", "group", "split")


def fold_manifests(source, output, folds, seed):
    """Split the development takes from a validated manifest into folds."""
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError as error:
        raise ValueError("Grouped validation requires scikit-learn. Install it with pip.") from error

    with source.open(encoding="utf-8-sig", newline="") as file:
        records = [{key: row[key].strip() for key in FIELDS} for row in csv.DictReader(file)]
    records.sort(key=lambda row: row["take"])
    development = [row for row in records if row["split"] != "test"]
    holdout = [row for row in records if row["split"] == "test"]
    labels = [row["take"].split("/", 1)[0] for row in development]
    groups = [row["group"] for row in development]

    for label in sorted(set(labels)):
        class_groups = {group for target, group in zip(labels, groups) if target == label}
        if len(class_groups) < folds:
            raise ValueError(f"{label} has only {len(class_groups)} development groups for {folds} folds.")

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, val) in enumerate(splitter.split(development, labels, groups), start=1):
        manifest = output / f"fold_{fold:02d}.csv"
        with manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(development[index] | {"split": "train"} for index in train)
            writer.writerows(development[index] | {"split": "val"} for index in val)
            writer.writerows(holdout)
        yield manifest
