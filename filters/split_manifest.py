"""Read a fixed split of whole IMU takes, grouped by recording session or user."""

import csv
from pathlib import Path, PurePosixPath


SPLITS = ("train", "val", "test")


def read_split_manifest(path, classes):
    """Return split -> sorted class/file.csv IDs for a take,group,split CSV."""
    split_takes = {split: [] for split in SPLITS}
    group_split = {}
    seen_takes = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"take", "group", "split"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns take, group, split")
        for row in reader:
            take_id, group, split = ((row[key] or "").strip() for key in ("take", "group", "split"))
            take = PurePosixPath(take_id)
            where = f"{path}:{reader.line_num}"
            if split not in SPLITS or not group:
                raise ValueError(f"{where}: use train, val or test and a non-empty group")
            if (
                len(take.parts) != 2 or take.parts[0] not in classes
                or not take.name.startswith(take.parts[0] + "_") or take.suffix != ".csv"
                or take.as_posix() != take_id or "\\" in take_id
            ):
                raise ValueError(f"{where}: expected a take ID such as idle/idle_001.csv")
            if take_id in seen_takes:
                raise ValueError(f"{where}: duplicate take {take_id}")
            if group_split.setdefault(group, split) != split:
                raise ValueError(f"{where}: group {group!r} belongs to more than one split")
            seen_takes.add(take_id)
            split_takes[split].append(take_id)
    for split, take_ids in split_takes.items():
        missing = set(classes) - {take_id.split("/", 1)[0] for take_id in take_ids}
        if missing:
            raise ValueError(f"{path}: {split} is missing classes: {', '.join(sorted(missing))}")
        take_ids.sort()
    return split_takes
