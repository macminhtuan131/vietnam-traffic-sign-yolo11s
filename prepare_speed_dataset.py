"""Build the four-class speed-sign dataset from the project's source archive."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

import imagehash
import yaml
from PIL import Image


SOURCE_CLASSES = (41, 38, 39, 40)
SPEEDS = (40, 50, 60, 80)
CLASS_IDS = {old_id: new_id for new_id, old_id in enumerate(SOURCE_CLASSES)}
SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
PHASH_DISTANCE = 5


@dataclass(frozen=True)
class Sample:
    image: Path
    labels: tuple[tuple[int, str], ...]
    fingerprint: int


def read_samples(source: Path) -> list[Sample]:
    codes = (source / "classes.txt").read_text(encoding="utf-8").splitlines()
    for source_id, speed in zip(SOURCE_CLASSES, SPEEDS):
        if source_id >= len(codes) or codes[source_id].strip() != f"P.127*{speed}":
            raise ValueError(f"Unexpected source class {source_id} for {speed} km/h")

    samples = []
    for image in sorted((source / "images").glob("*.jpg")):
        label = source / "labels" / f"{image.stem}.txt"
        if not label.is_file():
            continue
        label_text = label.read_text(encoding="utf-8")
        if not label_text.strip():
            continue

        targets = []
        for line_number, line in enumerate(label_text.splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO label at {label}:{line_number}")
            source_id = int(fields[0])
            if source_id in CLASS_IDS:
                x, y, width, height = map(float, fields[1:])
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                    raise ValueError(f"Invalid speed-sign box at {label}:{line_number}")
                targets.append((CLASS_IDS[source_id], " ".join(fields[1:])))

        with Image.open(image) as frame:
            fingerprint = int(str(imagehash.phash(frame)), 16)
        samples.append(Sample(image, tuple(targets), fingerprint))
    return samples


def group_near_duplicates(samples: list[Sample]) -> list[list[Sample]]:
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    fingerprints = [sample.fingerprint for sample in samples]
    for right, fingerprint in enumerate(fingerprints):
        for left in range(right):
            if (fingerprint ^ fingerprints[left]).bit_count() <= PHASH_DISTANCE:
                parents[root(right)] = root(left)

    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[root(index)].append(sample)
    return list(groups.values())


def split_groups(groups: list[list[Sample]], seed: int) -> list[list[int]]:
    histograms = [Counter(class_id for sample in group for class_id, _ in sample.labels) for group in groups]
    class_totals = sum(histograms, Counter())
    class_group_totals = Counter(class_id for counts in histograms for class_id in counts)
    for class_id, speed in enumerate(SPEEDS):
        if class_group_totals[class_id] < len(SPLITS):
            raise ValueError(f"Need at least three independent groups for {speed} km/h")
    preferred_support = {
        class_id: min(2, group_total // len(SPLITS)) for class_id, group_total in class_group_totals.items()
    }

    image_total = sum(map(len, groups))
    train_end = round(RATIOS[0] * len(groups))
    val_end = round(sum(RATIOS[:2]) * len(groups))
    indices = list(range(len(groups)))
    rng = Random(seed)
    best_split = None
    best_score = (float("inf"), float("inf"))

    for _ in range(256):
        rng.shuffle(indices)
        candidate = [indices[:train_end], indices[train_end:val_end], indices[val_end:]]
        missing_groups = 0
        error = 0.0
        for group_ids, ratio in zip(candidate, RATIOS):
            counts = Counter()
            support = Counter()
            for group_id in group_ids:
                counts.update(histograms[group_id])
                support.update(histograms[group_id].keys())
            if any(support[class_id] == 0 for class_id in class_totals):
                break
            missing_groups += sum(max(0, goal - support[class_id]) for class_id, goal in preferred_support.items())
            image_count = sum(len(groups[group_id]) for group_id in group_ids)
            error += abs(image_count / image_total - ratio)
            error += sum(abs(counts[class_id] / total - ratio) for class_id, total in class_totals.items())
        else:
            score = (missing_groups, error)
            if score < best_score:
                best_split = candidate
                best_score = score

    if best_split is None:
        raise ValueError("Could not find a grouped split covering all four classes. Try another seed or add labeled data.")
    return best_split


def prepare_dataset(source: Path, destination: Path, seed: int = 42) -> Path:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory. This directory already exists: {destination}")

    groups = group_near_duplicates(read_samples(source))
    assignments = split_groups(groups, seed)
    config = {"path": str(destination), "names": {index: f"{speed} km/h" for index, speed in enumerate(SPEEDS)}}
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".speed-dataset-", dir=destination.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        with (staging / "split_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            manifest = csv.writer(stream)
            manifest.writerow(("split", "group", "image"))
            for split, group_ids in zip(SPLITS, assignments):
                image_dir = staging / split / "images"
                label_dir = staging / split / "labels"
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                config[split] = f"{split}/images"
                counts = Counter()
                support = Counter()
                negatives = 0
                image_count = 0
                for group_id in sorted(group_ids):
                    classes_in_group = set()
                    for sample in groups[group_id]:
                        copyfile(sample.image, image_dir / sample.image.name)
                        label_text = "".join(f"{class_id} {box}\n" for class_id, box in sample.labels)
                        (label_dir / f"{sample.image.stem}.txt").write_text(label_text, encoding="utf-8")
                        manifest.writerow((split, group_id, sample.image.name))
                        counts.update(class_id for class_id, _ in sample.labels)
                        classes_in_group.update(class_id for class_id, _ in sample.labels)
                        negatives += not sample.labels
                        image_count += 1
                    support.update(classes_in_group)
                totals = ", ".join(
                    f"{speed} km/h={counts[class_id]} boxes/{support[class_id]} groups"
                    for class_id, speed in enumerate(SPEEDS)
                )
                print(f"{split}: {image_count} images, {negatives} without a target label, {len(group_ids)} groups; {totals}")

        (staging / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        staging.rename(destination)
    return destination / "dataset.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Archive with images, labels, and classes.txt")
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(prepare_dataset(args.source, args.output, args.seed))
