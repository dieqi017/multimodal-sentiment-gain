"""Freeze the first CH-SIMS v2(s) S1 split from the official metadata."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from s0.data import metadata
from s0.io import sha256, write_csv


SEED = 42
B_VIDEOS = 32
A_EARLY_VIDEOS = 19
OFFICIAL_COUNTS = {"train": 2722, "valid": 647, "test": 1034}
MANIFEST_FIELDS = (
    "sample_id", "video_id", "clip_id", "split", "role",
    "shares_a_fit_video", "shares_a_early_stop_video", "shares_b_gain_video",
)


def video_ids(rows):
    return {row["video_id"] for row in rows}


def summarize(rows, references):
    labels = Counter(row["label"] for row in rows)
    overlap = {}
    for role, source_ids in references.items():
        matching = [row for row in rows if row["video_id"] in source_ids]
        overlap[role] = {"videos": len(video_ids(matching)), "clips": len(matching)}
    return {
        "videos": len(video_ids(rows)),
        "clips": len(rows),
        "label_counts": {str(label): labels[label] for label in sorted(labels)},
        "label_sign_counts": {
            "negative": sum(count for label, count in labels.items() if label < 0),
            "zero": labels[0.0],
            "positive": sum(count for label, count in labels.items() if label > 0),
        },
        "source_video_overlap": overlap,
    }


def prepare_split(meta_path, output_dir):
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")

    meta_digest = sha256(meta_path)
    rows, errors = metadata(meta_path)
    if errors:
        raise ValueError(f"{len(errors)} metadata errors, first error: {errors[0]}")
    if sha256(meta_path) != meta_digest:
        raise ValueError("metadata changed while being read")

    official = {split: [row for row in rows if row["split"] == split] for split in OFFICIAL_COUNTS}
    counts = {split: len(group) for split, group in official.items()}
    if counts != OFFICIAL_COUNTS:
        raise ValueError(f"unexpected CH-SIMS v2(s) split counts: {counts}")

    train_video_ids = video_ids(official["train"])
    rng = random.Random(SEED)
    ordered_train = sorted(train_video_ids)
    rng.shuffle(ordered_train)
    b_gain = set(ordered_train[:B_VIDEOS])
    ordered_a = sorted(ordered_train[B_VIDEOS:])
    rng.shuffle(ordered_a)
    references = {
        "a_fit": set(ordered_a[A_EARLY_VIDEOS:]),
        "a_early_stop": set(ordered_a[:A_EARLY_VIDEOS]),
        "b_gain": b_gain,
    }
    roles = {video: role for role, source_ids in references.items() for video in source_ids}
    groups = {role: [] for role in (*references, "c_main", "c_b_overlap")}
    manifest = []
    for row in rows:
        split, video = row["split"], row["video_id"]
        if split == "test":
            continue
        if split == "train":
            role = roles[video]
        else:
            role = "c_b_overlap" if video in b_gain else "c_main"
        groups[role].append(row)
        manifest.append({
            "sample_id": row["sample_id"],
            "video_id": video,
            "clip_id": row["clip_id"],
            "split": split,
            "role": role,
            **{f"shares_{name}_video": int(video in ids) for name, ids in references.items()},
        })
    if not all(groups.values()):
        raise ValueError("at least one S1 split role is empty")

    audit = {
        "dataset": "CH-SIMS v2(s)",
        "split_seed": SEED,
        "meta_sha256": meta_digest,
        "selection": {
            "random_generator": "Python random.Random",
            "b_gain_videos": B_VIDEOS,
            "a_early_stop_videos": A_EARLY_VIDEOS,
            "procedure": "Sort train video IDs, shuffle, take B, sort remaining A, then shuffle A with the same RNG.",
        },
        "official_splits": {
            split: {
                "clips": len(group),
                "videos": len(video_ids(group)),
                "clips_sharing_train_video": sum(row["video_id"] in train_video_ids for row in group),
            }
            for split, group in official.items()
        },
        "roles": {role: summarize(group, references) for role, group in groups.items()},
        "c_all": summarize(official["valid"], references),
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".s1-split-") as temp:
        staging = Path(temp) / "artifacts"
        manifest_path = staging / "split_manifest.csv"
        audit_path = staging / "split_audit.json"
        write_csv(manifest_path, MANIFEST_FIELDS, manifest)
        audit["manifest_sha256"] = sha256(manifest_path)
        with audit_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(audit, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        checksums = "".join(f"{sha256(path)}  {path.name}\n" for path in (manifest_path, audit_path))
        (staging / "SHA256SUMS").write_bytes(checksums.encode("ascii"))
        staging.rename(output_dir)
    return audit["manifest_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", required=True, type=Path, help="Official CH-SIMS v2(s) meta.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the frozen split")
    args = parser.parse_args()
    try:
        digest = prepare_split(args.meta, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"S1 split error: {exc}\n")
    print(f"{digest}  {args.output_dir / 'split_manifest.csv'}")


if __name__ == "__main__":
    main()
