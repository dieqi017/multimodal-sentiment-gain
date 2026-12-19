import math
from collections import Counter
from pathlib import Path

import av
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .io import atomic_target, read_csv, sha256, write_csv, write_json


SAMPLE_RATE = 16000
FRAME_COUNT = 8
IMAGE_SIZE = 224
MIN_AUDIO = 400
SPLITS = ("train", "valid", "test")
FIELDS = ("sample_id", "video_id", "clip_id", "split", "text", "label",
          "media_path", "media_sha256", "cache_path", "profile")


def metadata(path, *, splits=SPLITS):
    required = {"video_id", "clip_id", "text", "label", "mode"}
    rows, errors, seen = [], [], set()
    for number, row in enumerate(read_csv(path), 2):
        try:
            if not required.issubset(row):
                raise ValueError("required fields: " + ", ".join(sorted(required)))
            split = row["mode"].strip()
            if split not in SPLITS:
                raise ValueError(f"unknown split {split!r}")
            if split not in splits:
                continue
            video, clip = (row[name].strip() for name in ("video_id", "clip_id"))
            key = f"{video}/{clip}"
            if any(not part or part in (".", "..") or any(c in part for c in "/\\:") for part in (video, clip)):
                raise ValueError("invalid video or clip ID")
            if key in seen:
                raise ValueError(f"duplicate clip key {key}")
            seen.add(key)
            label = float(row["label"])
            if not math.isfinite(label) or not -1 <= label <= 1:
                raise ValueError("label outside [-1, 1]")
            transcript = row["text"].strip()
            if not transcript:
                raise ValueError("empty transcript")
            rows.append(dict(sample_id=key, video_id=video, clip_id=clip, split=split,
                             text=transcript, label=label, media_path=f"Raw/{key}.mp4"))
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append({"row": number, "reason": str(exc)})
    if not rows:
        errors.append({"reason": "no valid metadata rows"})
    return sorted(rows, key=lambda row: (row["video_id"], row["clip_id"])), errors


def _audio(path):
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("missing audio stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(audio=0):
            chunks.extend(output.to_ndarray().ravel() for output in resampler.resample(frame))
        chunks.extend(output.to_ndarray().ravel() for output in resampler.resample(None))
    samples = np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.empty(0, dtype=np.float32)
    if len(samples) < MIN_AUDIO or not np.isfinite(samples).all():
        raise ValueError("audio is too short or non-finite after resampling")
    return samples


def _frames(path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("missing video stream")
        stream = container.streams.video[0]
        interval = 1 / float(stream.average_rate or 25)
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else None
        times = [float(frame.time) if frame.time is not None else index * interval
                 for index, frame in enumerate(container.decode(video=0))]
    if not times:
        raise ValueError("empty video stream")
    timeline = np.asarray(times, dtype=np.float64) - times[0]
    observed = float(timeline.max()) + interval
    span = max(float(duration or 0), observed)
    targets = (np.arange(FRAME_COUNT) + 0.5) * span / FRAME_COUNT
    indices = np.abs(timeline[:, None] - targets).argmin(axis=0).tolist()
    wanted = set(indices)
    decoded = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                image = frame.to_image().convert("RGB")
                decoded[index] = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
                if len(decoded) == len(wanted):
                    break
    if decoded.keys() != wanted:
        raise ValueError("video decoding changed between sampling passes")
    mask = [index not in indices[:position] for position, index in enumerate(indices)]
    return np.stack([decoded[index] for index in indices]), np.asarray(mask, dtype=np.bool_)


def prepare(data_root, profile, output_dir, allow_invalid=False):
    data_root, output_dir = Path(data_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.csv"
    if manifest.exists():
        raise ValueError(f"manifest already exists: {manifest}; choose a new output directory")
    meta_path = data_root / "meta.csv"
    rows, errors = metadata(meta_path)
    counts = Counter(row["split"] for row in rows)
    limits = {"train": 8, "valid": 4} if profile == "smoke" else dict.fromkeys(SPLITS)
    if allow_invalid and profile != "hpc":
        raise ValueError("--allow-invalid applies only to the HPC audit")
    selected, media_errors, duplicates = [], [], []
    accepted = Counter()
    digests = {}
    if not errors:
        for row in rows:
            split = row["split"]
            if split not in limits or (limits[split] is not None and accepted[split] >= limits[split]):
                continue
            path = data_root / row["media_path"]
            try:
                digest = sha256(path)
                if digest in digests and digests[digest]["split"] != split:
                    duplicates.append({"sample_id": row["sample_id"], "other": digests[digest]["sample_id"]})
                digests.setdefault(digest, row)
                cache = f"cache/{digest}.npz"
                cache_file = output_dir / cache
                if not cache_file.exists():
                    wave = _audio(path)
                    frames, mask = _frames(path)
                    with atomic_target(cache_file) as target:
                        np.savez(target, audio=wave, frames=frames, frame_mask=mask)
                else:
                    with np.load(cache_file, allow_pickle=False) as cached:
                        if (cached["audio"].size < MIN_AUDIO or
                                cached["frames"].shape != (FRAME_COUNT, IMAGE_SIZE, IMAGE_SIZE, 3) or
                                not cached["frame_mask"].any()):
                            raise ValueError("invalid existing preprocessing cache")
                selected.append(dict(row, media_sha256=digest, cache_path=cache, profile=profile))
                accepted[split] += 1
            except (OSError, ValueError, av.error.FFmpegError, KeyError) as exc:
                media_errors.append({"sample_id": row["sample_id"], "split": split, "reason": str(exc)})
    enough = all(accepted[split] >= (limit or 1) for split, limit in limits.items())
    clean = not errors and not duplicates and enough
    if profile == "hpc" and media_errors and not allow_invalid:
        clean = False
    audit = {
        "profile": profile, "meta_sha256": sha256(meta_path),
        "metadata_counts": {split: counts[split] for split in SPLITS},
        "selected_counts": {split: accepted[split] for split in SPLITS},
        "metadata_errors": errors, "media_errors": media_errors,
        "cross_split_identical_media": duplicates, "usable": clean,
    }
    write_json(output_dir / "audit.json", audit)
    if not clean:
        raise ValueError(f"data audit failed; see {output_dir / 'audit.json'}")
    write_csv(manifest, FIELDS, selected)
    return audit


def manifest_rows(path, profile, *, splits=SPLITS):
    rows = []
    seen = set()
    for row in read_csv(path):
        if not set(FIELDS).issubset(row) or row["profile"] != profile or row["split"] not in SPLITS:
            raise ValueError("manifest schema or profile mismatch")
        if row["split"] not in splits:
            continue
        rows.append(row)
        if row["sample_id"] in seen:
            raise ValueError(f"duplicate manifest sample: {row['sample_id']}")
        seen.add(row["sample_id"])
        value = float(row["label"])
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"invalid manifest label: {row['sample_id']}")
    if not rows:
        raise ValueError("empty manifest")
    counts = Counter(row["split"] for row in rows)
    if profile == "smoke" and counts != {"train": 8, "valid": 4}:
        raise ValueError("smoke manifest must contain exactly 8 train and 4 valid clips")
    return rows


class Clips(Dataset):
    def __init__(self, rows, root, split, with_media):
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"empty split: {split}")
        self.root = Path(root)
        self.with_media = with_media

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sample = dict(sample_id=row["sample_id"], text=row["text"], label=float(row["label"]))
        if self.with_media:
            cache = (self.root / row["cache_path"]).resolve()
            if not cache.is_relative_to(self.root.resolve()):
                raise ValueError("cache path must stay under the manifest directory")
            with np.load(cache, allow_pickle=False) as data:
                sample.update(audio=data["audio"], frames=data["frames"][data["frame_mask"]])
        return sample
