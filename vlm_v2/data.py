import csv
import hashlib
import io
import ipaddress
import json
import random
import socket
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from PIL import Image
from huggingface_hub.errors import HfHubHTTPError
from tqdm.auto import tqdm

from .io import atomic_write, digest, read_json, write_json

SPLITS = ("train", "validation", "test")


def image_hash(image):
    rgb = image.convert("RGB")
    result = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    result.update(rgb.tobytes())
    return result.hexdigest()


def captions_from(row):
    keys = sorted(key for key in row if key.startswith("caption_") and key[8:].isdigit())
    if keys:
        values = [row[key] for key in sorted(keys, key=lambda key: int(key[8:]))]
    else:
        values = row.get("captions", row.get("caption", []))
    if isinstance(values, str):
        values = [values]
    return [value.strip() for value in values if isinstance(value, str) and value.strip()]


def validate_url(url):
    parts = urlsplit(url)
    expected_port = 443 if parts.scheme == "https" else 80
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
            or parts.password or parts.port not in {None, expected_port}):
        raise ValueError("URL must be a public HTTP(S) image URL")
    addresses = socket.getaddrinfo(parts.hostname, parts.port or expected_port)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("Image URL resolved to a non-public address")


class PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def retry(function, attempts):
    for attempt in range(attempts):
        try:
            return function()
        except (OSError, RuntimeError, HfHubHTTPError, EOFError):
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2**attempt, 8))


def download_image(url, attempts):
    def fetch():
        validate_url(url)
        with build_opener(PublicRedirects()).open(url, timeout=12) as response:
            raw = response.read(20_000_001)
        if len(raw) > 20_000_000:
            raise ValueError("Image is over the download size limit")
        return raw
    return retry(fetch, attempts)


def decode_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    source = io.BytesIO(value["bytes"]) if value.get("bytes") else value["path"]
    with Image.open(source) as image:
        return image.convert("RGB")


def read_manifest(root, split):
    path = Path(root) / f"{split}.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not records or any(record["split"] != split for record in records):
        raise ValueError(f"Empty or mislabeled split at {path}")
    return records


def fingerprint(records):
    return digest(sorted(records, key=lambda record: record["id"]))


def verify(root, splits=SPLITS, pixels=False):
    ids = {}
    results = {}
    root = Path(root).resolve()
    for split in splits:
        records = read_manifest(root, split)
        for record in records:
            image_id = record["id"]
            if image_id in ids:
                raise ValueError(f"Duplicate {image_id} in {ids[image_id]} and {split}")
            ids[image_id] = split
            path = (root / record["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or not record["captions"]:
                raise ValueError(f"Invalid record for {image_id}: {path}")
            if pixels:
                with Image.open(path) as image:
                    if image_hash(image) != record["sha256"]:
                        raise ValueError(f"Image hash mismatch: {path}")
        results[split] = {"count": len(records), "fingerprint": fingerprint(records)}
    return results


def resolve_revision(dataset):
    from huggingface_hub import HfApi

    revision = dataset.revision
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        revision = retry(lambda: HfApi().dataset_info(dataset.source, revision=revision).sha, dataset.retries)
    return revision


def hub_rows(dataset, split, seed):
    from datasets import Image as HubImage, load_dataset

    revision = resolve_revision(dataset)
    rows = load_dataset(dataset.source, name=dataset.subset, revision=revision,
                        split=dataset.splits.get(split, split), streaming=True)
    features = rows.features
    if dataset.kind == "flickr" and features and "image" in features:
        rows = rows.cast_column("image", HubImage(decode=False))
    if dataset.shuffle_buffer:
        rows = rows.shuffle(seed=seed, buffer_size=dataset.shuffle_buffer)
    return rows, revision


def prepare_split(cfg, split, row_source=hub_rows):
    root = cfg.data_root
    root.mkdir(parents=True, exist_ok=True)
    dataset = cfg.dataset
    if row_source is hub_rows:
        dataset = dataset.model_copy(update={"revision": resolve_revision(dataset)})
    limit = getattr(dataset, split)
    extra = {key for key in ("subset", "max_rows") if getattr(dataset, key) is None}
    signature = {"dataset": dataset.model_dump(exclude=(set(SPLITS) - {split}) | extra),
                 "seed": cfg.seed, "split": split, "format": 1}
    metadata = root / f"{split}.json"
    if metadata.exists() and read_json(metadata)["signature"] == signature:
        return verify(root, [split])[split]

    def prepare():
        rows, revision = row_source(dataset, split, cfg.seed)
        source = digest([signature, revision])
        with sqlite3.connect(root / "preparation.sqlite3") as db:
            db.execute("CREATE TABLE IF NOT EXISTS records (split TEXT, source TEXT, offset INTEGER, "
                       "id TEXT UNIQUE, record TEXT, PRIMARY KEY (split, offset))")
            existing = db.execute("SELECT DISTINCT source FROM records WHERE split=?", (split,)).fetchall()
            if existing and existing != [(source,)]:
                raise ValueError(f"Preparation settings changed for {split}; use a new data_root")
            count, last = db.execute(
                "SELECT COUNT(*), COALESCE(MAX(offset), -1) FROM records WHERE split=?", (split,)
            ).fetchone()
            corrupt = duplicates = 0
            with tqdm(total=limit, initial=count, desc=f"Preparing {split}", unit="image") as progress:
                if limit is None or count < limit:
                    for index, row in enumerate(rows):
                        if dataset.max_rows is not None and index >= dataset.max_rows:
                            break
                        if index <= last:
                            continue
                        try:
                            if dataset.kind == "conceptual":
                                raw = download_image(row[dataset.url_column], dataset.retries)
                                image = decode_image({"bytes": raw})
                                captions = captions_from({"caption": row[dataset.caption_column]})
                            else:
                                image = decode_image(row["image"])
                                captions = captions_from(row)
                                if dataset.source == "jxie/flickr8k" and len(captions) != 5:
                                    raise ValueError("Expected five captions")
                            if not captions:
                                raise ValueError("Missing captions")
                        except (OSError, ValueError, Image.DecompressionBombError):
                            corrupt += 1
                            continue
                        image_id = image_hash(image)
                        if db.execute("SELECT 1 FROM records WHERE id=?", (image_id,)).fetchone():
                            duplicates += 1
                            continue
                        relative = Path("images") / f"{image_id}.png"
                        atomic_write(root / relative, lambda stream: image.save(stream, format="PNG"))
                        record = {"id": image_id, "path": relative.as_posix(), "captions": captions,
                                  "split": split, "sha256": image_id, "revision": revision}
                        db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)",
                                   (split, source, index, image_id, json.dumps(record, ensure_ascii=False)))
                        db.commit()
                        count += 1
                        progress.update()
                        if limit is not None and count >= limit:
                            break
            records = [json.loads(row[0]) for row in db.execute(
                "SELECT record FROM records WHERE split=? ORDER BY offset", (split,)
            )]
        if not records:
            raise ValueError(f"{split} has no usable images")
        atomic_write(root / f"{split}.jsonl", lambda stream: stream.write(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")
        ))
        result = verify(root, [split], pixels=True)[split]
        write_json(metadata, {"signature": signature, "revision": revision, **result})
        print(f"{split}: {len(records)} usable images; {corrupt} invalid and {duplicates} duplicate rows in this pass")
        return result

    return retry(prepare, dataset.retries)


def prepare_data(cfg, splits=None):
    for split in splits or cfg.dataset.available_splits:
        prepare_split(cfg, split)
    return verify(cfg.data_root, [split for split in SPLITS if (cfg.data_root / f"{split}.jsonl").exists()])


def legacy_test_ids(root, records):
    """Match sequential V1 download rows and verify their first references."""
    by_caption = {}
    for record in records:
        by_caption.setdefault(record["captions"][0], []).append(record["id"])
    with (Path(root) / "captions.csv").open(encoding="utf-8", newline="") as stream:
        matches = []
        for index, row in enumerate(csv.DictReader(stream)):
            caption = row["caption"].strip()
            if (row["image"] == f"image_{index}.jpg" and index < len(records)
                    and records[index]["captions"][0] == caption):
                matches.append([records[index]["id"]])
            else:
                matches.append(by_caption.get(caption, []))
    if not matches or any(len(match) != 1 for match in matches):
        raise ValueError("Use the full Flickr8k test manifest to match each V1 caption uniquely")
    ids = [match[0] for match in matches]
    if len(set(ids)) != len(ids):
        raise ValueError("The V1 test CSV maps to repeated image IDs")
    return set(ids)


def epoch_pairs(records, mode, epoch, seed):
    pairs = []
    for index, record in enumerate(records):
        captions = record["captions"]
        if mode in {"all", "multi_positive"}:
            pairs.extend((index, caption) for caption in range(len(captions)))
        else:
            start = random.Random(seed + int(digest(record["id"])[:12], 16)).randrange(len(captions))
            pairs.append((index, (start + epoch) % len(captions)))
    return pairs
