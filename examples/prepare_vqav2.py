"""Cache one SigLIP vector per photo from local lmms-lab-encoder/VQAv2 Parquet shards."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from transformers import SiglipImageProcessor, SiglipVisionModel

from examples.image_caption import ENCODER


@torch.inference_mode()
def prepare(args):
    processor = SiglipImageProcessor.from_pretrained(args.encoder)
    model = SiglipVisionModel.from_pretrained(args.encoder).eval().to(args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    seen_id, seen_hash, seen_question = {}, {}, set()
    # Assign any image straddling two shards to the evaluation split first.
    for split, shards in [("test", args.test), ("dev", args.dev), ("train", args.train)]:
        if not shards:
            continue
        features, records, pending, photos = [], [], [], []
        index = {}
        dropped = 0

        def flush():
            pixels = processor(images=pending, return_tensors="pt").pixel_values.to(args.device)
            features.append(model(pixels).pooler_output.float().cpu())
            pending.clear()

        for shard in sorted(shards):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    image_id, qid = int(row["image_id"]), int(row["question_id"])
                    if qid in seen_question or seen_id.get(image_id, split) != split:
                        dropped += 1
                        continue
                    seen_question.add(qid)
                    if image_id not in index:
                        raw = row["image"]["bytes"]
                        digest = sha256(raw).hexdigest()
                        if seen_hash.get(digest, split) != split:
                            dropped += 1
                            continue
                        seen_id[image_id] = seen_hash[digest] = split
                        index[image_id] = len(photos)
                        photos.append((image_id, digest))
                        with Image.open(BytesIO(raw)) as img:
                            pending.append(ImageOps.exif_transpose(img).convert("RGB"))
                        if split == "test" and len(photos) <= args.samples:
                            (args.out / "samples").mkdir(exist_ok=True)
                            (args.out / "samples" / f"{image_id}.jpg").write_bytes(raw)
                        if len(pending) == args.batch_size:
                            flush()
                    question = row["question"].strip()
                    answer = row["multiple_choice_answer"].strip()
                    if not question or not answer:
                        dropped += 1
                        continue
                    item = dict(
                        image=index[image_id],
                        id=qid,
                        question=question,
                        answer=answer,
                        category=row["answer_type"],
                    )
                    if split != "train":
                        item["refs"] = [a["answer"] for a in row["answers"]]
                    records.append(item)
            print(shard.name, len(photos), len(records), flush=True)
        if pending:
            flush()
        if not records:
            raise ValueError(f"No labeled questions for {split}. Check your shards and split overlap.")
        vectors = torch.cat(features)
        if len(vectors) != len(photos) or not torch.isfinite(vectors).all():
            raise ValueError(f"Missing or non-finite image features in {split}")
        data = dict(features=vectors, photos=photos, records=records)
        tmp = args.out / f"{split}.pt.tmp"
        torch.save(data, tmp)
        tmp.replace(args.out / f"{split}.pt")
        print(
            split,
            vectors.shape,
            len(records),
            "skipped",
            dropped,
            Counter(r["category"] for r in records),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "dev", "test"]:
        p.add_argument("--" + name, nargs="+", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--samples", type=int, default=0)
    opts = p.parse_args()
    if opts.batch_size < 1 or not any([opts.train, opts.dev, opts.test]):
        p.error("Provide Parquet shards and a positive batch size")
    prepare(opts)
