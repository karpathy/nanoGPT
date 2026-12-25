"""Fine-tune the caption model to answer questions about a photo. See visual_qa.md."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import re

import torch

from examples.image_caption import ENCODER, encode_images, load_checkpoint


def prompt_ids(enc, question):
    question = question.strip()
    if not question:
        raise ValueError("Empty question")
    return [enc.eot_token] + enc.encode_ordinary(f"Question: {question}\nAnswer:")


def encode_pair(enc, question, answer):
    prompt = prompt_ids(enc, question)
    if not answer.strip():
        raise ValueError("Empty answer")
    answer_ids = enc.encode_ordinary(" " + answer.strip())
    # Shift by one. The last token of "Answer:" predicts the first answer token.
    x = prompt + answer_ids
    y = [-1] * (len(prompt) - 1) + answer_ids + [enc.eot_token]
    return x, y


def pack(data, enc, args):
    rows = []
    for r in data["records"]:
        x, y = encode_pair(enc, r["question"], r["answer"])
        pad = args.length - len(x)
        if pad >= 0:  # Don't turn a truncated answer into a training target.
            rows.append((r["image"], x + [0] * pad, y + [-1] * pad))
    if not rows:
        raise ValueError("No examples fit. Increase --length.")
    print(f"{len(rows)} examples, skipped {len(data['records']) - len(rows)} over length {args.length}")
    indices, x, y = (torch.tensor(t, device=args.device) for t in zip(*rows))
    return data["features"].to(args.device), indices, x, y


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def precision(args):
    if args.dtype == "float32":
        return nullcontext()
    return torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16)


def train(args, enc):
    train_set, dev_set = read(args.train), read(args.dev)
    # Check both the dataset ID and the hash of the image bytes.
    for field in (0, 1):
        train_ids = {p[field] for p in train_set["photos"]}
        if any(p[field] in train_ids for p in dev_set["photos"]):
            raise ValueError("Training and development photos overlap")
    train_data, dev_data = pack(train_set, enc, args), pack(dev_set, enc, args)
    model, mapper = load_checkpoint(args)
    width = train_data[0].size(1)
    plen = mapper(train_data[0][:1]).size(1)
    if args.length + plen > model.config.block_size:
        raise ValueError("Prefix and examples exceed the model context")

    params = list(mapper.parameters()) + list(model.parameters())
    optimizer = torch.optim.AdamW([{"params": mapper.parameters()}, {"params": model.parameters()}],
                                  betas=(0.9, 0.95), weight_decay=0.01)
    n = len(train_data[1])
    steps_per_epoch = math.ceil(n / args.batch_size)
    steps = args.epochs * steps_per_epoch
    warmup = max(1, int(steps * 0.05))
    order = torch.Generator().manual_seed(args.seed)

    def run_epoch(data, training, step=0):
        features, indices, x, y = data
        model.train(training)
        mapper.train(training)
        batches = torch.randperm(len(x), generator=order) if training else torch.arange(len(x))
        total = torch.zeros((), device=args.device)
        counts = y.ne(-1).sum(dim=1)
        for batch in batches.to(args.device).split(args.batch_size):
            with torch.set_grad_enabled(training), precision(args):
                prefix = mapper(features[indices[batch]])
                _, loss = model(x[batch], y[batch], prefix=prefix)
            if training:
                step += 1
                progress = max(0, step - warmup) / max(1, steps - warmup)
                scale = step / warmup if step < warmup else 0.55 + 0.45 * math.cos(math.pi * progress)
                for group, lr in zip(optimizer.param_groups, (args.projection_lr, args.lr)):
                    group["lr"] = lr * scale
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
            total += loss.detach() * counts[batch].sum()
        return (total / counts.sum()).item()

    best = float("inf")
    for epoch in range(args.epochs):
        loss = run_epoch(train_data, training=True, step=epoch * steps_per_epoch)
        dev = run_epoch(dev_data, training=False)
        print(f"epoch {epoch + 1} train={loss:.5f} dev={dev:.5f}", flush=True)
        if not math.isfinite(dev):
            raise ValueError("Non-finite development loss")
        if dev < best:
            best = dev
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_name(args.output.name + ".tmp")
            torch.save(dict(model=model.state_dict(), config=vars(model.config),
                            mapper=mapper.state_dict(), width=width, prefix_length=plen,
                            task="visual_qa", epoch=epoch + 1, dev_nll=dev, seed=args.seed), tmp)
            tmp.replace(args.output)


@torch.inference_mode()
def predict(model, mapper, features, requests, enc, args):
    # Group by length so that the last token is always the end of the prompt.
    buckets = defaultdict(list)
    for i, (image, question) in enumerate(requests):
        ids = prompt_ids(enc, question)
        buckets[len(ids)].append((i, image, ids))
    answers = [""] * len(requests)
    with precision(args):
        prefix = mapper(features.to(args.device))
        for length, group in sorted(buckets.items()):
            if length + prefix.size(1) + args.max_new_tokens - 1 > model.config.block_size:
                raise ValueError("Question too long for this context")
            for k in range(0, len(group), args.batch_size):
                positions, images, words = zip(*group[k:k + args.batch_size])
                p = prefix[torch.tensor(images, device=args.device)]
                x = torch.tensor(words, device=args.device)
                done = torch.zeros(len(x), dtype=torch.bool, device=args.device)
                for _ in range(args.max_new_tokens):
                    logits, _ = model(x, prefix=p)
                    token = logits[:, -1].argmax(-1)
                    done |= token.eq(enc.eot_token)
                    x = torch.cat((x, token[:, None]), dim=1)
                    if done.all().item():
                        break
                for pos, tokens in zip(positions, x[:, length:].tolist()):
                    if enc.eot_token in tokens:
                        tokens = tokens[:tokens.index(enc.eot_token)]
                    answers[pos] = enc.decode(tokens).strip()
    return answers


def normalize(text):
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    numbers = "zero one two three four five six seven eight nine ten".split()
    return " ".join(str(numbers.index(w)) if w in numbers else w for w in words if w not in ("a", "an", "the"))


def score(prediction, record):
    pred = normalize(prediction)
    exact = int(bool(pred) and pred == normalize(record["answer"]))
    refs = record.get("refs")
    if not refs:
        return exact, float(exact)
    # Average agreement over all ways of leaving one annotator out.
    hits = sum(normalize(s) == pred for s in refs) if pred else 0
    agreement = sum(min(1, (hits - int(i < hits)) / 3) for i in range(len(refs))) / len(refs)
    return exact, agreement


def swapped_images(n, seed):
    if n < 2:
        raise ValueError("Image swapping needs at least two photos")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return dict(zip(order, order[1:] + order[:1]))


def evaluate(args, enc):
    data = read(args.cache)
    records, features = data["records"], data["features"]
    if not records:
        raise ValueError("Empty question set")
    wrong = swapped_images(len(features), args.seed)
    model, mapper = load_checkpoint(args)
    rows = [dict(id=r["id"], image=r["image"], question=r["question"], answer=r["answer"],
                 category=r["category"], wrong_image=wrong[r["image"]]) for r in records]
    for label, field in (("matched", "image"), ("swapped", "wrong_image")):
        requests = [(r[field], r["question"]) for r in rows]
        predictions = predict(model, mapper, features, requests, enc, args)
        groups = defaultdict(list)
        for r, result, answer in zip(records, rows, predictions):
            em, soft = score(answer, r)
            result[label] = dict(prediction=answer, exact=em, agreement=soft)
            for key in ("all", r["category"]):
                groups[key].append((em, soft))
        for key, values in groups.items():
            n = len(values)
            hits, agreement = map(sum, zip(*values))
            print(f"{label} {key} n={n} correct={hits} exact={hits/n:.2%} agreement={agreement/n:.2%}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def ask(args, enc):
    model, mapper = load_checkpoint(args)
    features = encode_images([args.image], args.encoder, args.device, 1)
    requests = [(0, q) for q in args.question]
    for q, answer in zip(args.question, predict(model, mapper, features, requests, enc, args)):
        print(json.dumps({"question": q, "answer": answer}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="fine-tune a caption checkpoint on image questions")
    test = commands.add_parser("evaluate", help="answer each question with its own and a different photo")
    query = commands.add_parser("ask", help="ask one or more questions about a photo")
    for p in (fit, test, query):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--dtype", choices=("bfloat16", "float32"), default="float32")
        p.add_argument("--checkpoint", required=True, type=Path)
        p.add_argument("--batch-size", type=int, default=128)
        p.add_argument("--seed", type=int, default=1337)
    for p in (fit, test):
        p.add_argument("--output", required=True, type=Path)
    for p in (test, query):
        p.add_argument("--max-new-tokens", type=int, default=10)
    fit.add_argument("--train", required=True, type=Path)
    fit.add_argument("--dev", required=True, type=Path)
    fit.add_argument("--length", type=int, default=32, help="text positions for question and answer")
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--lr", type=float, default=5e-5)
    fit.add_argument("--projection-lr", type=float, default=2e-4)
    test.add_argument("--cache", required=True, type=Path)
    query.add_argument("--encoder", default=ENCODER)
    query.add_argument("--image", required=True, type=Path)
    query.add_argument("--question", required=True, action="append")
    args = parser.parse_args()
    if any(getattr(args, k, 1) <= 0 for k in ("batch_size", "max_new_tokens", "epochs", "length")):
        parser.error("Batch size, length, epochs and output length must be positive")
    if args.command != "ask":
        inputs = [args.checkpoint, args.train, args.dev] if args.command == "train" else [args.checkpoint, args.cache]
        if any(args.output.resolve() == path.resolve() for path in inputs):
            parser.error("Use an output path separate from the inputs")

    import tiktoken
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    actions = {"train": train, "evaluate": evaluate, "ask": ask}
    actions[args.command](args, tiktoken.get_encoding("gpt2"))


if __name__ == "__main__":
    main()
