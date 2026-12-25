"""Write a caption for a photo with GPT-2. See examples/image_caption.md."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from model import GPT, GPTConfig

ENCODER = "google/siglip-base-patch16-224"
PREFIX_LEN = 8
MAX_CAPTION_TOKENS = 32


@torch.no_grad()
def encode_images(paths, encoder, device, batch_size):
    from PIL import Image, ImageOps
    from transformers import SiglipImageProcessor, SiglipVisionModel

    processor = SiglipImageProcessor.from_pretrained(encoder)
    vision = SiglipVisionModel.from_pretrained(encoder).to(device).eval()
    features = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
        features.append(vision(pixels).pooler_output.cpu())
    return torch.cat(features)


def prepare(args, enc):
    # Compute each image once, even if the manifest gives it several captions.
    images, pairs = {}, []
    with args.manifest.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            path = (args.manifest.parent / record["image"]).resolve()
            tokens = enc.encode_ordinary(record["caption"].strip())[:MAX_CAPTION_TOKENS]
            if tokens:
                pairs.append((images.setdefault(path, len(images)), tokens))
    if not pairs:
        raise ValueError("Expected at least one nonempty caption")
    features = encode_images(list(images), args.encoder, args.device, args.batch_size)
    torch.save({"features": features, "pairs": pairs}, args.cache)
    print(f"Saved {len(features)} images and {len(pairs)} captions to {args.cache}")


def projector(width, n_embd, length):
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, n_embd),
        nn.Tanh(),
        nn.Linear(n_embd, length * n_embd),
        nn.Unflatten(1, (length, n_embd)),
    )


def caption_tensors(pairs, eot):
    # The start token predicts the first caption token. Ignore padding in the loss.
    ids = torch.full((len(pairs), MAX_CAPTION_TOKENS + 2), -1, dtype=torch.long)
    for i, (_, words) in enumerate(pairs):
        ids[i, :len(words) + 2] = torch.tensor([eot, *words, eot])
    return torch.tensor([i for i, _ in pairs]), ids[:, :-1].clamp_min(0), ids[:, 1:].contiguous()


def load_data(args, enc):
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    indices, x, y = caption_tensors(data["pairs"], enc.eot_token)
    return tuple(t.to(args.device) for t in (data["features"], indices, x, y))


def train(args, enc):
    features, indices, x, y = load_data(args, enc)
    model = GPT.from_pretrained("gpt2").to(args.device)
    # Gradients still have to pass through GPT to reach the projection.
    if args.freeze_gpt:
        model.requires_grad_(False).eval()
    else:
        model.train()
    mapper = projector(features.size(1), model.config.n_embd, args.prefix_length).to(args.device)
    groups = [{"params": list(mapper.parameters()), "lr": 1e-3}]
    if not args.freeze_gpt:
        groups.append({"params": list(model.parameters()), "lr": 2e-5})
    trainable = [p for group in groups for p in group["params"]]
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(groups)
    counts = (y != -1).sum(dim=1)
    for epoch in range(args.epochs):
        total = torch.zeros((), device=args.device)
        for batch in torch.randperm(len(x), device=args.device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prefix = mapper(features[indices[batch]])
            _, loss = model(x[batch], y[batch], prefix=prefix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += loss.detach() * counts[batch].sum()
        print(f"Epoch {epoch + 1}: loss per token {total / counts.sum():.4f}")
        save_checkpoint(args, model, mapper, features.size(1))


def save_checkpoint(args, model, mapper, width):
    state = {"mapper": mapper.state_dict(), "width": width, "prefix_length": args.prefix_length}
    if args.freeze_gpt:
        state["base"] = "gpt2"
    else:
        state.update(model=model.state_dict(), config=vars(model.config))
    tmp = Path(args.checkpoint + ".tmp")
    torch.save(state, tmp)
    tmp.replace(args.checkpoint)


def load_checkpoint(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "base" in state:
        model = GPT.from_pretrained(state["base"])
    else:
        model = GPT(GPTConfig(**state["config"]))
        model.load_state_dict(state["model"])
    model.to(args.device).eval()
    length = state.get("prefix_length", PREFIX_LEN)
    mapper = projector(state["width"], model.config.n_embd, length)
    mapper.load_state_dict(state["mapper"])
    mapper.to(args.device).eval()
    return model, mapper


@torch.no_grad()
def evaluate(args, enc):
    """Compare held-out captions with their own image and a different image."""
    model, mapper = load_checkpoint(args)
    features, indices, x, y = load_data(args, enc)
    if len(features) < 2:
        raise ValueError("Evaluation needs at least two images")
    counts = (y != -1).sum(dim=1)
    for offset, label in enumerate(("matched", "shifted")):
        total = torch.zeros((), device=args.device)
        for batch in torch.arange(len(x), device=args.device).split(args.batch_size):
            images = (indices[batch] + offset) % len(features)
            prefix = mapper(features[images])
            _, loss = model(x[batch], y[batch], prefix=prefix)
            total += loss * counts[batch].sum()
        print(f"{label} loss per token: {total / counts.sum():.4f}")


@torch.no_grad()
def caption(args, enc):
    model, mapper = load_checkpoint(args)
    features = encode_images(args.image, args.encoder, args.device, args.batch_size)
    start = [enc.eot_token] + enc.encode_ordinary(args.prompt)
    for offset in range(0, len(features), args.batch_size):
        batch = features[offset:offset + args.batch_size]
        prefix = mapper(batch.to(args.device))
        x = torch.tensor([start] * len(batch), device=args.device)
        result = model.generate(x, args.max_new_tokens, top_k=1, prefix=prefix)
        for path, ids in zip(args.image[offset:offset + len(batch)], result[:, 1:].tolist()):
            if enc.eot_token in ids:
                ids = ids[:ids.index(enc.eot_token)]
            print(f"{path}: {enc.decode(ids)}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="encode the photos in a JSONL manifest")
    fit = commands.add_parser("train", help="fit the image projection and optionally GPT-2")
    score = commands.add_parser("evaluate", help="score captions with matching and mismatched images")
    write = commands.add_parser("caption", help="write one caption per photo")
    for cmd in (prep, fit, score, write):
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        cmd.add_argument("--batch-size", type=int, default=64)
    for cmd in (prep, fit, score):
        cmd.add_argument("--cache", default="features.pt")
    for cmd in (fit, score, write):
        cmd.add_argument("--checkpoint", default="caption.pt")
    for cmd in (prep, write):
        cmd.add_argument("--encoder", default=ENCODER)
    prep.add_argument("--manifest", required=True, type=Path)
    fit.add_argument("--epochs", type=int, default=5)
    fit.add_argument("--freeze-gpt", action="store_true", help="train and save only the image projection")
    fit.add_argument("--prefix-length", type=int, default=PREFIX_LEN, help="number of positions per image")
    write.add_argument("--image", required=True, nargs="+", type=Path)
    write.add_argument("--prompt", default="")
    write.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.action == "train":
        if args.epochs < 1:
            fit.error("--epochs must be positive")
        if not 1 <= args.prefix_length <= GPTConfig.block_size - MAX_CAPTION_TOKENS - 1:
            fit.error("--prefix-length must leave room for the start token and caption")
    if args.action == "caption" and args.max_new_tokens < 1:
        write.error("--max-new-tokens must be positive")
    return args


if __name__ == "__main__":
    import tiktoken

    args = parse_args()
    actions = {"prepare": prepare, "train": train, "caption": caption, "evaluate": evaluate}
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    actions[args.action](args, tiktoken.get_encoding("gpt2"))
