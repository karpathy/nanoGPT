"""Train an image prefix and GPT-2 on captions, then describe a new image."""
import argparse
import json
from pathlib import Path

import tiktoken
import torch
from PIL import Image, ImageOps
from torch import nn
from transformers import SiglipImageProcessor, SiglipVisionModel

from model import GPT, GPTConfig

ENCODER = "google/siglip-base-patch16-224"
PREFIX_LEN = 8
MAX_CAPTION_TOKENS = 32


@torch.no_grad()
def encode_images(paths, encoder, device, batch_size):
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
            path = args.manifest.parent / record["image"]
            tokens = enc.encode_ordinary(record["caption"].strip())[:MAX_CAPTION_TOKENS]
            if tokens:
                pairs.append((images.setdefault(path, len(images)), tokens))
    if not pairs:
        raise ValueError("Expected at least one nonempty caption")
    features = encode_images(list(images), args.encoder, args.device, args.batch_size)
    torch.save({"features": features, "pairs": pairs}, args.cache)
    print(f"Saved {len(features)} images and {len(pairs)} captions to {args.cache}")


def projector(width, n_embd):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_embd), nn.Tanh(),
                         nn.Linear(n_embd, PREFIX_LEN * n_embd), nn.Unflatten(1, (PREFIX_LEN, n_embd)))


def caption_tensors(pairs, enc):
    # The start token predicts the first caption token. Ignore padding in the loss.
    ids = torch.full((len(pairs), MAX_CAPTION_TOKENS + 2), -1, dtype=torch.long)
    for i, (_, words) in enumerate(pairs):
        ids[i, :len(words) + 2] = torch.tensor([enc.eot_token, *words, enc.eot_token])
    return torch.tensor([i for i, _ in pairs]), ids[:, :-1].clamp_min(0), ids[:, 1:].contiguous()


def train(args, enc):
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    features = data["features"].to(args.device)
    indices, x, y = [t.to(args.device) for t in caption_tensors(data["pairs"], enc)]
    model = GPT.from_pretrained("gpt2").to(args.device).train()
    mapper = projector(features.size(1), model.config.n_embd).to(args.device)
    optimizer = torch.optim.AdamW([{"params": mapper.parameters(), "lr": 1e-3},
                                   {"params": model.parameters(), "lr": 2e-5}])
    for epoch in range(args.epochs):
        total = torch.zeros((), device=args.device)
        for batch in torch.randperm(len(x), device=args.device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prefix = mapper(features[indices[batch]])
            _, loss = model(x[batch], y[batch], prefix=prefix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(mapper.parameters()) + list(model.parameters()), 1.0)
            optimizer.step()
            total += loss.detach() * len(batch)
        print(f"Epoch {epoch + 1}: mean batch loss {total.item() / len(x):.4f}")
        tmp = Path(args.checkpoint + ".tmp")
        torch.save({"model": model.state_dict(), "mapper": mapper.state_dict(),
                    "width": features.size(1), "config": vars(model.config)}, tmp)
        tmp.replace(args.checkpoint)


@torch.no_grad()
def load_checkpoint(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.to(args.device).eval()
    mapper = projector(state["width"], model.config.n_embd)
    mapper.load_state_dict(state["mapper"])
    mapper.to(args.device).eval()
    return model, mapper


@torch.no_grad()
def evaluate(args, enc):
    """Compare held-out captions with their own image and a different image."""
    model, mapper = load_checkpoint(args)
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    features = data["features"].to(args.device)
    if len(features) < 2:
        raise ValueError("Evaluation needs at least two images")
    indices, x, y = caption_tensors(data["pairs"], enc)
    for offset in (0, 1):
        total = 0.0
        for batch in torch.arange(len(x)).split(args.batch_size):
            images = (indices[batch] + offset) % len(features)
            prefix = mapper(features[images.to(args.device)])
            _, loss = model(x[batch].to(args.device), y[batch].to(args.device), prefix=prefix)
            total += loss.item() * (y[batch] != -1).sum().item()
        label = "matched" if offset == 0 else "shifted"
        print(f"{label} loss per token: {total / (y != -1).sum().item():.4f}")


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
        for path, ids in zip(args.image[offset:], result[:, 1:].tolist()):
            if enc.eot_token in ids:
                ids = ids[:ids.index(enc.eot_token)]
            print(f"{path}: {enc.decode(ids)}")


if __name__ == "__main__":
    actions = {"prepare": prepare, "train": train, "caption": caption, "evaluate": evaluate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache", default="features.pt")
    parser.add_argument("--checkpoint", default="caption.pt")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image", nargs="+", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.action == "prepare" and not args.manifest:
        parser.error("prepare requires --manifest")
    if args.action == "caption" and not args.image:
        parser.error("caption requires --image")
    if min(args.batch_size, args.epochs, args.max_new_tokens) < 1:
        parser.error("batch size, epochs and max new tokens must be positive")
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    actions[args.action](args, tiktoken.get_encoding("gpt2"))
