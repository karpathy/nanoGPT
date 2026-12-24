# Caption an image with GPT-2

A frozen [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) encoder turns each photo into a vector. A small network maps it to eight embeddings that go before the text in GPT-2. This follows the idea in [ClipCap](https://arxiv.org/abs/2111.09734). Here we train both the projection and GPT-2 on image captions.

Run these commands from the repository root. In addition to PyTorch, install `pillow`, `transformers` and `tiktoken`. The first run downloads the encoder, GPT-2 weights and tokenizer. CUDA is used if available. Use `--device cpu` for a small local test.

## Train on your own photos

Create `train.jsonl` with one image and caption per line. Paths are relative to the manifest. Multiple descriptions can point to the same image. For example, a few rows might look like this.

```jsonl
{"image":"photos/a.jpg","caption":"A cyclist rides past a red barn."}
{"image":"photos/a.jpg","caption":"A person on a bike passes a barn."}
{"image":"photos/b.jpg","caption":"A dog carries a tennis ball."}
```

Use a larger set of varied photos for training. Keep all captions for any given image in the same split.

```sh
python -m examples.image_caption prepare --manifest train.jsonl --cache train.pt
python -m examples.image_caption train --cache train.pt --checkpoint caption.pt --epochs 5
python -m examples.image_caption caption --checkpoint caption.pt --image new.jpg
```

The first command encodes each image once and caches its features and up to 32 GPT-2 tokens per caption. The second saves the trained decoder and projection after each epoch. The last command needs that trained checkpoint and the same image encoder used during preparation. Plain GPT-2 weights alone cannot caption images. You can pass several paths to `--image` or start the caption with `--prompt "A dog"`.

## Check whether the image matters

Create `test.jsonl` with at least two different held-out images. Then run

```sh
python -m examples.image_caption prepare --manifest test.jsonl --cache test.pt
python -m examples.image_caption evaluate --cache test.pt --checkpoint caption.pt
```

The first loss uses the correct image for each caption. The second shifts every image index by one, wrapping at the end, while keeping the words fixed. Lower loss on matched pairs indicates that the image helps predict the text. Generated captions can still invent details.

## Use a different encoder

Pass a floating-point tensor of shape `(batch, prefix_length, n_embd)` to `model(idx, targets, prefix=...)` or `model.generate(idx, max_new_tokens, prefix=...)`. The prefix uses context positions and stays in place as the text window slides. The targets and returned token IDs cover only text. Omit `prefix` for ordinary text training and sampling.
