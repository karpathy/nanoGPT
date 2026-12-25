# How much of GPT-2 do you need to train to caption a photo?

Try freezing all of it. [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) gives us one vector per photo. We train a small network to turn that vector into eight embeddings and put them in front of the text. GPT-2 gets the following sequence for a two-word caption.

```text
input      [ eight image embeddings ]   <eot>    Two     dogs
target     [       no targets       ]    Two     dogs    <eot>
```

The first `<eot>` gives GPT-2 a place to predict the first word. Even when its weights are frozen, we need gradients through GPT-2 to learn the image projection. This is the idea behind [ClipCap](https://arxiv.org/abs/2111.09734).

## Train on your photos

Install `pillow`, `transformers` and `tiktoken` alongside PyTorch. Run the commands below from the repo root. The first run downloads the encoder, GPT-2 and the tokenizer.

Put one image path and caption per line in `train.jsonl`. Paths are relative to the file. Here's a sample of the format.

```jsonl
{"image":"photos/a.jpg","caption":"A cyclist rides past a red barn."}
{"image":"photos/a.jpg","caption":"A person on a bike passes a barn."}
{"image":"photos/b.jpg","caption":"A dog carries a tennis ball."}
```

```sh
python -m examples.image_caption prepare --manifest train.jsonl --cache train.pt
python -m examples.image_caption train --cache train.pt --freeze-gpt --checkpoint projection.pt
python -m examples.image_caption caption --checkpoint projection.pt --image new.jpg
```

`prepare` encodes each photo once and keeps up to 32 tokens per caption. Reuse the cache to try a shorter prefix (`--prefix-length 4`) or omit `--freeze-gpt` to fine-tune GPT-2 as well. Use a different checkpoint name for each run.

With eight positions, the projection takes about 21 MB. Loading it also requires the original GPT-2 weights. A fine-tuned checkpoint includes GPT-2. Both need the same image encoder used during preparation. Pass multiple photos to `--image` for separate captions, or use `--prompt "A dog"` to supply the first words.

## Does GPT-2 look at the photo?

Hold out at least two photos, keeping all their captions together in `test.jsonl`.

```sh
python -m examples.image_caption prepare --manifest test.jsonl --cache test.pt
python -m examples.image_caption evaluate --cache test.pt --checkpoint projection.pt
```

`matched` scores each caption with its own photo. `shifted` keeps the words fixed and substitutes the next photo, wrapping around at the end. If the model ignores the photos, the losses should be the same. Even a model that uses the photos can get details wrong.

## Ask a question about a photo

The [visual question answering example](visual_qa.md) starts from a caption checkpoint. It keeps the image prefix and trains the model to predict an answer after a question.

## Bring your own embeddings

The GPT interface only needs a floating-point tensor of shape `(batch, prefix_length, n_embd)` on the same device as the text. The prefix takes up context positions and stays put as the text window slides.

```python
logits, loss = model(idx, targets, prefix=embeddings)
tokens = model.generate(idx, max_new_tokens=32, prefix=embeddings)
```

`targets` and `logits` align with `idx`. The returned token IDs contain the text prompt and its continuation.
