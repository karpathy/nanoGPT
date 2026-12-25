# Ask GPT-2 a question about a photo

Start with the [captioning example](image_caption.md). Its projection turns one photo into eight vectors. Keep those vectors and put a question after them. Train the decoder and projection to predict just the answer.

```text
input     [ image prefix ]  <eot> Question: What animal is this?\nAnswer  :     bear
target    [                            ignored                       ]  bear  <eot>
```

The colon predicts the first answer token. We mask the image, question and padding out of the loss. Gradients still flow through the image projection. During inference GPT-2 generates the answer one token at a time and stops at the first `<eot>` or the length limit.

## Ask a question

With a trained VQA checkpoint, run this from the repository root. Repeat `--question` to reuse the image encoding. Each question gets a fresh context.

```sh
python -m examples.visual_qa ask --checkpoint vqa.pt --image bear.jpg \
  --question 'What animal is this?' --question 'What color is the animal?'
```

The rest of this page shows how to train that checkpoint. The repo contains no weights. Reuse the same SigLIP encoder throughout. To use a local copy, pass its directory to `--encoder` during preparation and inference.

## Prepare a VQA v2 subset

Start from GPT-2 (124M) and a jointly trained image projection. If you have already prepared `train.pt` with the [captioning example](image_caption.md), run

```sh
python -m examples.image_caption train --cache train.pt --epochs 5 --batch-size 96 --checkpoint caption.pt
```

Install `pyarrow` and `huggingface_hub` in addition to the captioning dependencies. Download these [VQA v2 shards](https://huggingface.co/datasets/lmms-lab-encoder/VQAv2) into a scratch directory (about 2.2 GB).

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "lmms-lab-encoder/VQAv2", repo_type="dataset", local_dir="vqav2",
    revision="32665d35052eb4a6d4414851c3c829a72754915a",
    allow_patterns=[f"data/train-{i:05d}-*.parquet" for i in range(20)]
                   + [f"data/validation-{i:05d}-*.parquet" for i in range(2)],
)
```

Use one validation shard to pick an epoch and the other to measure performance. The preparation script gives evaluation photos priority and checks image IDs, file hashes and question IDs across splits. It encodes each image ID once. Here `test` means our held-out validation shard.

```sh
python -m examples.prepare_vqav2 --out cache-vqa \
  --train vqav2/data/train-000[01][0-9]-*.parquet \
  --dev vqav2/data/validation-00000-*.parquet \
  --test vqav2/data/validation-00001-*.parquet --samples 200
```

The result should be 65,260 training questions, 3,149 development questions and 3,153 evaluation questions. `--samples 200` also writes the first 200 evaluation photos locally, including the two used below. Omit it to keep just the feature caches.

## Train and check whether the image matters

```sh
python -m examples.visual_qa train --checkpoint caption.pt --output vqa.pt \
  --train cache-vqa/train.pt --dev cache-vqa/dev.pt --epochs 3 --batch-size 128 --dtype bfloat16

for model in caption vqa; do
  python -m examples.visual_qa evaluate --checkpoint "$model.pt" \
    --cache cache-vqa/test.pt --output "$model.jsonl"
done
```

These settings ran on an H100. For a smaller device, reduce the batch size. Use `--dtype float32` if BF16 is unavailable. Training saves the checkpoint with the lowest development loss per answer token.

The evaluator asks each question twice. `matched` uses its original image. `swapped` shuffles image IDs with a fixed seed and shifts them by one, so no question gets its own image. Both passes generate answers without seeing choices or references.

- `exact` compares the generated text with the primary answer after normalizing case, punctuation, English articles and number words from zero through ten. For example, "kites" still misses "kite".
- `agreement` averages agreement with the remaining annotators after leaving each one out. With a single reference it equals `exact`. This is a local diagnostic with simplified normalization. See the [official scoring rules](https://visualqa.org/evaluation.html) for benchmark submissions.

## Optional Chinese questions

`bilingual_vqa.py` maps a limited set of question patterns and answers to Chinese. It adds training variants and keeps one phrasing per eligible evaluation question. The resulting 269 questions are a selected subset, so their scores cannot be compared directly with the full English set.

```sh
python -m examples.bilingual_vqa cache-vqa
python -m examples.visual_qa train --checkpoint caption.pt --output bilingual.pt \
  --train cache-vqa/mixed-train.pt --dev cache-vqa/mixed-dev.pt --length 40 --dtype bfloat16
python -m examples.visual_qa evaluate --checkpoint bilingual.pt \
  --cache cache-vqa/test.pt --output bilingual.jsonl
python -m examples.visual_qa evaluate --checkpoint bilingual.pt \
  --cache cache-vqa/zh-test.pt --output zh.jsonl --max-new-tokens 16

for photo in 132622 133098; do
  python -m examples.visual_qa ask --checkpoint bilingual.pt --image "cache-vqa/samples/$photo.jpg" \
    --question 'What animal is this?' --question 'What color is the animal?' \
    --question '图中有什么动物？' --max-new-tokens 16
done
```

On these two photos the model answered `bear`, `brown`, `熊` and `sheep`, `white`, `羊`. The Chinese templates cover narrow question types. Even a change of wording can change the answer.
