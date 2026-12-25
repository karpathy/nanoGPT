"""Small offline checks. No image encoder, tokenizer downloads or pretrained weights."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from examples.bilingual_vqa import translated
from examples.image_caption import load_checkpoint, projector
from examples.visual_qa import encode_pair, pack, predict, prompt_ids, score, swapped_images, train
from model import GPT, GPTConfig


class ByteTokenizer:
    eot_token = 256

    def encode_ordinary(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()


class TestVQA(unittest.TestCase):
    def setUp(self):
        self.enc = ByteTokenizer()

    def test_only_answer_and_stop_contribute(self):
        prompt = prompt_ids(self.enc, "What color?")
        x, y = encode_pair(self.enc, "What color?", "red")
        self.assertEqual(x[:len(prompt)], prompt)
        self.assertEqual(y[:len(prompt) - 1], [-1] * (len(prompt) - 1))
        self.assertEqual(y[len(prompt) - 1:], self.enc.encode_ordinary(" red") + [256])
        self.assertEqual(x[len(prompt):], y[len(prompt) - 1:-1])
        self.assertEqual(len(x), len(y))

    def test_padding_and_overflow(self):
        rows = [dict(image=0, question="Color?", answer=a) for a in ("red", "x" * 40)]
        data = dict(features=torch.zeros(1, 5), records=rows)
        args = SimpleNamespace(device="cpu", length=36)
        _, indices, x, y = pack(data, self.enc, args)
        self.assertEqual(indices.tolist(), [0])
        self.assertEqual(y[y != -1].tolist(), self.enc.encode_ordinary(" red") + [256])
        self.assertEqual(x[0, -1].item(), 0)
        self.assertEqual(y[0, -1].item(), -1)
        with self.assertRaises(ValueError):
            pack(data, self.enc, SimpleNamespace(device="cpu", length=5))

    def test_empty_text_is_rejected(self):
        for q, a in [("  ", "yes"), ("动物？", "")]:
            with self.assertRaises(ValueError):
                encode_pair(self.enc, q, a)

    def test_stop_and_batch_order(self):
        # Each image sets the length of its answer. Some rows stop before others.
        class Dummy:
            config = SimpleNamespace(block_size=512)

            def __call__(self, ids, prefix):
                emitted = (ids == ord("z")).sum(1)
                token = torch.where(emitted >= prefix[:, 0, 0], 256, ord("z"))
                scores = torch.zeros((len(ids), 1, 257))
                scores[torch.arange(len(ids)), 0, token] = 1
                return scores, None

        args = SimpleNamespace(device="cpu", dtype="float32", max_new_tokens=4, batch_size=2)
        photos = torch.tensor([[[1.]], [[2.]], [[3.]]])
        items = [(2, "a long question"), (0, "a"), (1, "b"), (0, "c")]
        self.assertEqual(predict(Dummy(), torch.nn.Identity(), photos, items, self.enc, args),
                         ["zzz", "z", "zz", "z"])

    def test_control_uses_every_image_once_and_never_its_own(self):
        for n in (2, 3, 20):
            wrong = swapped_images(n, seed=42)
            self.assertEqual(wrong, swapped_images(n, seed=42))
            self.assertEqual(sorted(wrong.values()), list(range(n)))
            self.assertTrue(all(i != wrong[i] for i in range(n)))
        with self.assertRaises(ValueError):
            swapped_images(1, seed=42)

    def test_agreement_and_exact_match(self):
        for n, expected in [(0, 0), (1, .3), (2, .6), (3, .9), (4, 1)]:
            row = {"answer": "two", "refs": ["2"] * n + ["3"] * (10 - n)}
            exact, agreement = score("2.", row)
            self.assertEqual(exact, 1)
            self.assertAlmostEqual(agreement, expected)
        self.assertEqual(score("白色", {"answer": "白色"}), (1, 1.0))

    def test_chinese_subset_has_one_question_per_original(self):
        row = dict(id=1, image=0, question="How many dogs are there?", answer="2")
        zh = list(translated([row]))
        self.assertEqual(len(zh), 1)
        self.assertEqual(zh[0]["question"], "图中有几只狗？")
        self.assertEqual(zh[0]["answer"], "2")
        self.assertEqual(list(translated([{**row, "question": "Why is the dog here?"}])), [])

    def test_update_and_reload(self):
        torch.manual_seed(5)
        cfg = GPTConfig(block_size=48, vocab_size=257, n_layer=1, n_head=2, n_embd=16)
        model, mapper = GPT(cfg), projector(width=5, n_embd=16, length=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = SimpleNamespace(checkpoint=path / "caption.pt", output=path / "vqa.pt",
                                   train=path / "train.pt", dev=path / "dev.pt", length=36,
                                   epochs=1, batch_size=2, lr=1e-3, projection_lr=1e-3,
                                   device="cpu", dtype="float32", seed=7)
            torch.save(dict(config=vars(cfg), model=model.state_dict(), width=5,
                            mapper=mapper.state_dict(), prefix_length=2), args.checkpoint)
            data = dict(features=torch.randn(1, 5), records=[dict(image=0, question="Color?", answer="red")])
            torch.save(dict(data, photos=[(0, "a")]), args.train)
            torch.save(dict(data, photos=[(1, "a")]), args.dev)
            with self.assertRaisesRegex(ValueError, "overlap"):
                train(args, self.enc)
            torch.save(dict(data, photos=[(1, "b")], features=torch.randn(1, 5)), args.dev)
            train(args, self.enc)
            gpt, projection = load_checkpoint(SimpleNamespace(device="cpu", checkpoint=args.output))
            self.assertFalse(torch.equal(gpt.lm_head.weight, model.lm_head.weight))
            self.assertFalse(torch.equal(projection(data["features"]), mapper(data["features"])))


if __name__ == "__main__":
    unittest.main()
