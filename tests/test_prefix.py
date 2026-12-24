"""Small CPU tests. No image encoder, dataset or pretrained weights needed."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.image_caption import caption_tensors, load_checkpoint, projector, save_checkpoint
from model import GPT, GPTConfig


class PrefixTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.gpt = GPT(GPTConfig(block_size=8, vocab_size=32, n_layer=2, n_head=2, n_embd=16)).eval()
        self.ids = torch.randint(32, (2, 7))

    def test_equivalent_to_prepending_embedded_tokens(self):
        x = self.ids[:, :-1].contiguous()
        targets = self.ids[:, 1:].contiguous()
        targets[:, :2] = -1
        reference, loss = self.gpt(x, targets)
        prefix = self.gpt.transformer.wte(x[:, :2]).detach().requires_grad_()
        actual, other = self.gpt(x[:, 2:], targets[:, 2:], prefix=prefix)
        torch.testing.assert_close(actual, reference[:, 2:])
        torch.testing.assert_close(other, loss)
        other.backward()
        self.assertGreater(prefix.grad.abs().sum().item(), 0.0)

    def test_generation_keeps_prefix_when_cropping(self):
        prefix = self.gpt.transformer.wte(self.ids[:, :2])
        ids = self.ids.clone()
        for _ in range(3):
            logits, _ = self.gpt(ids[:, -6:], prefix=prefix)
            ids = torch.cat((ids, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        generated = self.gpt.generate(self.ids, 3, top_k=1, prefix=prefix)
        torch.testing.assert_close(generated, ids)

    def test_last_logit_and_causality(self):
        prefix = torch.randn(2, 2, 16)
        x = self.ids[:, :5].contiguous()
        full, _ = self.gpt(x, x, prefix=prefix)
        last, _ = self.gpt(x[:, :3], prefix=prefix)
        torch.testing.assert_close(full[:, 2:3], last)
        plain, _ = self.gpt(x)
        empty, _ = self.gpt(x, prefix=prefix[:, :0])
        torch.testing.assert_close(plain, empty)

    def test_caption_targets(self):
        indices, x, y = caption_tensors([(0, [4]), (0, [5, 6]), (1, [7])], 31)
        self.assertEqual(indices.tolist(), [0, 0, 1])
        self.assertEqual(x[1, :3].tolist(), [31, 5, 6])
        self.assertEqual(y[1, :3].tolist(), [5, 6, 31])
        self.assertTrue((y[0, 2:] == -1).all())
        self.assertTrue((x >= 0).all())

    def test_frozen_decoder_still_trains_the_projection(self):
        self.gpt.requires_grad_(False)
        mapper = projector(width=5, n_embd=16, length=1)
        prefix = mapper(torch.randn(2, 5)).to(torch.float64)
        _, loss = self.gpt(self.ids, self.ids, prefix=prefix)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.gpt.parameters()))
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in mapper.parameters()))

    def test_projection_checkpoint_round_trip(self):
        mapper = projector(width=5, n_embd=16, length=3)
        features = torch.randn(2, 5)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(checkpoint=f"{tmp}/caption.pt", device="cpu",
                                   prefix_length=3, freeze_gpt=True)
            save_checkpoint(args, self.gpt, mapper, width=5)
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            self.assertNotIn("model", state)
            with patch.object(GPT, "from_pretrained", return_value=self.gpt):
                _, loaded = load_checkpoint(args)
            torch.testing.assert_close(loaded(features), mapper(features))

    def test_invalid_prefix(self):
        with self.assertRaises(TypeError):
            self.gpt(self.ids, prefix=torch.zeros(2, 1, 16, dtype=torch.long))
        for shape in [(2,), (2, 2), (1, 1, 16), (2, 1, 17), (2, 2, 16)]:
            with self.assertRaises(ValueError):
                self.gpt(self.ids, prefix=torch.zeros(shape))
        for shape in [(2,), (2, 8, 16)]:
            with self.assertRaises(ValueError):
                self.gpt.generate(self.ids, 1, prefix=torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
