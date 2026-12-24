"""Unit tests for DARR models, CLI defaults, and augmentations."""

import sys
import unittest
from unittest.mock import patch

import torch

from data.mnr_augment import permute_panels, permute_raven, translate
from models import DARR, create_model, darr_analogy, darr_mnr, darr_raven
from runtime import parse_args
from train import build_parser


def train_args(*cli):
    with patch.object(sys, "argv", ["train.py", *cli]):
        args, _ = parse_args(build_parser(), training=True)
    return args


class TestDARR(unittest.TestCase):
    def test_cli_defaults_mnr_and_raven(self):
        mnr = train_args("--cache-dir", "cache")
        self.assertEqual((mnr.arch, mnr.epochs, mnr.batch_size, mnr.image_size), ("darr_mnr", 15, 96, 80))
        self.assertTrue(mnr.mnr_shuffle and mnr.swap_positive)

        raven = train_args("--dataset-name", "I-RAVEN", "--dataset-dir", "data")
        self.assertEqual(
            (raven.arch, raven.epochs, raven.batch_size, raven.image_size),
            ("darr_raven", 10, 64, 160),
        )
        self.assertTrue(raven.raven_aug and raven.no_comparison)

    def test_mnr_forward_and_backward(self):
        model = darr_mnr(num_filters=8, reasoning_planes=16, encoder_blocks=1, slot_depth=2, hidden_dim=64)
        x = torch.randn(2, 11, 80, 80)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 8))
        logits.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_raven_forward_80_and_160_zero_candidate_leakage(self):
        model = darr_raven(
            num_filters=8, reasoning_planes=16, encoder_blocks=1, slot_depth=2, hidden_dim=64, comparison=False
        ).eval()
        for size in (80, 160):
            x = torch.randn(2, 16, size, size)
            y1 = model(x)
            self.assertEqual(y1.shape, (2, 8))
            x2 = x.clone()
            x2[:, 8 + 3] = torch.randn_like(x2[:, 8 + 3])
            y2 = model(x2)
            mask = [i for i in range(8) if i != 3]
            self.assertTrue(torch.allclose(y1[:, mask], y2[:, mask], atol=1e-5))

    def test_candidate_permutation_equivariance(self):
        model = darr_mnr(
            num_filters=8, reasoning_planes=16, encoder_blocks=1, slot_depth=1, hidden_dim=64
        ).eval()
        x = torch.randn(2, 11, 80, 80)
        perm = torch.tensor([3, 7, 1, 5, 0, 6, 2, 4])
        x_perm = torch.cat((x[:, :3], x[:, 3 + perm]), dim=1)
        y1 = model(x)
        y2 = model(x_perm)
        self.assertTrue(torch.allclose(y1[:, perm], y2, atol=1e-4))

    def test_unified_parameter_parity(self):
        p_mnr = sum(p.numel() for p in darr_mnr().parameters())
        p_raven = sum(p.numel() for p in darr_raven(comparison=False).parameters())
        p_analogy = sum(p.numel() for p in darr_analogy(comparison=False).parameters())
        self.assertEqual(p_mnr, p_raven)
        self.assertEqual(p_mnr, p_analogy)

    def test_analogy_forward(self):
        model = darr_analogy(
            num_filters=8, reasoning_planes=16, encoder_blocks=1, slot_depth=1, hidden_dim=64
        )
        x = torch.randn(2, 9, 80, 80)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 4))

    def test_create_model_registry(self):
        for name in ("darr_mnr", "darr_raven", "darr_analogy"):
            self.assertIsInstance(create_model(name), DARR)

    def test_augmentations(self):
        imgs = torch.randint(0, 256, (4, 11, 80, 80), dtype=torch.uint8)
        tgts = torch.tensor([0, 3, 5, 7])
        p_imgs, p_tgts = permute_panels(imgs, tgts, shuffle=True, swap_positive=True)
        self.assertEqual(p_imgs.shape, imgs.shape)
        self.assertEqual(p_tgts.shape, tgts.shape)

        offsets = torch.tensor([[1, -1], [0, 2], [-2, 0], [2, 2]])
        t_imgs = translate(imgs, offsets, radius=2)
        self.assertEqual(t_imgs.shape, imgs.shape)

        r_imgs = torch.randint(0, 256, (4, 16, 80, 80), dtype=torch.uint8)
        r_tgts = torch.tensor([1, 2, 4, 6])
        rp_imgs, rp_tgts = permute_raven(r_imgs, r_tgts)
        for i in range(4):
            self.assertTrue(torch.equal(r_imgs[i, 8 + r_tgts[i]], rp_imgs[i, 8 + rp_tgts[i]]))


if __name__ == "__main__":
    unittest.main()
