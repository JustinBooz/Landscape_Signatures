"""CPU known-answer certification of the localizability density numerical core."""

import math
import unittest

import torch

from bidirectional_model.model import MDNParams
from scripts.one_off import plonk_localizability_density_20261012 as D


def single_gaussian(mean=(0.0, 0.0), scale=((1.0, 0.0), (0.0, 1.0))):
    return MDNParams(
        torch.zeros(1, 1, dtype=torch.float64),
        torch.tensor([[mean]], dtype=torch.float64),
        torch.tensor([[scale]], dtype=torch.float64),
    )


class DensityCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_single_full_covariance_density_entropy_and_hpd_known_answers(self):
        p = single_gaussian((1.5, -2.0), ((0.7, 0.0), (0.35, 1.2)))
        distribution = torch.distributions.MultivariateNormal(p.means[0, 0], scale_tril=p.scale_tril[0, 0])
        points = torch.tensor([[1.5, -2.0], [2.4, -1.1], [-7.0, 3.0]], dtype=torch.float64)
        torch.testing.assert_close(D.log_prob(p, points, shared=True, chunk_size=2)[0], distribution.log_prob(points), rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(D.log_prob(p, points[:1]), distribution.log_prob(points[:1]), rtol=1e-13, atol=1e-13)
        entropy, stderr = D.estimate_entropy(p, 40000, generator=torch.Generator().manual_seed(102), chunk_size=1000)
        exact_entropy = math.log(2 * math.pi * math.e * 0.7 * 1.2)
        self.assertLess(abs(entropy.item() - exact_entropy), 5 * stderr.item())
        # For a two-dimensional Gaussian Var[-log p(X)] = 1.
        self.assertAlmostEqual(stderr.item(), 1 / math.sqrt(40000), delta=0.00015)
        central_mass = D.hpd_truth_mass(p, p.means[:, 0], 1000, generator=torch.Generator().manual_seed(103))
        self.assertEqual(central_mass.item(), 0.0)
        radius = math.sqrt(-2 * math.log(0.1))
        truth = p.means[:, 0] + torch.tensor([[radius * 0.7, radius * 0.35]])
        mass = D.hpd_truth_mass(p, truth, 30000, generator=torch.Generator().manual_seed(104), chunk_size=1000)
        self.assertAlmostEqual(mass.item(), 0.9, delta=0.009)

    def test_bimodal_formula_normalization_sampling_and_generator(self):
        p = MDNParams(
            torch.tensor([[math.log(0.3), math.log(0.7)]], dtype=torch.float64),
            torch.tensor([[[-3.0, 0.5], [2.0, -0.7]]], dtype=torch.float64),
            torch.tensor([[[[0.45, 0.0], [0.25, 0.55]], [[0.7, 0.0], [-0.3, 0.8]]]], dtype=torch.float64),
        )
        distribution = torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=p.logits),
            torch.distributions.MultivariateNormal(p.means, scale_tril=p.scale_tril),
        )
        points = torch.tensor([[[-3.0, 0.5], [2.0, -0.7], [-1.0, 0.0], [0.0, 4.0]]], dtype=torch.float64)
        expected = distribution.log_prob(points.permute(1, 0, 2)).T
        torch.testing.assert_close(D.log_prob(p, points, chunk_size=3), expected, rtol=1e-13, atol=1e-13)
        # Integrate over a grid covering >8 standard deviations; this is a
        # bounded known-answer check, not an image/location all-pairs matrix.
        x = torch.linspace(-8, 8, 321, dtype=torch.float64)
        y = torch.linspace(-8, 8, 321, dtype=torch.float64)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        grid = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        integral = D.log_prob(p, grid, shared=True, chunk_size=1024).exp().sum() * (x[1] - x[0]) * (y[1] - y[0])
        self.assertAlmostEqual(integral.item(), 1.0, places=10)
        draws = D.sample(p, 100000, generator=torch.Generator().manual_seed(202))[0]
        same_draws = D.sample(p, 100000, generator=torch.Generator().manual_seed(202))[0]
        torch.testing.assert_close(draws, same_draws, rtol=0, atol=0)
        self.assertAlmostEqual((draws[:, 0] < -1).double().mean().item(), 0.3, delta=0.006)
        weights = p.logits.softmax(-1)[0]
        mean = (weights[:, None] * p.means[0]).sum(dim=0)
        covariance = p.scale_tril[0] @ p.scale_tril[0].transpose(-1, -2)
        offsets = p.means[0] - mean
        covariance = (weights[:, None, None] * (covariance + offsets[:, :, None] * offsets[:, None, :])).sum(dim=0)
        torch.testing.assert_close(draws.mean(dim=0), mean, rtol=0, atol=0.015)
        torch.testing.assert_close(torch.cov(draws.T), covariance, rtol=0.015, atol=0.02)

    def test_batch_rows_shared_points_and_temperature_are_unambiguous(self):
        p = MDNParams(
            torch.zeros(2, 1, dtype=torch.float64),
            torch.tensor([[[0.0, 0.0]], [[3.0, -1.0]]], dtype=torch.float64),
            torch.eye(2, dtype=torch.float64).reshape(1, 1, 2, 2).expand(2, 1, 2, 2),
        )
        truth = p.means[:, 0]
        own = D.log_prob(p, truth)
        shared = D.log_prob(p, truth, shared=True)
        self.assertEqual(shared.shape, (2, 2))
        torch.testing.assert_close(shared.diag(), own)
        self.assertGreater(own[0].item(), shared[0, 1].item())
        scaled = D.scale_covariance(p, 4.0)
        torch.testing.assert_close(scaled.scale_tril, p.scale_tril * 2)
        torch.testing.assert_close(D.log_prob(scaled, truth), own - math.log(4.0))
        entropy1, se1 = D.estimate_entropy(p, 2000, generator=torch.Generator().manual_seed(303))
        entropy2, se2 = D.estimate_entropy(scaled, 2000, generator=torch.Generator().manual_seed(303))
        torch.testing.assert_close(entropy2 - entropy1, torch.full((2,), math.log(4.0), dtype=torch.float64), atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(se2, se1, atol=1e-13, rtol=1e-13)

    def test_complete_raw_input_retains_distance_and_radial_information(self):
        generator = torch.Generator().manual_seed(404)
        mean = torch.randn(2112, generator=generator)
        model = D.ConditionalDensity(mean, 3.7, hidden_dims=(8,), n_components=2).double()
        raw = torch.randn(4, 2112, generator=generator, dtype=torch.float64)
        raw[1] = raw[0] * 2
        normalized = model.normalize_input(raw)
        for i, j in ((0, 1), (0, 2), (1, 3)):
            torch.testing.assert_close(torch.linalg.vector_norm(normalized[i] - normalized[j]), torch.linalg.vector_norm(raw[i] - raw[j]) / model.training_rms, rtol=1e-13, atol=1e-13)
        self.assertFalse(any(isinstance(layer, nn_type) for layer in model.modules() for nn_type in (torch.nn.LayerNorm, torch.nn.BatchNorm1d)))
        torch.testing.assert_close(normalized * model.training_rms + model.training_mean, raw, rtol=1e-13, atol=1e-13)
        changed = raw.clone()
        changed[:, -1] += 10
        self.assertFalse(torch.equal(model(raw).means, model(changed).means))
        with self.assertRaises(ValueError):
            model(raw[:, :-1])
        with self.assertRaises(ValueError):
            D.ConditionalDensity(mean, torch.ones(2112))
        self.assertIn("training_mean", model.state_dict())
        self.assertIn("training_rms", model.state_dict())

    def test_conditional_and_prior_all_parameter_groups_have_finite_gradients(self):
        torch.manual_seed(505)
        centers = torch.tensor([[-1.0, -0.5], [1.0, 0.7]])
        model = D.ConditionalDensity(torch.zeros(2112), 0.5, hidden_dims=(12, 7), n_components=2, initial_means=centers).double()
        raw = torch.randn(7, 2112, dtype=torch.float64, requires_grad=True)
        truth = torch.randn(7, 2, dtype=torch.float64)
        loss = -D.log_prob(model(raw), truth).mean()
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        self.assertTrue((raw.grad.abs().sum(dim=0) > 0).all())
        prior = D.UnconditionalPrior(2, initial_means=centers).double()
        p = prior(7)
        torch.testing.assert_close(p.means[0], centers.double())
        (-D.log_prob(p, truth).mean()).backward()
        self.assertTrue(torch.isfinite(prior.raw.grad).all())
        # logits, both mean entries, both diagonals and the off-diagonal learn.
        self.assertTrue((prior.raw.grad.abs().sum(dim=0) > 0).all())
        self.assertTrue((p.scale_tril.diagonal(dim1=-2, dim2=-1) > 0).all())
        temperature = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        (-D.log_prob(D.scale_covariance(prior(7), temperature), truth).mean()).backward()
        self.assertTrue(torch.isfinite(temperature.grad))

    def test_invalid_controls_fail_explicitly(self):
        p = single_gaussian()
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                D.scale_covariance(p, invalid)
        with self.assertRaises(ValueError):
            D.estimate_entropy(p, 1)
        with self.assertRaises(ValueError):
            D.log_prob(p, torch.zeros(1, 2), chunk_size=0)
        with self.assertRaises(ValueError):
            D.sample(p, 0)
        with self.assertRaises(ValueError):
            D.UnconditionalPrior(2, initial_scale=1e-5)


if __name__ == "__main__":
    unittest.main()
