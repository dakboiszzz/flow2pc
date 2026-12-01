"""Full-model scalar query contracts; execute only with test authorization."""

from pathlib import Path

import numpy as np
import pytest
import torch

from flow2pc.experiments.pc_queries import DirectPC, ScalarGaussianMixture
from flow2pc.experiments.feature_queries import event_metrics, event_rows
from flow2pc.utils.config import load_config


def test_scalar_mixture_has_known_standard_normal_density_and_probability():
    law = ScalarGaussianMixture([0.], [1.], [1.])
    assert law.log_prob([[0.]])[0] == pytest.approx(-.5 * np.log(2 * np.pi))
    assert law.rectangle_probability([-np.inf], [0.]) == pytest.approx(.5)
    assert law.rectangle_probability([-np.inf], [np.inf]) == pytest.approx(1.)


@pytest.mark.parametrize("probability, expected", [
    (np.nextafter(1., np.inf), 1.),
    (np.nextafter(0., -np.inf), 0.),
    (.25, .25),
])
def test_scalar_event_accepts_only_roundoff_at_probability_boundaries(monkeypatch, probability, expected):
    law = ScalarGaussianMixture([0.], [1.], [1.])
    # Model the weighted CDF sum's last floating-point operation independently
    # of the platform's BLAS reduction order.
    monkeypatch.setattr(np, "dot", lambda weights, masses: probability)
    assert law.rectangle_probability([-np.inf], [100.]) == expected


@pytest.mark.parametrize("probability", [1. + 1e-10, -1e-10, np.nan, np.inf, -np.inf])
def test_scalar_event_rejects_material_errors_and_nonfinite_values(monkeypatch, probability):
    law = ScalarGaussianMixture([0.], [1.], [1.])
    monkeypatch.setattr(np, "dot", lambda weights, masses: probability)
    with pytest.raises(FloatingPointError, match="Invalid scalar mixture event probability"):
        law.rectangle_probability([-np.inf], [100.])


def test_many_component_saturated_cdf_produces_valid_event_rows():
    # Conditional teacher KDEs can have thousands of components, with a cutoff
    # above every component. The mathematical event probability is one.
    weights = np.arange(1., 2049.)
    law = ScalarGaussianMixture(np.linspace(-2., 2., len(weights)),
                                np.full(len(weights), .05), weights / weights.sum())
    rows = event_rows(law, [-1., 1.], [100.] * 5,
                      {"role": "teacher", "feature": 1, "case": 0})
    assert len(rows) == 10
    assert all(0. <= row["probability"] <= 1. for row in rows)
    assert all(row["probability"] == pytest.approx(1.) for row in rows)
    assert law.rectangle_probability([10.], [11.]) == 0.


def test_feature_event_failure_includes_probability_and_condition():
    class InvalidLaw:
        def rectangle_probability(self, lower, upper):
            return 1.01

    with pytest.raises(FloatingPointError, match=r"1\.01.*teacher.*case.*7"):
        event_rows(InvalidLaw(), [0.], [0.] * 5, {"role": "teacher", "case": 7})


def test_full_hclt_feature_marginals_and_conditionals_match_original_messages():
    from flow2pc.pc.hclt_pc import TimeDependentHCLTPC

    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = TimeDependentHCLTPC([-1, 0, 1, 1, 0], num_latents=4, fourier_zero_center=False).double().eval()
        with torch.no_grad():
            model.root_logits.normal_(0, .4)
            model.transition_logits.normal_(0, .4)
            model.mean_coefficients.normal_(0, .5)
        pc = DirectPC(model, {"shift": [0.] * 5, "scale": [1.] * 5}, np.zeros(5), np.ones(5))
        law = pc.at(.5)
        points = np.linspace(-2, 2, 11)[:, None]
        np.testing.assert_allclose(law.feature(2).log_prob(points), law.marginal_log_prob(points, [2]), atol=1e-10)
        conditional = law.condition([0, 4], [.2, -.3])
        scalar = conditional.feature(2)
        joint = np.column_stack((np.full(11, .2), np.full(11, -.3), points[:, 0]))
        expected = law._marginal(pc.tensor(joint), [0, 4, 2]) - conditional.log_normalizer
        np.testing.assert_allclose(scalar.log_prob(points), expected.detach().numpy(), atol=1e-10)
        probability = conditional.rectangle_probability([-np.inf] * 3, [np.inf, 0., np.inf])
        assert scalar.rectangle_probability([-np.inf], [0.]) == pytest.approx(probability, abs=1e-10)
        assert model.dim == 5 and all(p.grad is None for p in model.parameters())


def test_feature_event_ece_aggregates_outcomes_before_absolute_error():
    law = ScalarGaussianMixture([0.], [1.], [1.])
    base = {"role": "student", "seed": 0, "time_index": 1, "mask_id": "", "feature": 0}
    rows = event_rows(law, [-1., 1.], [0.] * 5, base)
    assert event_metrics(rows)["feature_event_ece"] == pytest.approx(0.)
    assert event_metrics(rows)["feature_event_brier"] == pytest.approx(.25)


def test_cite_configs_keep_full_models_and_pin_the_fixed_nll_ablation():
    root = Path(__file__).resolve().parents[2]
    for experiment in ("e3_1", "e3_2"):
        for method in ("alicfm", "otpfm"):
            for dataset in ("cite5", "cite50", "cite100"):
                cfg = load_config(root / f"configs/experiments/{experiment}/{method}/source_nll_cite/{method}_{dataset}_hclt.yaml")
                assert cfg["dataset"] == dataset and cfg["stage"] == "evaluate"
                assert cfg["evaluation"]["query_mode"] == "feature_queries"
                assert cfg["evaluation"]["time_indices"] == [1]
                assert cfg["evaluation"]["student_inference"] == "direct_pc"
                assert cfg["selection"]["pinned_checkpoint"].endswith("/checkpoints/best.pt")
                assert cfg["logging"]["project"] == "flow2pc"
                if experiment == "e3_2":
                    assert cfg["evaluation"]["observed_masks"] == [[0]]
                    assert cfg["evaluation"]["query_features"] == [1, 2, 3]
