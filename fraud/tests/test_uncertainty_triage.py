import json
from pathlib import Path

import numpy as np
import pytest

from fraud.src.uncertainty_triage import render_report, topk_metrics, uncertainty_scores


def test_uncertainty_scores_are_symmetric_in_binary_logit():
    logits = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    probabilities, entropy, band = uncertainty_scores(logits)

    assert probabilities[0] == pytest.approx(1.0 - probabilities[-1])
    assert entropy[1] == pytest.approx(entropy[-2])
    assert band[1] == pytest.approx(band[-2])
    assert entropy[2] == pytest.approx(np.log(2.0))
    assert band[2] == pytest.approx(0.5)


def test_binary_entropy_and_probability_band_have_same_ranked_lift():
    labels = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int8)
    logits = np.array([-2.0, -0.5, 0.25, 0.8, 1.5, -0.1, 2.0, -3.0])
    _, entropy, band = uncertainty_scores(logits)

    ent_rows = topk_metrics(labels, entropy, (0.25, 0.5))
    band_rows = topk_metrics(labels, band, (0.25, 0.5))
    assert [row["lift"] for row in ent_rows] == pytest.approx(
        [row["lift"] for row in band_rows]
    )


def test_rendered_plain_language_section_avoids_technical_terms():
    result_path = Path("fraud/results/uncertainty_triage.json")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    report = render_report(result)
    plain_section = report.split("## Sade Anlatım\n", maxsplit=1)[1]

    for jargon in ("lift", "p(fraud)", "ikili tahmin", "entropi", "precision"):
        assert jargon not in plain_section.lower()
    assert "yüzde 0,45" in plain_section
    assert "3,4 kat" in plain_section
    assert "Model yapısı değişmedi, yalnızca sıralama ölçümü eklendi." in plain_section
    assert "insan analistlerin değerlendirmesiyle sınamak" in plain_section


def test_topk_metrics_fractionally_allocate_boundary_ties():
    labels = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    scores = np.array([3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 0.0, -1.0])

    result = topk_metrics(labels, scores, (0.25,))[0]

    assert result["top_n"] == 2
    assert result["captured_fraud_expected"] == pytest.approx(1.0 + 1.0 / 3.0)
    assert result["capture_rate"] == pytest.approx(2.0 / 3.0)
    assert result["precision"] == pytest.approx(2.0 / 3.0)
    assert result["lift"] == pytest.approx((2.0 / 3.0) / (2.0 / 8.0))
    assert result["boundary_tie_rows"] == 3


def test_topk_metrics_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="positive labels"):
        topk_metrics(np.zeros(3, dtype=np.int8), np.arange(3))
    with pytest.raises(ValueError, match="finite"):
        topk_metrics(np.array([1, 0]), np.array([0.0, np.nan]))
