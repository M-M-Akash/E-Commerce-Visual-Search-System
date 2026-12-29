import io

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.catalog.constants import Category
from src.ml.backends import load_torch_encoder
from src.ml.config import ml_settings
from src.ml.service import VisualSearchModels, load_encoder_transform
from src.training import finetune, tracking, train
from src.training.compare import Label, compare
from src.training.config import TrainingConfig
from src.training.exceptions import MlflowUnavailable, TooFewPairs
from src.training.service import CatalogueItem, PairResult, summarise

SETTINGS = TrainingConfig(_env_file=None)
SIZE = 16


def item(product_id: int, sha256: str | None = None, category=Category.HAT) -> CatalogueItem:
    return CatalogueItem(
        product_id=product_id,
        name=f"Item {product_id}",
        category=category,
        sha256=sha256 or f"photo-{product_id}",
        embedding=np.zeros(4),
        positive_key="p",
        anchor_key="a",
    )


def learnable_store(count: int) -> tuple[nn.Linear, finetune.Features, list[CatalogueItem]]:
    """Half of the numbers identify the product. The other half is strong noise that differs
    between its two photos, so a layer that learns to ignore it ranks better."""
    random = np.random.default_rng(0)
    identity = random.normal(size=(count, SIZE // 2))

    def photos() -> dict[int, np.ndarray]:
        noise = random.normal(scale=2, size=(count, SIZE // 2))
        rows = np.concatenate([identity, noise], axis=1).astype(np.float32)
        return dict(enumerate(rows))

    torch.manual_seed(0)
    start = nn.Linear(SIZE, 8).requires_grad_(False)
    return start, finetune.Features(photos(), photos()), [item(i) for i in range(count)]


def test_training_improves_pairs_it_has_not_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SETTINGS.model_copy(update={"LEARNING_RATE": 1e-2, "MIN_PAIRS": 200})
    monkeypatch.setattr(train, "training_settings", settings)
    start, features, catalogue = learnable_store(300)
    weights = start.weight.clone()

    outcome = train.run(start, features, catalogue)

    assert outcome.losses[-1] < outcome.losses[0]
    assert outcome.new["all"].ndcg > outcome.current["all"].ndcg + 0.1
    assert outcome.comparison.label == Label.BETTER
    assert list(outcome.curve) == [25, 50, 75, 100]
    assert torch.equal(start.weight, weights)  # trained a copy
    text = train.report(outcome)
    assert "Result: BETTER" in text
    assert "says little" not in text
    # Tested on exactly the pairs that were left out.
    trained = {i.product_id for i in outcome.trained_on}
    assert len(trained) + outcome.new["all"].pairs == 300


def test_few_pairs_are_a_trial_trained_on_all() -> None:
    start, features, catalogue = learnable_store(4)
    outcome = train.run(start, features, catalogue)
    assert outcome.comparison.label == Label.TRIAL
    assert outcome.new["all"].pairs == 4
    assert len(outcome.trained_on) == 4
    assert outcome.curve == {}
    assert "says little" in train.report(outcome)
    assert "ndcg_new/all" in train.charts(outcome)


def test_compares_with_the_live_model() -> None:
    start, features, catalogue = learnable_store(6)
    live, _ = finetune.train_layer(start, features, catalogue, SETTINGS)
    outcome = train.run(start, features, catalogue, live=live, live_trained_on={0, 1})
    expected = finetune.rank_with(live, features, catalogue, catalogue)
    k, size = SETTINGS.NDCG_K, SETTINGS.FIXED_CATALOGUE_SIZE
    assert outcome.current["all"] == summarise(expected, k, size)
    assert "trained on 2 of the tested pairs" in train.report(outcome)


def test_nothing_to_compare() -> None:
    start, features, _ = learnable_store(3)
    alone = [item(0, category=Category.HAT), item(1, category=Category.BAG)]
    outcome = train.run(start, features, [*alone, item(2, category=Category.TOP)])
    assert outcome.comparison is None
    assert "Nothing to compare" in train.report(outcome)


def test_products_with_unreadable_photos_are_left_out() -> None:
    start, features, catalogue = learnable_store(6)
    del features.positives[0], features.anchors[1]
    outcome = train.run(start, features, catalogue)
    assert {i.product_id for i in outcome.trained_on} == {2, 3, 4, 5}


@pytest.mark.parametrize("count", [3, 4, 30, 600])
def test_never_tests_a_photo_it_trained_on(count: int) -> None:
    # Every photo is sold by two shops.
    pairs = [item(i, sha256=f"photo-{i // 2}") for i in range(count * 2)]
    rounds = finetune.split(pairs, SETTINGS)
    assert len(rounds) == (1 if count * 2 >= SETTINGS.MIN_PAIRS else min(5, count))
    for r in rounds:
        assert not {p.sha256 for p in r.train} & {p.sha256 for p in r.test}
        assert len(r.train) + len(r.test) == len(pairs)
    if len(rounds) > 1:
        tested = sorted(p.product_id for r in rounds for p in r.test)
        assert tested == [p.product_id for p in pairs]


def test_fixed_share_never_changes_sides() -> None:
    pairs = [item(i) for i in range(2000)]
    [before] = finetune.split(pairs[:1000], SETTINGS)
    [after] = finetune.split(pairs, SETTINGS)
    assert {p.product_id for p in before.test} <= {p.product_id for p in after.test}
    assert 0.15 < len(after.test) / len(pairs) < 0.25


def test_too_few_pairs() -> None:
    with pytest.raises(TooFewPairs, match="at least 3"):
        finetune.split([item(1), item(2), item(3, sha256="photo-2")], SETTINGS)


def test_same_photo_in_another_shop_is_not_pushed_away() -> None:
    start, features, _ = learnable_store(2)
    twins = [item(0, sha256="same"), item(1, sha256="same")]
    layer, losses = finetune.train_layer(start, features, twins, SETTINGS)
    assert losses[0] == 0  # nothing left to push away from
    assert torch.equal(layer.weight, start.weight)


def results(positions: list[int], category=Category.HAT, first_id: int = 0) -> list[PairResult]:
    return [
        PairResult(item(first_id + i, category=category), position, products=50)
        for i, position in enumerate(positions)
    ]


def test_labels() -> None:
    hats_before, hats_after = results([3] * 80), results([1] * 80)
    assert compare(hats_before, hats_after, SETTINGS, trial=False).label == Label.BETTER
    assert compare(hats_before, hats_after, SETTINGS, trial=True).label == Label.TRIAL
    assert compare(hats_before, hats_before, SETTINGS, trial=False).label == Label.NOT_BETTER

    # One better, one worse: within chance.
    mixed = compare(results([1, 2] * 40), results([2, 1] * 40), SETTINGS, trial=False)
    assert mixed.label == Label.NOT_BETTER
    assert mixed.low < 0 < mixed.high

    # Better on average, but bags got clearly worse.
    before = hats_before + results([1] * 20, Category.BAG, 100)
    after = hats_after + results([2] * 20, Category.BAG, 100)
    comparison = compare(before, after, SETTINGS, trial=False)
    assert comparison.low > 0
    assert (comparison.label, comparison.worse_categories) == (Label.NOT_BETTER, ["bag"])


def test_mlflow_must_be_running() -> None:
    with pytest.raises(MlflowUnavailable, match="docker compose"):
        tracking.check_running("http://127.0.0.1:9")


@pytest.mark.integration
def test_untrained_layer_gives_the_served_embedding() -> None:
    """Swin output + published layer must equal what the worker stores (ONNX)."""
    picture = Image.effect_noise((300, 400), 80).convert("RGB")
    file = io.BytesIO()
    picture.save(file, "PNG")
    models = VisualSearchModels(ml_settings, load_detector=False)
    served = models.last_layer.embed(models.photo_output(file.getvalue())[0])
    encoder = load_torch_encoder(ml_settings)
    image = load_encoder_transform(ml_settings)(VisualSearchModels.decode_image(file.getvalue()))
    with torch.inference_mode():
        output = encoder.swin(image[None]).pooler_output.numpy()
    [rebuilt] = finetune.embed(encoder.embedding_layer, {1: output[0]}).values()
    assert rebuilt == pytest.approx(served, abs=1e-4)
