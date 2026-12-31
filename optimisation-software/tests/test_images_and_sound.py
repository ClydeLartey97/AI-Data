"""Models that read images or sound: the time, power and memory they need."""
from __future__ import annotations

from dataclasses import replace

import pytest

from app import components, simulator
from core import models
from hardware import makers, saved

M5 = saved.SavedDevice("saved-1", "Mac", "m5", 1)
PHOTOS = saved.Dataset("saved-2", "Photos", 1000, 1, 0.0, kind="images")
VIT = saved.ModelSetup("saved-3", "Setup", "vit-s-16", "training", batch_size=16)


def _estimate(setup=VIT, data=PHOTOS, device=M5):
    return saved.estimate(device, setup, data, learn=False)


# One M5 on 31 Dec 2026, with made-up data: parameters, layers, width, pieces, batch,
# whether it was only run, seconds for a batch, watts and GB.
@pytest.mark.parametrize("params, layers, hidden, pieces, batch, run, seconds, watts, gb", [
    (5850664, 12, 192, 1500, 1, False, 0.02929, 16.6, 0.55),
    (26071528, 8, 512, 500, 2, False, 0.03282, 17.7, 1.03),
    (5421288, 6, 256, 1500, 6, False, 0.1439, 11.6, 2.13),
    (26339816, 8, 512, 1024, 3, False, 0.1101, 15.2, 1.91),
    (78305256, 6, 1024, 1500, 2, False, 0.2577, 16.4, 2.49),
    (5850664, 12, 192, 1500, 2, True, 0.008938, 23.5, 0.18),
    (26071528, 8, 512, 500, 4, True, 0.01065, 23.6, 0.25),
    (5421288, 6, 256, 1500, 12, True, 0.03586, 25.1, 0.68),
    (26339816, 8, 512, 1024, 6, True, 0.03383, 25.4, 0.67),
    (78305256, 6, 1024, 1500, 4, True, 0.08708, 24.8, 0.83),
])
def test_estimates_are_close_to_what_was_measured(monkeypatch, params, layers, hidden,
                                                  pieces, batch, run, seconds, watts, gb):
    monkeypatch.setitem(models.CATALOGUE, "tried", models.Model(
        "tried", "Tried", "Images", params / 1e9, reads="images", pieces=pieces))
    monkeypatch.setitem(models.ARCHITECTURES, "tried",
                        models.Architecture(layers, hidden, 8, 8))
    result = _estimate(replace(VIT, model="tried", batch_size=batch,
                               method="inference" if run else "training"),
                       replace(PHOTOS, examples=batch * 1000))
    assert result["runtime_hours"] * 3.6 == pytest.approx(seconds, rel=0.2)
    assert result["it_power_kw"] * 1000 == pytest.approx(watts, rel=0.3)
    assert result["memory_required_gb"] == pytest.approx(gb, rel=0.45)


def test_the_model_sets_the_length_of_an_example():
    assert _estimate()["tokens"] == 197 * 1000
    longer = replace(VIT, sequence_length=64)
    assert _estimate(longer)["runtime_hours"] == _estimate()["runtime_hours"]


@pytest.mark.parametrize("setup, data, said", [
    (VIT, saved.Dataset("saved-4", "Reviews", 10, 50), "reads images, but Reviews holds text"),
    (replace(VIT, model="ast-base"), PHOTOS, "reads sound, but Photos holds images"),
    (replace(VIT, model="smollm2-360m"), PHOTOS, "reads text, but Photos holds images"),
])
def test_a_model_and_a_dataset_must_go_together(setup, data, said):
    with pytest.raises(saved.DeviceError, match=said):
        _estimate(setup, data)


def test_running_is_much_quicker_than_training_and_testing_is_counted():
    training = _estimate()
    running = _estimate(replace(VIT, method="inference"))
    assert running["runtime_hours"] < 0.4 * training["runtime_hours"]
    tested = _estimate(data=replace(PHOTOS, test_share=0.2))
    assert tested["runtime_hours"] < training["runtime_hours"]


def test_a_maker_with_no_measurements_still_gets_an_estimate():
    nvidia = replace(M5, accelerator="h100-sxm")
    assert makers.MAKERS["NVIDIA"].examples is None
    for method in ("training", "inference"):
        result = _estimate(replace(VIT, method=method), device=nvidia)
        assert result["runtime_hours"] > 0 and result["memory_required_gb"] > 0


def test_lora_is_only_for_text():
    raw = {"name": "Try", "model": "vit-b-16", "method": "lora"}
    with pytest.raises(saved.DeviceError, match="LoRA is only for models that read text"):
        saved.parse_setup(raw, "saved-3")


def test_a_dataset_of_images_needs_only_their_number():
    raw = {"name": "Cats", "examples": 500, "test_share": 0.1, "kind": "images"}
    data = saved.parse_dataset(raw, "saved-2")
    assert (data.kind, data.examples, data.description) == ("images", 500, "500 images")
    assert saved.parse_dataset(data.stored(), "saved-2").kind == "images"
    assert "kind" not in saved.Dataset("saved-5", "Text", 10, 50).stored()
    with pytest.raises(saved.DeviceError, match="what the dataset holds"):
        saved.parse_dataset({**raw, "kind": "video"}, "saved-2")


def test_only_components_offers_them():
    assert "ViT-B/16" in components.render()
    assert all(m["family"] not in ("Images", "Sound")
               for m in simulator.model_specs().values())
    assert not {"Images", "Sound"} & set(models.families())
