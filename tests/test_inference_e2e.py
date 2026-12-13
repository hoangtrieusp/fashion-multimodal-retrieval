"""End-to-end production tests for FashionRetrievalEngine (Pure ONNX Runtime, Zero PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fashion_retrieval import FashionRetrievalEngine

MANIFEST_PATH = Path(r"C:\D\fashion-multimodal-retrieval\eval_data\eval_manifest_v1.json")


@pytest.fixture(scope="module")
def engine() -> FashionRetrievalEngine:
    return FashionRetrievalEngine(num_threads=2)


def test_text_search_vietnamese(engine: FashionRetrievalEngine) -> None:
    res = engine.search_text("ao thun den tron khong hoa tiet", top_k=5)
    assert len(res["hits"]) == 5
    top1 = res["hits"][0]
    assert top1.category_slug == "ao-thun"
    assert "Solid" in res["parsed"].patterns


def test_image_search_degraded_and_ood(engine: FashionRetrievalEngine) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # 1. In-domain degraded photo (T1 mild)
    sample = manifest["suite_b"][0]
    res_id = engine.search_image(sample["path"], top_k=5, mode="exact")
    assert res_id["is_ood"] is False
    assert res_id["hits"][0].product_id == sample["product_id"]

    # 2. Out-of-domain image (non-fashion)
    ood_sample = manifest["suite_e"]["images"][0]
    res_ood = engine.search_image(ood_sample["path"], top_k=5, mode="exact")
    assert res_ood["ood_score"] < res_id["ood_score"]


def test_cir_color_swap(engine: FashionRetrievalEngine) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    q = manifest["suite_d"][0]
    res = engine.search_cir(q["source_image_id"], q["modifier_text"], top_k=5)
    assert len(res["hits"]) == 5
    assert res["hits"][0].image_id != q["source_image_id"]
    assert res["hits"][0].color == q["target_color"]


def test_new_product_encoding(engine: FashionRetrievalEngine) -> None:
    sample_path = engine.snap.images[0].lg_webp_path
    out = engine.encode_new_product_image(sample_path)
    for key in ("emb_wise50_hflip", "emb_silhouette", "emb_moda"):
        vec = out[key]
        assert vec.shape == (768,)
        assert not np.isnan(vec).any()
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
