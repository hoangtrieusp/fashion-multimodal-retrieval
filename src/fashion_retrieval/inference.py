"""Production ONNX Runtime Multimodal Fashion Retrieval Engine (Zero PyTorch / Zero Transformers at runtime).

Locked Strongest Architecture:
- Core Backbone: wise_ft_a50 (50% siglip2-base-patch16-384 + 50% zooclaw-fashionsiglip2) FP32 ONNX
- Secondary Vision Branch: moda-fashion-distilled (224px Vision) FP32 ONNX (20% Late-Fusion for Suite B)
- Trainable Head 2: silhouette_adapter.onnx (0.39 MB ResidualBottleneckAdapter for Cross-Color / CIR / OOD)
- Hybrid Vietnamese Search: T2I (no T2T) + BM25F + Zero-LLM vn_query_parser Soft Attribute Boost
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from .catalog import CatalogSnapshot, load_catalog
from .preprocessing import to_moda_pixel_values, to_wise50_pixel_values
from .vn_query_parser import normalize_vn, parse_vn_query

DEFAULT_ARTIFACTS_DIR = Path(r"C:\D\fashion-multimodal-retrieval\artifacts")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - float(np.mean(arr))) / std).astype(np.float32)


def _tokenize_vn_bm25(text: str) -> list[str]:
    acc, unacc = normalize_vn(text)
    toks = re.findall(r"[a-z0-9]+", unacc)
    toks_acc = [t for t in acc.split() if len(t) >= 2]
    return toks + toks_acc


@dataclass(frozen=True)
class SearchHit:
    product_id: str
    image_id: str | None
    name: str
    category_slug: str
    color: str | None
    score: float


class FashionRetrievalEngine:
    """CPU-ready ONNX inference engine designed for 2-vCPU / 16 GB RAM Free-Tier deployment."""

    def __init__(
        self,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
        snap: CatalogSnapshot | None = None,
        num_threads: int = 2,
        ood_silhouette_threshold: float = 0.62,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.onnx_dir = self.artifacts_dir / "onnx"
        self.ood_silhouette_threshold = ood_silhouette_threshold
        self.snap = snap or load_catalog()

        # 1. Load ONNX Runtime sessions (strictly 2-vCPU optimized)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess_vis = ort.InferenceSession(
            str(self.onnx_dir / "wise_ft_a50_vision_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sess_txt = ort.InferenceSession(
            str(self.onnx_dir / "wise_ft_a50_text_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sess_moda = ort.InferenceSession(
            str(self.onnx_dir / "moda_vision_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sess_sil = ort.InferenceSession(
            str(self.onnx_dir / "silhouette_adapter.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        # 2. Load pure Rust tokenizer (zero transformers/torch dependency)
        self.tokenizer = Tokenizer.from_file(str(self.artifacts_dir / "tokenizer" / "tokenizer.json"))
        self.pad_id = self.tokenizer.token_to_id("<pad>") or 0
        self.eos_id = self.tokenizer.token_to_id("<eos>") or 1
        self.max_length = 64

        # 3. Load precomputed 733-variant catalog embeddings
        tbl = pq.read_table(self.artifacts_dir / "catalog_embeddings.parquet")
        self.img_ids: list[str] = tbl["image_id"].to_pylist()
        self.img_pids: list[str] = tbl["product_id"].to_pylist()
        self.img_colors: list[str] = tbl["color"].to_pylist()
        self.img_id_to_idx: dict[str, int] = {iid: idx for idx, iid in enumerate(self.img_ids)}
        self.img_cats: list[str] = [self.snap.products_by_id[pid].category_slug for pid in self.img_pids]

        self.cat_wise50 = np.asarray(tbl["emb_wise50_hflip"].to_pylist(), dtype=np.float32)
        self.cat_sil = np.asarray(tbl["emb_silhouette"].to_pylist(), dtype=np.float32)
        self.cat_moda = np.asarray(tbl["emb_moda"].to_pylist(), dtype=np.float32)

        # 4. Build in-memory BM25F & product attribute tables (< 1 ms per query)
        self.prod_ids = [p.product_id for p in self.snap.products]
        self.pid_to_pidx = {pid: idx for idx, pid in enumerate(self.prod_ids)}
        self._prod_norm_names: list[str] = []
        self._prod_codes: list[str] = []
        self._prod_cats: list[str] = []
        self._prod_colors: list[set[str]] = []
        self._prod_patterns: list[str] = []
        bm25_corpus: list[list[str]] = []

        for p in self.snap.products:
            bm25_corpus.append(
                _tokenize_vn_bm25(p.name) * 3
                + _tokenize_vn_bm25(p.category_name) * 2
                + _tokenize_vn_bm25(" ".join(p.colors)) * 2
                + _tokenize_vn_bm25(p.description)
            )
            _, unacc_name = normalize_vn(p.name)
            self._prod_norm_names.append(unacc_name)
            self._prod_codes.append(p.spu_code.lower())
            self._prod_cats.append(p.category_slug)
            self._prod_colors.append(set(p.colors))
            self._prod_patterns.append(p.hm_graphical_appearance)
        self._bm25 = BM25Okapi(bm25_corpus)

    # --- Low-level ONNX Encoders ---
    def encode_text(self, text: str) -> np.ndarray:
        """Encode a Vietnamese/English query -> (768,) L2-normalized float32 vector."""
        enc = self.tokenizer.encode(text.strip().lower(), add_special_tokens=False)
        ids = enc.ids[: self.max_length - 1] + [self.eos_id]
        if len(ids) < self.max_length:
            ids = ids + [self.pad_id] * (self.max_length - len(ids))
        arr = np.array([ids], dtype=np.int64)
        return self.sess_txt.run(None, {"input_ids": arr})[0][0]

    def encode_image(self, image: str | Path | Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode query image -> (emb_wise50, emb_silhouette, emb_moda), each (768,) L2-normalized."""
        pix_w50 = to_wise50_pixel_values(image, hflip=False)
        pix_moda = to_moda_pixel_values(image, hflip=False)
        e_w50 = self.sess_vis.run(None, {"pixel_values": pix_w50})[0]
        e_sil = self.sess_sil.run(None, {"embedding": e_w50})[0][0]
        e_moda = self.sess_moda.run(None, {"pixel_values": pix_moda})[0][0]
        return e_w50[0], e_sil, e_moda

    def encode_new_product_image(self, image: str | Path | Image.Image) -> dict[str, np.ndarray]:
        """Encode a newly onboarded catalog image (with Offline HFlip average) â€” zero retraining needed."""
        e_orig = self.sess_vis.run(None, {"pixel_values": to_wise50_pixel_values(image, hflip=False)})[0][0]
        e_flip = self.sess_vis.run(None, {"pixel_values": to_wise50_pixel_values(image, hflip=True)})[0][0]
        e_w50_hflip = _l2_normalize(0.5 * e_orig + 0.5 * e_flip)
        e_sil = self.sess_sil.run(None, {"embedding": e_w50_hflip[None, :]})[0][0]
        e_moda = self.sess_moda.run(None, {"pixel_values": to_moda_pixel_values(image, hflip=False)})[0][0]
        return {
            "emb_wise50_hflip": e_w50_hflip,
            "emb_silhouette": e_sil,
            "emb_moda": e_moda,
        }

    # --- High-level Production Search Flows ---
    def _aggregate_to_products(self, img_sims: np.ndarray) -> np.ndarray:
        by_prod: dict[int, list[float]] = {}
        for s, pid in zip(img_sims.tolist(), self.img_pids, strict=True):
            by_prod.setdefault(self.pid_to_pidx[pid], []).append(s)
        out = np.zeros(len(self.prod_ids), dtype=np.float32)
        for pi, vals in by_prod.items():
            out[pi] = 0.85 * max(vals) + 0.15 * (sum(vals) / len(vals))
        return out

    def search_text(self, query: str, top_k: int = 10) -> dict[str, Any]:
        """Vietnamese Hybrid Text Search: 0.50*z(T2I) + 0.30*z(BM25F) + 0.70*AttrBoost + ExactCodeOverride."""
        q_emb = self.encode_text(query)
        t2i_prod = self._aggregate_to_products(self.cat_wise50 @ q_emb)
        bm25_scores = self._bm25.get_scores(_tokenize_vn_bm25(query)).astype(np.float32)

        parsed = parse_vn_query(query)
        qu = parsed.normalized_unacc
        n_prod = len(self.prod_ids)
        attr_boost = np.zeros(n_prod, dtype=np.float32)
        exact_boost = np.zeros(n_prod, dtype=np.float32)

        for pi in range(n_prod):
            b = 0.0
            if parsed.categories:
                b += 1.0 if self._prod_cats[pi] in parsed.categories else -0.45
            if parsed.color_weights:
                cw = max((parsed.color_weights.get(c, 0.0) for c in self._prod_colors[pi]), default=0.0)
                b += 0.85 * cw if cw > 0 else -0.25
            if parsed.patterns and self._prod_patterns[pi] in parsed.patterns:
                b += 0.55
            if parsed.exclude_patterns and self._prod_patterns[pi] in parsed.exclude_patterns:
                b -= 0.65
            attr_boost[pi] = b

            if self._prod_codes[pi] and self._prod_codes[pi] in qu:
                exact_boost[pi] = 3.0
            elif len(qu) >= 6 and (qu in self._prod_norm_names[pi] or self._prod_norm_names[pi] in qu):
                exact_boost[pi] = 1.5

        scores = 0.50 * _zscore(t2i_prod) + 0.30 * _zscore(bm25_scores) + 0.70 * attr_boost + exact_boost
        order = np.argsort(-scores)[:top_k]
        hits = [
            SearchHit(
                product_id=self.prod_ids[j],
                image_id=None,
                name=self.snap.products[j].name,
                category_slug=self._prod_cats[j],
                color=None,
                score=round(float(scores[j]), 4),
            )
            for j in order
        ]
        return {"query": query, "parsed": parsed, "hits": hits}

    def search_image(
        self,
        image: str | Path | Image.Image,
        top_k: int = 10,
        mode: Literal["exact", "silhouette"] = "exact",
    ) -> dict[str, Any]:
        """Visual Search with automatic OOD rejection via silhouette_adapter (AUROC=0.9974)."""
        e_w50, e_sil, e_moda = self.encode_image(image)
        sil_sims = self.cat_sil @ e_sil
        ood_score = float(np.max(sil_sims))
        is_ood = ood_score < self.ood_silhouette_threshold

        if mode == "silhouette":
            sims = sil_sims
        else:
            sims = 0.80 * (self.cat_wise50 @ e_w50) + 0.20 * (self.cat_moda @ e_moda)

        order = np.argsort(-sims)[:top_k]
        hits = [
            SearchHit(
                product_id=self.img_pids[j],
                image_id=self.img_ids[j],
                name=self.snap.products_by_id[self.img_pids[j]].name,
                category_slug=self.img_cats[j],
                color=self.img_colors[j],
                score=round(float(sims[j]), 4),
            )
            for j in order
        ]
        return {"mode": mode, "is_ood": is_ood, "ood_score": round(ood_score, 4), "hits": hits}

    def search_cir(self, source_image_id: str, modifier_text: str, top_k: int = 10) -> dict[str, Any]:
        """Composed Image + Color Modifier Retrieval (< 1 ms on catalog items, CopyTrap=0%)."""
        src_idx = self.img_id_to_idx[source_image_id]
        z_sil = _zscore(self.cat_sil @ self.cat_sil[src_idx])
        parsed_mod = parse_vn_query(modifier_text)
        src_cat = self.img_cats[src_idx]

        c_bonus = np.zeros(len(self.img_ids), dtype=np.float32)
        for j in range(len(self.img_ids)):
            cw = parsed_mod.color_weights.get(self.img_colors[j], 0.0)
            b = 2.5 * cw if cw > 0 else -0.875
            if self.img_cats[j] == src_cat:
                b += 0.45
            c_bonus[j] = b

        sims = z_sil + c_bonus
        sims[src_idx] = -1e9  # Exclude exact source image
        order = np.argsort(-sims)[:top_k]
        hits = [
            SearchHit(
                product_id=self.img_pids[j],
                image_id=self.img_ids[j],
                name=self.snap.products_by_id[self.img_pids[j]].name,
                category_slug=self.img_cats[j],
                color=self.img_colors[j],
                score=round(float(sims[j]), 4),
            )
            for j in order
        ]
        return {"source_image_id": source_image_id, "modifier": modifier_text, "hits": hits}

