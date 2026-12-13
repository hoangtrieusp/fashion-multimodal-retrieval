"""Read-only loader for the frozen system catalog snapshot (300 products, 733 images)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

DEFAULT_SOURCE_ROOT = Path(r"C:\D\TMDT_Thoi_trang\local_artifacts")


@dataclass(frozen=True)
class ProductRecord:
    product_id: str
    spu_code: str
    slug: str
    name: str
    description: str
    category_id: str
    category_slug: str
    category_name: str
    external_ref: str
    colors: tuple[str, ...]
    hm_product_type: str
    hm_graphical_appearance: str
    hm_index_group: str
    hm_detail_desc: str


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    product_id: str
    variant_id: str
    color: str
    image_key: str
    image_role: str
    is_primary: bool
    sort_order: int
    lg_webp_path: Path
    md_webp_path: Path


@dataclass(frozen=True)
class CatalogSnapshot:
    snapshot_hash: str
    products: list[ProductRecord]
    images: list[ImageRecord]
    products_by_id: dict[str, ProductRecord]
    images_by_id: dict[str, ImageRecord]
    images_by_product: dict[str, list[ImageRecord]]
    categories: dict[str, dict[str, Any]]


def _resolve_webp(webp_root: Path, image_key: str, suffix: str) -> Path:
    parts = Path(image_key).parts
    rel = Path(*parts[1:]) if parts and parts[0] == "products" else Path(image_key)
    return webp_root / f"{rel}{suffix}"


def load_catalog(source_root: Path = DEFAULT_SOURCE_ROOT) -> CatalogSnapshot:
    """Load exact system catalog (read-only) and verify 100% image path integrity."""
    proc = source_root / "processed"
    webp_root = source_root / "images_webp"

    cats_raw = pq.read_table(proc / "categories.parquet").to_pylist()
    prods_raw = pq.read_table(proc / "products.parquet").to_pylist()
    vars_raw = pq.read_table(proc / "product_variants.parquet").to_pylist()
    imgs_raw = pq.read_table(proc / "product_images.parquet").to_pylist()
    hm_raw = pq.read_table(source_root / "raw" / "hm_articles.parquet").to_pylist()

    cat_by_id = {str(c["id"]): c for c in cats_raw}
    var_by_id = {str(v["id"]): v for v in vars_raw}

    colors_by_prod: dict[str, set[str]] = {}
    for v in vars_raw:
        colors_by_prod.setdefault(str(v["product_id"]), set()).add(str(v["color"]))

    hm_by_code: dict[str, dict[str, Any]] = {}
    for row in hm_raw:
        pc = str(row.get("product_code", ""))
        if pc and pc not in hm_by_code:
            hm_by_code[pc] = row

    products: list[ProductRecord] = []
    for p in sorted(prods_raw, key=lambda x: str(x["spu_code"])):
        if not p.get("is_active", True):
            continue
        pid = str(p["id"])
        cat = cat_by_id[str(p["category_id"])]
        ext = str(p.get("external_ref") or "")
        hm = hm_by_code.get(ext, {})
        products.append(
            ProductRecord(
                product_id=pid,
                spu_code=str(p["spu_code"]),
                slug=str(p["slug"]),
                name=str(p["name"]),
                description=str(p["description"]),
                category_id=str(p["category_id"]),
                category_slug=str(cat["slug"]),
                category_name=str(cat["name"]),
                external_ref=ext,
                colors=tuple(sorted(colors_by_prod.get(pid, set()))),
                hm_product_type=str(hm.get("product_type_name") or ""),
                hm_graphical_appearance=str(hm.get("graphical_appearance_name") or ""),
                hm_index_group=str(hm.get("index_group_name") or ""),
                hm_detail_desc=str(hm.get("detail_desc") or ""),
            )
        )

    active_ids = {p.product_id for p in products}
    images: list[ImageRecord] = []
    images_by_product: dict[str, list[ImageRecord]] = {}

    for row in sorted(imgs_raw, key=lambda x: (str(x["product_id"]), int(x["sort_order"]), str(x["id"]))):
        pid = str(row["product_id"])
        if pid not in active_ids:
            continue
        vid = str(row["variant_id"])
        v = var_by_id[vid]
        lg_path = _resolve_webp(webp_root, str(row["image_key"]), "-lg.webp")
        md_path = _resolve_webp(webp_root, str(row["image_key"]), "-md.webp")
        if not lg_path.exists():
            raise FileNotFoundError(f"Missing catalog image: {lg_path}")
        rec = ImageRecord(
            image_id=str(row["id"]),
            product_id=pid,
            variant_id=vid,
            color=str(v["color"]),
            image_key=str(row["image_key"]),
            image_role=str(row.get("image_role") or "studio_primary"),
            is_primary=bool(row.get("is_primary", False)),
            sort_order=int(row.get("sort_order", 0)),
            lg_webp_path=lg_path,
            md_webp_path=md_path,
        )
        images.append(rec)
        images_by_product.setdefault(pid, []).append(rec)

    hasher = hashlib.sha256()
    hasher.update(
        json.dumps(
            {
                "n_products": len(products),
                "n_images": len(images),
                "product_ids": [p.product_id for p in products],
                "image_keys": [i.image_key for i in images],
            },
            sort_keys=True,
        ).encode("utf-8")
    )

    return CatalogSnapshot(
        snapshot_hash=hasher.hexdigest()[:16],
        products=products,
        images=images,
        products_by_id={p.product_id: p for p in products},
        images_by_id={i.image_id: i for i in images},
        images_by_product=images_by_product,
        categories=cat_by_id,
    )
