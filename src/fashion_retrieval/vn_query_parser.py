"""Zero-LLM Vietnamese Fashion Query Parser (< 5 ms, < 5 MB RAM) separating Core Ontology from Catalog Mapper."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# 1. Static typo/Telex confusion map (never touches brand/model names)
CONFUSION_MAP: dict[str, str] = {
    "aos": "ao",
    "quaanf": "quan",
    "trangs": "trang",
    "aothun": "ao thun",
    "somi": "so mi",
    "aosomi": "ao so mi",
    "tshirt": "t-shirt",
    "t-shrit": "t-shirt",
    "blazzer": "blazer",
    "hoddie": "hoodie",
    "cadigan": "cardigan",
    "sooc": "short",
    "sot": "short",
    "jin": "jean",
    "jeans": "jean",
    "paster": "pastel",
    "ko": "khong",
    "k": "khong",
    "form": "form",
    "phom": "form",
    "oversize": "oversized",
    "over size": "oversized",
}

# 2. Core Fashion Ontology (general VN fashion -> EN visual concepts, independent of 300-product catalog)
CORE_GARMENT_PHRASES: dict[str, tuple[str, str]] = {
    # phrase_unacc: (en_visual_term, canonical_category_hint)
    "ao khoac blazer": ("blazer jacket", "ao-khoac"),
    "ao khoac denim": ("denim jacket", "ao-khoac"),
    "ao khoac bo": ("denim jacket", "ao-khoac"),
    "ao khoac da": ("leather biker jacket", "ao-khoac"),
    "ao khoac len": ("knit cardigan", "ao-khoac"),
    "ao khoac cardigan": ("cardigan sweater", "ao-khoac"),
    "ao khoac mu": ("hoodie sweatshirt", "ao-khoac"),
    "ao hoodie": ("hoodie sweatshirt", "ao-khoac"),
    "ao blazer": ("blazer jacket", "ao-khoac"),
    "ao vest": ("tailored blazer", "ao-khoac"),
    "ao cardigan": ("cardigan", "ao-khoac"),
    "ao khoac": ("lightweight jacket", "ao-khoac"),
    "ao so mi": ("button-up shirt blouse", "ao-so-mi"),
    "ao kieu": ("women blouse top", "ao-so-mi"),
    "ao ba lo": ("sleeveless tank vest top", "ao-thun"),
    "ao sat nach": ("sleeveless tank top", "ao-thun"),
    "tank top": ("sleeveless tank top", "ao-thun"),
    "ao phong": ("casual t-shirt", "ao-thun"),
    "ao thun": ("casual t-shirt", "ao-thun"),
    "ao polo": ("polo shirt", "ao-thun"),
    "ao the thao": ("athletic activewear sports top", "do-the-thao"),
    "do the thao": ("athletic sportswear activewear", "do-the-thao"),
    "chan vay": ("skirt", "vay-dam"),
    "vay lien": ("one-piece dress", "vay-dam"),
    "vay dam": ("dress", "vay-dam"),
    "dam": ("dress", "vay-dam"),
    "vay": ("dress skirt", "vay-dam"),
    "jumpsuit": ("jumpsuit playsuit", "vay-dam"),
    "quan short": ("shorts", "quan-short"),
    "quan dui": ("shorts", "quan-short"),
    "quan coc": ("shorts", "quan-short"),
    "quan bo": ("denim jeans", "quan-dai"),
    "quan jean": ("denim jeans", "quan-dai"),
    "quan tay": ("tailored trousers", "quan-dai"),
    "quan dai": ("long trousers pants", "quan-dai"),
    "quan ong rong": ("wide-leg trousers", "quan-dai"),
    "that lung": ("waist belt", "phu-kien"),
    "day nit": ("waist belt", "phu-kien"),
    "tui xach": ("handbag shoulder bag", "phu-kien"),
    "tui deo": ("crossbody bag", "phu-kien"),
    "kinh ram": ("sunglasses", "phu-kien"),
    "kinh mat": ("sunglasses", "phu-kien"),
    "khan choang": ("lightweight scarf", "phu-kien"),
    "khan quang co": ("scarf", "phu-kien"),
    "vong co": ("necklace jewelry", "phu-kien"),
    "bong tai": ("earrings jewelry", "phu-kien"),
    "day buoc toc": ("hair scrunchie tie", "phu-kien"),
    "phu kien": ("fashion accessory", "phu-kien"),
}

CORE_COLOR_PHRASES: dict[str, tuple[str, dict[str, float]]] = {
    # phrase_unacc: (en_color, catalog_mapper_weights)
    "xanh navy": ("navy blue", {"Xanh Navy": 1.0, "Đen": 0.25}),
    "xanh than": ("navy blue", {"Xanh Navy": 1.0, "Đen": 0.25}),
    "xanh den": ("dark navy blue", {"Xanh Navy": 1.0, "Đen": 0.4}),
    "navy": ("navy blue", {"Xanh Navy": 1.0}),
    "xanh reu": ("olive green", {"Xanh Rêu": 1.0, "Xanh Khaki": 0.5}),
    "xanh bo doi": ("olive green", {"Xanh Rêu": 1.0, "Xanh Khaki": 0.5}),
    "olive": ("olive green", {"Xanh Rêu": 1.0, "Xanh Khaki": 0.5}),
    "xanh khaki": ("khaki green", {"Xanh Khaki": 1.0, "Xanh Rêu": 0.5}),
    "kaki": ("khaki", {"Xanh Khaki": 1.0, "Be": 0.4}),
    "xanh ngoc": ("mint turquoise green", {"Xanh Ngọc": 1.0}),
    "xanh mint": ("mint green", {"Xanh Ngọc": 1.0}),
    "hong pastel": ("pastel light pink", {"Hồng Pastel": 1.0}),
    "hong phan": ("pastel light pink", {"Hồng Pastel": 1.0}),
    "hong nhat": ("light pink", {"Hồng Pastel": 1.0}),
    "do do": ("burgundy dark red", {"Đỏ Đô": 1.0}),
    "do ruou": ("burgundy wine red", {"Đỏ Đô": 1.0}),
    "mau man": ("burgundy plum red", {"Đỏ Đô": 1.0}),
    "vang kem": ("cream off-white", {"Vàng Kem": 1.0, "Be": 0.6, "Trắng": 0.3}),
    "mau kem": ("cream beige", {"Vàng Kem": 1.0, "Be": 0.6}),
    "trang sua": ("cream off-white", {"Vàng Kem": 0.9, "Trắng": 0.7}),
    "cam dat": ("terracotta burnt orange", {"Cam Đất": 1.0}),
    "cam chay": ("burnt orange", {"Cam Đất": 1.0}),
    "nau xam": ("taupe grey-brown", {"Nâu Xám": 1.0, "Nâu": 0.5, "Xám": 0.4}),
    "nau tay": ("taupe brown", {"Nâu Xám": 1.0, "Nâu": 0.6}),
    "bac anh kim": ("metallic silver", {"Bạc Ánh Kim": 1.0, "Xám": 0.3}),
    "anh kim": ("metallic silver", {"Bạc Ánh Kim": 1.0}),
    "tim oai huong": ("lavender light purple", {"Tím Oải Hương": 1.0}),
    "tim nhat": ("lavender light purple", {"Tím Oải Hương": 1.0}),
    "tim lavender": ("lavender purple", {"Tím Oải Hương": 1.0}),
    "mau be": ("beige", {"Be": 1.0, "Vàng Kem": 0.5}),
    "be nhat": ("light beige", {"Be": 1.0, "Vàng Kem": 0.5}),
    "mau den": ("black", {"Đen": 1.0}),
    "mau trang": ("white", {"Trắng": 1.0}),
    "den": ("black", {"Đen": 1.0}),
    "trang": ("white", {"Trắng": 1.0}),
    "be": ("beige", {"Be": 1.0, "Vàng Kem": 0.4}),
    "xam": ("grey", {"Xám": 1.0}),
    "ghi": ("grey", {"Xám": 1.0}),
    "nau": ("brown", {"Nâu": 1.0, "Nâu Xám": 0.4}),
    "bac": ("silver", {"Bạc Ánh Kim": 1.0}),
}

CORE_PATTERN_PHRASES: dict[str, tuple[str, str]] = {
    "hoa tiet toan than": ("all over floral print pattern", "All over pattern"),
    "hoa tiet hoa van": ("all over floral pattern", "All over pattern"),
    "hoa nhi": ("small floral print pattern", "All over pattern"),
    "hoa tiet": ("patterned print", "All over pattern"),
    "ke soc": ("striped pattern", "Stripe"),
    "ke caro": ("plaid check pattern", "Check"),
    "det melange": ("melange heather knit", "Melange"),
    "tron toi gian": ("solid plain minimalist", "Solid"),
    "tron": ("solid plain", "Solid"),
    "vai bo denim": ("denim fabric", "Denim"),
    "denim": ("denim", "Denim"),
}

CORE_FIT_MATERIAL_PHRASES: dict[str, str] = {
    "form rong": "oversized loose fit",
    "phom rong": "oversized loose fit",
    "form om": "slim fitted silhouette",
    "dang om": "slim fitted silhouette",
    "phom om": "slim fitted silhouette",
    "thun gan": "ribbed jersey knit",
    "thun jersey": "jersey cotton",
    "vai luoi": "breathable mesh",
    "linen": "linen fabric",
    "cotton": "cotton fabric",
    "viscose": "viscose fabric",
    "di lam cong so": "office smart casual",
    "tap gym chay bo": "gym running activewear",
    "di choi du tiec": "party evening wear",
    "di bien": "summer beach wear",
}


def normalize_vn(text: str) -> tuple[str, str]:
    acc = unicodedata.normalize("NFC", text).strip().lower()
    acc = re.sub(r"[-_/,]+", " ", acc)
    acc = re.sub(r"\s+", " ", acc)
    unacc = acc.replace("đ", "d")
    unacc = "".join(ch for ch in unicodedata.normalize("NFKD", unacc) if not unicodedata.combining(ch))
    tokens = [CONFUSION_MAP.get(tok, tok) for tok in unacc.split()]
    unacc_clean = " ".join(tokens)
    return acc, unacc_clean


@dataclass
class ParsedQuery:
    raw: str
    normalized_acc: str
    normalized_unacc: str
    categories: list[str] = field(default_factory=list)
    color_weights: dict[str, float] = field(default_factory=dict)
    patterns: list[str] = field(default_factory=list)
    exclude_patterns: list[str] = field(default_factory=list)
    en_query: str = ""
    en_prompts: list[str] = field(default_factory=list)


def _match_longest(text: str, vocab: dict[str, object]) -> tuple[list[tuple[str, object]], str]:
    found: list[tuple[str, object]] = []
    remaining = f" {text} "
    for phrase in sorted(vocab.keys(), key=lambda x: (-len(x.split()), -len(x))):
        needle = f" {phrase} "
        if needle in remaining:
            found.append((phrase, vocab[phrase]))
            remaining = remaining.replace(needle, " ", 1)
    return found, " ".join(remaining.split())


def parse_vn_query(raw: str) -> ParsedQuery:
    acc, unacc = normalize_vn(raw)
    out = ParsedQuery(raw=raw, normalized_acc=acc, normalized_unacc=unacc)

    # 1. Negation rewrite BEFORE CLIP prompt building
    work = unacc
    if re.search(r"\bkhong hoa tiet\b", work):
        work = re.sub(r"\bkhong hoa tiet\b", " tron ", work)
        out.patterns.append("Solid")
        out.exclude_patterns.extend(["All over pattern", "Stripe", "Check"])
    if re.search(r"\bkhong tay\b", work):
        work = re.sub(r"\bkhong tay\b", " ao sat nach ", work)

    # 2. Longest-match-first extraction
    en_parts: list[str] = []
    garments, work = _match_longest(work, CORE_GARMENT_PHRASES)
    for _, val in garments:
        en_t, cat_slug = val  # type: ignore[misc]
        en_parts.append(en_t)
        if cat_slug not in out.categories:
            out.categories.append(cat_slug)

    colors, work = _match_longest(work, CORE_COLOR_PHRASES)
    for _, val in colors:
        en_c, cmap = val  # type: ignore[misc]
        en_parts.insert(0, en_c)
        for k, w in cmap.items():
            out.color_weights[k] = max(out.color_weights.get(k, 0.0), w)

    patterns, work = _match_longest(work, CORE_PATTERN_PHRASES)
    for _, val in patterns:
        en_p, pat_name = val  # type: ignore[misc]
        en_parts.append(en_p)
        if pat_name not in out.patterns:
            out.patterns.append(pat_name)

    fits, work = _match_longest(work, CORE_FIT_MATERIAL_PHRASES)
    for _, en_f in fits:
        en_parts.append(str(en_f))

    # Pass through any remaining English/brand tokens (e.g. "ariella", "mona", "KOMA-0002")
    stop_vn = {"mau", "chat", "vai", "cho", "mac", "cua", "nu", "nam", "unisex", "kieu", "nay"}
    rem_tokens = [t for t in work.split() if t not in stop_vn and len(t) >= 2]
    if rem_tokens:
        en_parts.extend(rem_tokens)

    en_core = " ".join(dict.fromkeys(" ".join(en_parts).split()))
    out.en_query = en_core if en_core else unacc
    out.en_prompts = [
        f"a studio photo of {out.en_query}",
        f"fashion product photo of {out.en_query}",
    ]
    return out
