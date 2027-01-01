"""Bilingual (Chinese + English) natural-language pattern-drafting parser.

Strict DAG Layer L3 (`agent`): imports only from `catalog/`, `fabrics.py`, and stdlib.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ..catalog.garments import OUTFIT_TEMPLATES
from ..catalog.measurements import (
    CN_STANDARD_SIZE_PROFILES,
    DRAFTING_PROFILES,
    SIZE_GRADE_SCALE,
)
from ..fabrics import FabricLibrary

# Canonical 10 calibrated Rust fabric preset keys (verified against FabricLibrary)
CANONICAL_FABRIC_PRESETS: tuple[str, ...] = (
    "cotton_poplin",
    "cotton_twill",
    "denim_12oz",
    "interlining_canvas",
    "jersey_knit",
    "organza",
    "rib_knit",
    "silk_chiffon",
    "silk_satin",
    "wool_melton",
)

_CACHED_FABRIC_SET: frozenset[str] | None = None


def _available_fabric_presets() -> frozenset[str]:
    global _CACHED_FABRIC_SET
    if _CACHED_FABRIC_SET is None:
        try:
            _CACHED_FABRIC_SET = frozenset(FabricLibrary().names())
        except Exception:
            _CACHED_FABRIC_SET = frozenset(CANONICAL_FABRIC_PRESETS)
    return _CACHED_FABRIC_SET


@dataclass
class DesignIntent:
    """Structured tailoring intent parsed from natural language across MD/CLO Stages 1-7."""

    language: str = "en"
    template: str | None = None
    profile: str | None = None
    size_code: str | None = None
    measurements_cm: dict[str, float] = field(default_factory=dict)
    fit_adjustments: dict[str, float] = field(default_factory=dict)
    components: list[dict[str, Any]] = field(default_factory=list)
    styling_ops: list[dict[str, Any]] = field(default_factory=list)
    seam_allowance_mm: float | None = None
    notches: list[dict[str, Any]] = field(default_factory=list)
    fabric: str | None = None
    run_drape: bool = False
    run_diagnostics: bool = False
    grade_sizes: list[str] = field(default_factory=list)
    export_formats: list[str] = field(default_factory=list)
    md_ops: list[dict[str, Any]] = field(default_factory=list)
    pack_uvs: bool = False
    export_3d_assets: list[dict[str, Any]] = field(default_factory=list)
    neckline_style: str | None = None
    undo_steps: int = 0
    redo_steps: int = 0
    raw_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignIntent:
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: copy.deepcopy(v) for k, v in data.items() if k in known}
        return cls(**filtered)


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CN_SIZE_RE = re.compile(r"(?<![A-Za-z0-9])(1[4-9]\d|20\d)[/\-](\d{2,3})([YABC])(?![A-Za-z0-9])", re.IGNORECASE)

# Ordered from most specific to most general so multi-word phrases win cleanly
_TEMPLATE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "jacket_and_shirt",
        (
            "jacket_and_shirt",
            "tailored_jacket_shirt",
            "jacket and shirt",
            "jacket over shirt",
            "blazer and shirt",
            "西装叠穿衬衫",
            "西装和衬衫",
            "西装配衬衫",
            "外套叠穿衬衫",
            "外套配衬衫",
            "两件套西装",
        ),
    ),
    (
        "tailored_jacket",
        (
            "tailored_jacket",
            "tailored jacket",
            "suit jacket",
            "blazer",
            "jacket",
            "overcoat",
            "西装外套",
            "西服外套",
            "小西装",
            "西装",
            "西服",
            "夹克",
            "外套",
            "大衣",
        ),
    ),
    (
        "a_line_dress",
        (
            "a_line_dress",
            "a-line dress",
            "a line dress",
            "evening dress",
            "dress",
            "gown",
            "a字连衣裙",
            "a字裙连衣裙",
            "连衣裙",
            "礼服裙",
            "长裙",
        ),
    ),
    (
        "pleated_skirt",
        (
            "pleated_skirt",
            "pleated skirt",
            "box-pleated skirt",
            "box pleated skirt",
            "skirt",
            "百褶裙",
            "褶皱裙",
            "工字褶裙",
            "半身裙",
            "半裙",
            "裙子",
            "短裙",
        ),
    ),
    (
        "trousers",
        (
            "trousers",
            "tailored trousers",
            "pants",
            "slacks",
            "jeans",
            "chinos",
            "高腰西裤",
            "西裤",
            "长裤",
            "阔腿裤",
            "直筒裤",
            "牛仔裤",
            "裤子",
        ),
    ),
    (
        "bodice_shirt",
        (
            "bodice_shirt",
            "bodice shirt",
            "tailored shirt",
            "dress shirt",
            "blouse",
            "shirt",
            "bodice",
            "白衬衫",
            "衬衫",
            "衬衣",
            "原型衣身",
            "衣身",
            "上衣",
        ),
    ),
)

_PROFILE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "knit_negative_ease",
        (
            "knit_negative_ease",
            "negative ease",
            "tight knit",
            "stretch knit",
            "compression",
            "针织负松量",
            "负松量",
            "紧身针织",
            "弹力针织",
        ),
    ),
    (
        "stylized_anime",
        (
            "stylized_anime",
            "anime",
            "stylized",
            "二次元",
            "动漫",
            "风格化",
            "卡通",
        ),
    ),
    (
        "mens",
        (
            "men's",
            "mens",
            "man's",
            "male",
            "gentleman",
            "男装",
            "男士",
            "男款",
            "男式",
        ),
    ),
    (
        "womens_bunka",
        (
            "womens_bunka",
            "women's",
            "womens",
            "woman's",
            "female",
            "ladies",
            "bunka",
            "女装",
            "女士",
            "女款",
            "女式",
            "文化式",
        ),
    ),
)

# Exact preset mapping ordered so specific compounds beat generic roots
_FABRIC_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cotton_twill", ("cotton_twill", "cotton twill", "chino", "khaki", "twill", "斜纹棉", "棉斜纹", "卡其布", "斜纹布")),
    ("cotton_poplin", ("cotton_poplin", "cotton poplin", "poplin", "cotton shirt", "cotton", "棉府绸", "府绸", "衬衫棉", "纯棉", "全棉", "棉布")),
    ("denim_12oz", ("denim_12oz", "12oz denim", "denim", "牛仔布", "牛仔", "丹宁")),
    ("wool_melton", ("wool_melton", "wool melton", "melton", "worsted wool", "wool", "羊毛呢", "麦尔登呢", "麦尔登", "大衣呢", "毛呢", "精纺羊毛", "羊毛", "呢料")),
    ("silk_chiffon", ("silk_chiffon", "silk chiffon", "chiffon", "georgette", "真丝雪纺", "雪纺", "乔其纱")),
    ("silk_satin", ("silk_satin", "silk satin", "satin", "silk", "真丝缎面", "真丝缎", "丝缎", "缎面", "丝绸", "真丝")),
    ("rib_knit", ("rib_knit", "rib knit", "ribbed knit", "ribbed", "罗纹针织", "罗纹布", "罗纹")),
    ("jersey_knit", ("jersey_knit", "jersey knit", "jersey", "t-shirt knit", "knit fabric", "针织汗布", "平纹针织", "汗布", "针织棉", "针织")),
    ("organza", ("organza", "欧根纱", "柯根纱", "硬纱")),
    ("interlining_canvas", ("interlining_canvas", "interlining canvas", "interlining", "fusible", "canvas", "粘合衬", "马尾衬", "胸衬", "衬布", "帆布")),
)

_SIZE_ORDER: tuple[str, ...] = ("XS", "S", "M", "L", "XL")


def _contains_token(text_lower: str, token: str) -> bool:
    if _CJK_RE.search(token):
        return token in text_lower
    # ASCII token: enforce word-ish boundaries so 'rib' doesn't match 'describe'
    pat = r"(?<![a-z0-9_])" + re.escape(token) + r"(?![a-z0-9_])"
    return re.search(pat, text_lower) is not None


def _detect_language(prompt: str) -> str:
    return "zh" if _CJK_RE.search(prompt) else "en"


def _parse_cn_number(raw: str) -> int:
    mapping = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    return mapping.get(raw, 1)


def _extract_undo_redo(prompt: str, lower: str) -> tuple[int, int]:
    undo_steps = 0
    redo_steps = 0

    # Chinese undo
    m = re.search(r"(?:撤销|撤回|回退|取消)(?:上)?\s*(\d+|[一二两三四五])\s*(?:步|次)?", prompt)
    if m:
        undo_steps = max(1, _parse_cn_number(m.group(1)))
    elif any(k in prompt for k in ("撤销上一步", "撤回上一步", "撤销", "撤回", "回退一步", "回到上一步")):
        undo_steps = 1

    # English undo
    m_en = re.search(r"\b(?:undo|revert|roll\s*back)(?:\s+last)?(?:\s+(\d+)\s*(?:steps?|turns?|actions?))?\b", lower)
    if m_en and undo_steps == 0:
        undo_steps = int(m_en.group(1)) if m_en.group(1) else 1

    # Chinese redo
    m_rz = re.search(r"(?:重做|恢复)(?:下)?\s*(\d+|[一二两三四五])\s*(?:步|次)?", prompt)
    if m_rz:
        redo_steps = max(1, _parse_cn_number(m_rz.group(1)))
    elif any(k in prompt for k in ("重做下一步", "重做", "恢复上一步")):
        redo_steps = 1

    # English redo
    m_re = re.search(r"\bredo(?:\s+(\d+)\s*(?:steps?|turns?|actions?))?\b", lower)
    if m_re and redo_steps == 0:
        redo_steps = int(m_re.group(1)) if m_re.group(1) else 1

    return undo_steps, redo_steps


def _extract_grade_sizes(prompt: str) -> list[str]:
    sizes: list[str] = []

    # Range patterns like XS-XL or S-L or S~L or XS到XL
    range_m = re.search(r"(?<![A-Za-z])(XS|S|M|L|XL)\s*(?:-|~|–|—|to|到|至)\s*(XS|S|M|L|XL)(?![A-Za-z])", prompt, re.IGNORECASE)
    if range_m:
        s0 = range_m.group(1).upper()
        s1 = range_m.group(2).upper()
        i0, i1 = _SIZE_ORDER.index(s0), _SIZE_ORDER.index(s1)
        if i0 <= i1:
            sizes = list(_SIZE_ORDER[i0 : i1 + 1])

    # Explicit list like S/M/L or XS, S, M, L, XL
    if not sizes:
        list_m = re.search(
            r"(?<![A-Za-z])((?:XS|XL|[SML])(?:\s*[/,、\s]\s*(?:XS|XL|[SML])){1,4})(?![A-Za-z])",
            prompt,
        )
        if list_m:
            tokens = [t.upper() for t in re.findall(r"XS|XL|[SML]", list_m.group(1))]
            dedup: list[str] = []
            for t in tokens:
                if t in SIZE_GRADE_SCALE and t not in dedup:
                    dedup.append(t)
            if len(dedup) >= 2:
                sizes = dedup

    # Semantic triggers without explicit list
    if not sizes:
        lower = prompt.lower()
        if any(k in prompt for k in ("全码", "五码", "放全码", "推全码")) or "all sizes" in lower:
            sizes = list(_SIZE_ORDER)
        elif any(k in prompt for k in ("三码", "推码", "放码")) or re.search(r"\bgrade\b", lower):
            sizes = ["S", "M", "L"]

    return sizes


def _extract_size_code(prompt: str, grade_sizes: list[str]) -> str | None:
    cn_m = _CN_SIZE_RE.search(prompt)
    if cn_m:
        return f"{cn_m.group(1)}/{cn_m.group(2)}{cn_m.group(3).upper()}"

    # Remove multi-size grading sequence before looking for a single alpha size
    scrubbed = re.sub(
        r"(?<![A-Za-z])(?:XS|XL|[SML])(?:\s*[/,、\-~–—]\s*(?:XS|XL|[SML])){1,4}(?![A-Za-z])",
        " ",
        prompt,
    )
    # Explicit alpha size: "size M", "尺码 L", "L码", "M号"
    m_en = re.search(r"\b(?:size|sz)\s*(XS|XL|[SML])\b", scrubbed, re.IGNORECASE)
    if m_en:
        return m_en.group(1).upper()
    m_zh = re.search(r"(?:尺码|码数|按|做)\s*(XS|XL|[SML])\s*[码号]?", scrubbed)
    if m_zh:
        return m_zh.group(1).upper()
    m_zh2 = re.search(r"(?<![A-Za-z])(XS|XL|[SML])\s*[码号]", scrubbed)
    if m_zh2:
        return m_zh2.group(1).upper()
    return None


def _extract_profile(lower: str, size_code: str | None) -> str | None:
    for profile_key, keywords in _PROFILE_PATTERNS:
        if any(_contains_token(lower, kw) for kw in keywords):
            return profile_key
    if size_code and size_code in CN_STANDARD_SIZE_PROFILES:
        return CN_STANDARD_SIZE_PROFILES[size_code]
    return None


def _extract_template(prompt: str, lower: str, context: dict[str, Any] | None) -> str | None:
    ctx_panels = [str(p).lower() for p in (context or {}).get("panel_ids", [])]
    has_existing_panels = len(ctx_panels) > 0
    explicit_create = bool(
        re.search(
            r"(?:做一件|做一条|做一套|新建|创建|打板|制版|起版|生成|草拟|draft|create|build|make\s+a|new\s+)",
            lower,
        )
    )

    matched: str | None = None
    for tmpl, keywords in _TEMPLATE_PATTERNS:
        if any(_contains_token(lower, kw) for kw in keywords):
            matched = tmpl
            break

    if matched is None:
        return None

    # If the user says "在裙子上加..." / "on the skirt" and the active project ALREADY has skirt panels,
    # treat as an in-place modification rather than recreating from scratch.
    in_place_phrase = bool(
        re.search(r"(?:在.{0,6}(?:上|里)|给.{0,6}(?:加|改|换)|on\s+the\s+|to\s+the\s+)", lower)
    )
    if in_place_phrase and not explicit_create and has_existing_panels:
        if matched == "pleated_skirt" and any("skirt" in p for p in ctx_panels):
            return None
        if matched == "trousers" and any("trouser" in p for p in ctx_panels):
            return None
        if matched == "tailored_jacket" and any("jacket" in p for p in ctx_panels):
            return None
        if matched == "bodice_shirt" and any(("bodice" in p or "shirt" in p) for p in ctx_panels):
            return None
        if matched == "a_line_dress" and any("bodice" in p for p in ctx_panels) and any("skirt" in p for p in ctx_panels):
            return None

    # Avoid false template trigger when prompt only mentions "前衣片"/"front bodice" as edit target
    if not explicit_create and has_existing_panels and matched == "bodice_shirt":
        if any(k in prompt for k in ("前衣片", "后衣片", "前片", "后片")) and not any(
            k in lower for k in ("衬衫", "衬衣", "shirt", "blouse", "bodice_shirt")
        ):
            return None

    return matched


def _extract_fabric(lower: str) -> str | None:
    presets = _available_fabric_presets()
    for preset, keywords in _FABRIC_PATTERNS:
        if preset not in presets:
            continue
        if any(_contains_token(lower, kw) for kw in keywords):
            return preset
    return None


def _unit_to_cm(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("mm", "毫米"):
        return round(val / 10.0, 3)
    if u in ("m", "米"):
        return round(val * 100.0, 3)
    return round(val, 3)


def _extract_measurements_and_fit(prompt: str, lower: str) -> tuple[dict[str, float], dict[str, float]]:
    measurements_cm: dict[str, float] = {}
    fit: dict[str, float] = {}

    neg_zh = r"(?:收紧|收窄|修窄|收小|缩小|减小|收|减短|缩短|剪短|裁短|改短|改小|减|-)"
    pos_zh = r"(?:放宽|放松|加宽|加大|改大|增加|加长|放长|拉长|改长|加|\+)"
    neg_en = r"(?:tighten|cinch|nip|take\s+in|narrow|reduce|decrease|shrink|shorten|crop|trim|-)"
    pos_en = r"(?:loosen|widen|expand|increase|let\s+out|lengthen|extend|elongate|add|\+)"
    unit_pat = r"(cm|厘米|公分|mm|毫米)"
    num_pat = r"(\d+(?:\.\d+)?)"

    region_specs: tuple[tuple[str, str, str, float], ...] = (
        ("waist_delta_cm", "waist", r"(?:腰围|腰部|腰身|腰|waistline|waist)", 45.0),
        ("bust_delta_cm", "bust", r"(?:胸围|胸部|胸|bust|chest)", 55.0),
        ("hip_delta_cm", "hip", r"(?:臀围|臀部|臀|hips?|seat)", 60.0),
        ("sleeve_delta_cm", "arm_length", r"(?:袖长|袖子|sleeve(?:\s+length)?)", 35.0),
        ("length_delta_cm", "length", r"(?:衣长|下摆|裙长|裤长|总长|长度|hem|body\s+length|skirt\s+length|trouser\s+length|length)", 30.0),
    )

    for fit_key, meas_key, region_re, abs_threshold_cm in region_specs:
        # 1. ZH: region + verb + value + unit (e.g. "腰围收紧 2cm", "胸围放宽3cm", "衣长加长 4cm")
        m1 = re.search(rf"{region_re}\s*({neg_zh}|{pos_zh})\s*(?:了)?\s*{num_pat}\s*{unit_pat}", lower)
        if m1:
            verb, raw_num, unit = m1.group(1), float(m1.group(2)), m1.group(3)
            delta = _unit_to_cm(raw_num, unit)
            if re.fullmatch(neg_zh, verb):
                delta = -abs(delta)
            else:
                delta = abs(delta)
            fit[fit_key] = delta
            continue

        # 2. ZH: verb + region + value + unit (e.g. "收腰 2cm", "放胸 3cm", "加长下摆 4cm")
        m2 = re.search(rf"({neg_zh}|{pos_zh})\s*{region_re}\s*(?:了)?\s*{num_pat}\s*{unit_pat}", lower)
        if m2:
            verb, raw_num, unit = m2.group(1), float(m2.group(2)), m2.group(3)
            delta = _unit_to_cm(raw_num, unit)
            fit[fit_key] = -abs(delta) if re.fullmatch(neg_zh, verb) else abs(delta)
            continue

        # 3. EN: verb + region + (by)? + value + unit (e.g. "lengthen hem by 4cm", "widen chest 3cm", "tighten waist 2 cm")
        m3 = re.search(
            rf"\b({neg_en}|{pos_en})\s+(?:the\s+)?{region_re}\s*(?:by\s+)?{num_pat}\s*{unit_pat}\b",
            lower,
        )
        if m3:
            verb, raw_num, unit = m3.group(1), float(m3.group(2)), m3.group(3)
            delta = _unit_to_cm(raw_num, unit)
            fit[fit_key] = -abs(delta) if re.fullmatch(neg_en, verb) else abs(delta)
            continue

        # 4. EN: region + (+/-)value + unit (e.g. "waist -2cm", "bust +3cm")
        m4 = re.search(rf"\b{region_re}\s*([+\-])\s*{num_pat}\s*{unit_pat}\b", lower)
        if m4:
            sign, raw_num, unit = m4.group(1), float(m4.group(2)), m4.group(3)
            delta = _unit_to_cm(raw_num, unit)
            fit[fit_key] = -abs(delta) if sign == "-" else abs(delta)
            continue

        # 5. Absolute measurement (e.g. "胸围 92cm", "bust 92cm", "waist 68 cm", "hip 96cm")
        m_abs = re.search(rf"{region_re}\s*[:：=为]?\s*{num_pat}\s*{unit_pat}", lower)
        if m_abs:
            val_cm = _unit_to_cm(float(m_abs.group(1)), m_abs.group(2))
            if val_cm >= abs_threshold_cm:
                measurements_cm[meas_key] = val_cm

    # Additional anthropometric fields (height, shoulder_width, neck, inseam)
    extra_meas: tuple[tuple[str, str, float], ...] = (
        ("height", r"(?:身高|stature|height)", 120.0),
        ("shoulder_width", r"(?:肩宽|shoulder(?:\s+width)?)", 25.0),
        ("neck", r"(?:领围|颈围|neck(?:\s+girth)?)", 25.0),
        ("inseam", r"(?:内长|裤内长|裆下长|inseam)", 45.0),
    )
    for meas_key, pat, thresh in extra_meas:
        m = re.search(rf"{pat}\s*[:：=为]?\s*{num_pat}\s*{unit_pat}", lower)
        if m:
            val_cm = _unit_to_cm(float(m.group(1)), m.group(2))
            if val_cm >= thresh:
                measurements_cm[meas_key] = val_cm

    # Bare qualitative fit phrasing when no explicit waist number was given
    if "waist_delta_cm" not in fit:
        if any(k in prompt for k in ("收腰", "修腰")) or re.search(r"\b(?:cinched\s+waist|fitted\s+waist)\b", lower):
            fit["waist_delta_cm"] = -2.0

    return measurements_cm, fit


def _extract_seam_allowance(prompt: str, lower: str) -> float | None:
    # ZH: "放 10mm 缝份", "10mm 缝份", "缝份 10mm", "1cm 缝份"
    m_zh1 = re.search(r"(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米)\s*(?:的)?\s*缝份", lower)
    m_zh2 = re.search(r"缝份\s*(?:放|加|设为|为|:|：)?\s*(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米)", lower)
    # EN: "add 12mm seam allowance", "seam allowance 12 mm", "1.2cm seam allowance"
    m_en1 = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm)\s+seam\s+allowance", lower)
    m_en2 = re.search(r"seam\s+allowance\s*(?:of\s*|to\s*|=\s*|:\s*)?(\d+(?:\.\d+)?)\s*(mm|cm)", lower)

    for m in (m_zh1, m_zh2, m_en1, m_en2):
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            return round(val * 10.0 if unit in ("cm", "厘米") else val, 2)
    return None


def _extract_components(prompt: str, lower: str, template: str | None) -> list[dict[str, Any]]:
    components: list[dict[str, Any]] = []

    # 1. Patch pocket
    if any(k in lower for k in ("贴袋", "胸袋", "口袋", "patch pocket", "chest pocket", "breast pocket", "pocket")):
        w_cm, h_cm = 11.0, 13.0
        dim_m = re.search(
            r"(\d+(?:\.\d+)?)\s*[×xX*]\s*(\d+(?:\.\d+)?)\s*(cm|厘米|mm|毫米)?",
            prompt,
        )
        if dim_m:
            w_raw, h_raw = float(dim_m.group(1)), float(dim_m.group(2))
            u = (dim_m.group(3) or "cm").lower()
            if u in ("mm", "毫米") or (w_raw > 40.0 and h_raw > 40.0):
                w_cm, h_cm = round(w_raw / 10.0, 2), round(h_raw / 10.0, 2)
            else:
                w_cm, h_cm = round(w_raw, 2), round(h_raw, 2)

        is_lower = any(k in lower for k in ("下摆", "腰下", "臀", "hip", "lower"))
        if any(k in lower for k in ("双胸", "两侧", "左右", "both sides", "both chests", "two pockets")):
            sides = ["left", "right"]
        elif any(k in lower for k in ("右胸", "右侧", "右边", "right chest", "right breast", "right")):
            sides = ["right"]
        elif any(k in lower for k in ("左胸", "左侧", "左边", "left chest", "left breast", "left")):
            sides = ["left"]
        else:
            sides = ["left"]

        for side in sides:
            landmark = f"{'hip' if is_lower else 'chest'}_{side}"
            components.append(
                {
                    "component": "patch_pocket",
                    "side": side,
                    "landmark": landmark,
                    "width_cm": w_cm,
                    "height_cm": h_cm,
                    "target_landmark": "bodice_front",
                }
            )

    # 2. Collar
    collar_map: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("sailor", ("水手领", "海军领", "sailor collar", "sailor")),
        ("hood", ("连帽", "兜帽", "风帽", "hoodie", "hood")),
        ("shawl", ("青果领", "披肩领", "丝瓜领", "shawl collar", "shawl")),
        ("lapel", ("翻领", "西装领", "驳领", "枪驳领", "平驳领", "领口翻领", "lapel collar", "notched collar", "lapel", "collar")),
    )
    # Exclude pure neckline-shape edits ("改成V领", "v-neck", "圆领", "scoop neck") from collar component creation
    is_neckline_shape_only = bool(
        re.search(r"(?:v领|v字领|圆领|方领|u领|船领|一字领|v[\-\s]?neck|scoop\s*neck|crew\s*neck|boat\s*neck)", lower)
        and not any(
            k in lower
            for k in ("翻领", "西装领", "驳领", "水手领", "海军领", "青果领", "披肩领", "兜帽", "连帽", "collar", "lapel", "hood")
        )
    )
    # Trigger collar if explicit add/style phrase is present (don't duplicate default collar on bare "tailored jacket")
    collar_requested = (not is_neckline_shape_only) and bool(
        re.search(
            r"(?:加|添|配|换|改|带|装|add|attach|draft|with).{0,10}(?:领|帽|collar|lapel|hood)",
            lower,
        )
        or any(k in lower for k in ("水手领", "海军领", "青果领", "披肩领", "兜帽", "连帽", "翻领", "sailor collar", "shawl collar", "lapel collar", "hood"))
    )
    if collar_requested:
        for style, kws in collar_map:
            if any(_contains_token(lower, kw) for kw in kws):
                components.append(
                    {
                        "component": "collar",
                        "style": style,
                        "target_landmark": "bodice_front",
                    }
                )
                break

    # 3. Sleeve (only when explicitly adding/drafting a sleeve, NOT when adjusting sleeve length)
    sleeve_style_map: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("raglan", ("插肩袖", "拉克伦袖", "raglan sleeve", "raglan")),
        ("kimono", ("和服袖", "连身袖", "蝙蝠袖", "kimono sleeve", "kimono")),
        ("two_piece", ("两片袖", "西装袖", "two-piece sleeve", "two piece sleeve", "two_piece")),
        ("set_in", ("装袖", "一片袖", "set-in sleeve", "set in sleeve", "set_in", "袖子", "sleeve", "sleeves")),
    )
    sleeve_add_requested = bool(
        re.search(r"(?:加|添|配|接|装|add|attach|draft)\s*(?:一对|两只|左右|左|右|a\s+|the\s+)?(?:两片袖|插肩袖|和服袖|装袖|一片袖|袖子|sleeves?)", lower)
        or any(k in lower for k in ("插肩袖", "拉克伦袖", "和服袖", "连身袖", "两片袖", "raglan", "kimono", "two-piece sleeve", "two piece sleeve", "set-in sleeve"))
    )
    if sleeve_add_requested:
        for style, kws in sleeve_style_map:
            if any(_contains_token(lower, kw) for kw in kws):
                if any(k in lower for k in ("右袖", "right sleeve")):
                    side = "right"
                elif any(k in lower for k in ("左袖", "left sleeve")):
                    side = "left"
                else:
                    side = "both"
                components.append(
                    {
                        "component": "sleeve",
                        "style": style,
                        "side": side,
                        "target_landmark": "armhole",
                    }
                )
                break

    # 4. Dart
    if any(k in lower for k in ("省道", "腰省", "胸省", "鱼眼省", "加省", "收省", "dart", "waist dart", "bust dart", "fisheye dart")):
        kind = "internal" if any(k in lower for k in ("鱼眼省", "内省", "内部省", "fisheye", "internal")) else "edge"
        edge_lm = "waist"
        if any(k in lower for k in ("胸省", "侧缝省", "bust dart", "side dart")):
            edge_lm = "side_right"
        components.append(
            {
                "component": "dart",
                "kind": kind,
                "edge_landmark": edge_lm,
                "width_cm": 2.4,
                "depth_cm": 9.0,
                "target_landmark": "bodice_front",
            }
        )

    # 5. Pleats
    pleat_type_map: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("inverted", ("反工字褶", "阴褶", "倒褶", "inverted pleat", "inverted")),
        ("box", ("工字褶", "箱褶", "箱形褶", "对褶", "box pleat", "box pleats")),
        ("accordion", ("风琴褶", "手风琴褶", "accordion pleat", "accordion")),
        ("sunburst", ("太阳褶", "放射褶", "阳光褶", "sunburst pleat", "sunburst")),
        ("knife", ("刀褶", "顺褶", "单向褶", "knife pleat", "knife pleats")),
    )
    pleat_count_m = re.search(
        r"(\d+|[一二两三四五六七八九十])\s*(?:个|条|道)?\s*(?:反工字褶|工字褶|箱褶|箱形褶|对褶|风琴褶|手风琴褶|太阳褶|放射褶|刀褶|顺褶|褶皱|褶|"
        r"(?:inverted|box|accordion|sunburst|knife)?\s*pleats?)",
        lower,
    )
    explicit_pleat_add = bool(
        pleat_count_m
        or re.search(r"(?:加|添|做|打|增加|add|insert|create).{0,8}(?:褶|pleat)", lower)
    )
    if explicit_pleat_add:
        p_type = "box"
        for pt, kws in pleat_type_map:
            if any(_contains_token(lower, kw) for kw in kws):
                p_type = pt
                break
        else:
            if "pleat" in lower or "褶" in prompt:
                p_type = "knife"
        count = _parse_cn_number(pleat_count_m.group(1)) if pleat_count_m else 4
        target_lm = "skirt" if (template in ("pleated_skirt", "a_line_dress") or any(k in lower for k in ("裙", "skirt"))) else "bodice_front"
        components.append(
            {
                "component": "pleats",
                "pleat_type": p_type,
                "pleat_count": max(1, count),
                "target_landmark": target_lm,
            }
        )

    return components


def _extract_styling_ops(prompt: str, lower: str) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []

    # 1. cut_and_sew / princess seam / yoke
    if any(k in lower for k in ("公主线", "破缝", "分割缝合", "切开缝合", "育克", "约克", "princess seam", "princess line", "cut and sew", "cut_and_sew", "yoke seam", "split panel")):
        style = "yoke" if any(k in lower for k in ("育克", "约克", "yoke", "horizontal", "横向")) else "princess"
        ops.append({"op": "cut_and_sew", "style": style, "target_landmark": "bodice_front"})

    # 2. symmetry
    if any(k in lower for k in ("对称克隆", "镜像对称", "左右对称", "对称联动", "对称复制", "symmetric clone", "mirror panel", "link symmetry", "symmetry")):
        mode = "clone" if any(k in lower for k in ("克隆", "复制", "clone", "mirror")) else "link"
        ops.append({"op": "symmetry", "mode": mode, "target_landmark": "bodice_front"})

    # 3. unfold
    if any(k in lower for k in ("对称展开", "半片展开", "展开衣片", "unfold", "open on fold")):
        ops.append({"op": "unfold", "fold_edge": "side_left", "target_landmark": "bodice_front"})

    # 4. slash_and_spread
    if any(k in lower for k in ("剪开扩摆", "剪开展开", "剪开省展开", "slash and spread", "slash_and_spread", "flare hem")):
        deg_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", lower)
        deg = float(deg_m.group(1)) if deg_m else 15.0
        ops.append(
            {
                "op": "slash_and_spread",
                "edge_landmark": "hem",
                "amount_deg": deg,
                "target_landmark": "skirt" if any(k in lower for k in ("裙", "skirt")) else "bodice_front",
            }
        )

    # 5. walk_edges
    if any(
        k in lower
        for k in (
            "滚边验长",
            "滚边",
            "验边",
            "验长",
            "拼缝验长",
            "对边验长",
            "walk pattern",
            "walk edges",
            "walk_edges",
            "walk edge",
            "walk seam",
            "true edge",
            "true edges",
        )
    ):
        edge_lm: str | None = None
        if any(k in lower for k in ("领口", "领", "neckline", "collar")):
            edge_lm = "neckline"
        elif any(k in lower for k in ("袖窿", "袖笼", "armhole")):
            edge_lm = "armhole"
        elif any(k in lower for k in ("肩缝", "肩", "shoulder")):
            edge_lm = "shoulder"
        elif any(k in lower for k in ("侧缝", "side")):
            edge_lm = "side"
        elif any(k in lower for k in ("腰", "waist")):
            edge_lm = "waist"
        true_mobile = any(k in lower for k in ("修顺", "修齐", "修正", "对齐长度", "true edge", "true edges", "true mobile"))
        ops.append({"op": "walk_edges", "edge_landmark": edge_lm, "true_mobile": true_mobile})

    return ops


def _extract_notches(prompt: str, lower: str) -> list[dict[str, Any]]:
    notches: list[dict[str, Any]] = []
    if not any(k in lower for k in ("剪口", "对位口", "刀口", "缺口", "notch", "notches")):
        return notches

    shape = "slit"
    if any(k in lower for k in ("v型", "v-notch", "v notch")):
        shape = "v_notch"
    elif any(k in lower for k in ("t型", "t-notch", "t notch")):
        shape = "t_notch"
    elif any(k in lower for k in ("方口", "castle")):
        shape = "castle"

    edge_lm = "side_right"
    if any(k in lower for k in ("腰", "waist")):
        edge_lm = "waist"
    elif any(k in lower for k in ("领口", "领", "neckline")):
        edge_lm = "neckline"
    elif any(k in lower for k in ("袖窿", "armhole")):
        edge_lm = "armhole_left"
    elif any(k in lower for k in ("肩", "shoulder")):
        edge_lm = "shoulder_left"
    elif any(k in lower for k in ("下摆", "hem")):
        edge_lm = "hem"

    notches.append(
        {
            "target_landmark": "bodice_front",
            "edge_landmark": edge_lm,
            "t": 0.5,
            "shape": shape,
            "depth_mm": 4.0,
        }
    )
    return notches


def _extract_target_panel_landmark(text: str, default: str = "bodice_front") -> str:
    """Resolve a bilingual panel reference snippet into a canonical landmark or explicit panel ID."""
    lower = text.lower()
    explicit_m = re.search(
        r"\b((?:bodice|jacket|shirt|skirt|trouser|sleeve|collar)[a-z0-9_]*|(?:front|back)_(?:bodice|jacket|shirt|skirt|panel))\b",
        lower,
    )
    if explicit_m:
        tok = explicit_m.group(1)
        if tok == "front_bodice":
            return "bodice_front"
        if tok == "back_bodice":
            return "bodice_back"
        return tok
    if any(k in lower for k in ("全部裁片", "所有裁片", "全片", "all panels", "every panel")):
        return "*"
    if any(k in lower for k in ("领子", "领片", "翻领", "collar", "lapel")):
        return "collar"
    if any(k in lower for k in ("袖子", "袖片", "左袖", "右袖", "sleeve")):
        return "sleeve"
    if any(k in lower for k in ("后衣片", "后片", "后背", "back panel", "back bodice", "back")):
        return "bodice_back"
    if any(k in lower for k in ("前衣片", "前片", "前胸", "前身", "front panel", "front bodice", "front")):
        return "bodice_front"
    if any(k in lower for k in ("裙片", "半裙", "裙子", "裙摆", "skirt")):
        return "skirt"
    if any(k in lower for k in ("裤片", "裤腿", "裤子", "trouser", "pant")):
        return "trouser"
    return default


def _extract_edge_landmark_from_text(text: str, default: str = "side_right") -> str:
    lower = text.lower()
    if any(k in lower for k in ("领口", "领边", "neckline")):
        return "neckline"
    if any(k in lower for k in ("袖窿", "袖笼", "armhole")):
        return "armhole"
    if any(k in lower for k in ("肩缝", "肩线", "肩部", "肩", "shoulder")):
        return "shoulder"
    if any(k in lower for k in ("侧缝", "侧边", "side seam", "side")):
        return "side"
    if any(k in lower for k in ("下摆", "底边", "hem")):
        return "hem"
    if any(k in lower for k in ("腰线", "腰头", "腰部", "waist")):
        return "waist"
    return default


def _extract_neckline_style(prompt: str, lower: str) -> str | None:
    if re.search(r"(?:v领|v字领|v[\-\s]?neck)", lower):
        return "v_neck"
    if re.search(r"(?:大圆领|u领|u字领|scoop\s*neck)", lower):
        return "scoop"
    if re.search(r"(?:圆领|crew\s*neck)", lower):
        return "crew"
    return None


def _extract_md_ops(prompt: str, lower: str) -> list[dict[str, Any]]:
    """Extract Marvelous Designer core physics states, hardware, surface details, and sewing ops."""
    ops: list[dict[str, Any]] = []
    default_panel = _extract_target_panel_landmark(prompt, default="bodice_front")

    # 1. Panel physics states: unfreeze / freeze / unstrengthen / strengthen / solidify / press / deactivate / activate / shrinkage / thickness
    if any(k in lower for k in ("解冻", "取消冻结")) or re.search(r"\bunfreeze\b", lower):
        ops.append({"op": "panel_sim_state", "action": "unfreeze", "target_landmark": default_panel})
    elif "冻结" in prompt or re.search(r"\bfreeze\b", lower):
        ops.append({"op": "panel_sim_state", "action": "freeze", "target_landmark": default_panel})

    if any(k in lower for k in ("取消硬化", "解除硬化")) or re.search(r"\bunstrengthen\b", lower):
        ops.append({"op": "panel_sim_state", "action": "unstrengthen", "target_landmark": default_panel})
    elif any(k in prompt for k in ("硬化", "加硬")) or re.search(r"\bstrengthen\b", lower):
        scale_m = re.search(r"(?:strengthen|硬化|加硬)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:倍|x)?", lower)
        op_item: dict[str, Any] = {"op": "panel_sim_state", "action": "strengthen", "target_landmark": default_panel}
        if scale_m:
            val = float(scale_m.group(1))
            if 1.0 <= val <= 50.0:
                op_item["strengthen_scale"] = val
        ops.append(op_item)

    if any(k in prompt for k in ("固化", "定型")) or re.search(r"\bsolidify\b", lower):
        ops.append({"op": "panel_sim_state", "action": "solidify", "target_landmark": default_panel})

    if any(k in prompt for k in ("熨烫", "烫平", "压烫")) or re.search(r"\b(?:press\s+seam|press\s+panel|press\s+hem|iron|press)\b", lower):
        # Avoid false trigger on "compress" or "express" because \bpress\b is word-bounded
        deg_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", lower)
        press_op: dict[str, Any] = {
            "op": "panel_sim_state",
            "action": "press",
            "target_landmark": default_panel,
            "edge_landmark": _extract_edge_landmark_from_text(prompt, default="side"),
        }
        if deg_m:
            press_op["fold_angle_deg"] = float(deg_m.group(1))
        ops.append(press_op)

    if any(k in prompt for k in ("停用", "禁用", "关闭裁片")) or re.search(r"\bdeactivate\b", lower):
        ops.append({"op": "panel_sim_state", "action": "deactivate", "target_landmark": default_panel})
    elif any(k in prompt for k in ("启用裁片", "重新激活", "激活裁片")) or re.search(r"\b(?:reactivate|activate)\b", lower):
        ops.append({"op": "panel_sim_state", "action": "activate", "target_landmark": default_panel})

    # Shrinkage (warp / weft) — skip if pure steam zone unless explicit warp/weft shrinkage mentioned
    has_steam = any(k in prompt for k in ("蒸汽", "局部蒸汽")) or re.search(r"\bsteam(?:\s+zone)?\b", lower) is not None
    has_shrink_kw = any(k in prompt for k in ("缩水", "经向缩", "纬向缩")) or re.search(r"\bshrinkage\b", lower) is not None
    if has_shrink_kw and (not has_steam or any(k in lower for k in ("经向", "纬向", "warp", "weft"))):
        warp_val: float | None = None
        weft_val: float | None = None

        m_warp_pct = re.search(r"(?:经向|warp)[^0-9]{0,8}(\d+(?:\.\d+)?)\s*%", lower)
        m_weft_pct = re.search(r"(?:纬向|weft)[^0-9]{0,8}(\d+(?:\.\d+)?)\s*%", lower)
        m_warp_ratio = re.search(r"(?:经向|warp)[^0-9]{0,8}(0\.\d+|1\.\d+)", lower)
        m_weft_ratio = re.search(r"(?:纬向|weft)[^0-9]{0,8}(0\.\d+|1\.\d+)", lower)

        if m_warp_pct:
            warp_val = round(max(0.5, min(1.5, 1.0 - float(m_warp_pct.group(1)) / 100.0)), 4)
        elif m_warp_ratio:
            warp_val = float(m_warp_ratio.group(1))

        if m_weft_pct:
            weft_val = round(max(0.5, min(1.5, 1.0 - float(m_weft_pct.group(1)) / 100.0)), 4)
        elif m_weft_ratio:
            weft_val = float(m_weft_ratio.group(1))

        if warp_val is None and weft_val is None:
            m_any_pct = re.search(r"(?:缩水|收缩|shrinkage)[^0-9]{0,8}(\d+(?:\.\d+)?)\s*%", lower)
            m_any_ratio = re.search(r"(?:缩水|收缩|shrinkage)[^0-9]{0,8}(0\.\d+|1\.\d+)", lower)
            if m_any_pct:
                v = round(max(0.5, min(1.5, 1.0 - float(m_any_pct.group(1)) / 100.0)), 4)
                warp_val = weft_val = v
            elif m_any_ratio:
                v = float(m_any_ratio.group(1))
                warp_val = weft_val = v
            else:
                warp_val = weft_val = 0.92

        ops.append(
            {
                "op": "panel_sim_state",
                "action": "shrinkage",
                "target_landmark": "*" if default_panel == "bodice_front" and "前" not in prompt and "front" not in lower else default_panel,
                "shrinkage_warp": warp_val if warp_val is not None else 1.0,
                "shrinkage_weft": weft_val if weft_val is not None else 1.0,
            }
        )

    m_thick = re.search(r"(?:厚度|thickness)[^0-9]{0,10}(\d+(?:\.\d+)?)\s*(mm|毫米)?", lower)
    if m_thick and not any(k in lower for k in ("厚obj", "带厚度obj", "thick obj", "obj_thick")):
        ops.append(
            {
                "op": "panel_sim_state",
                "action": "thickness",
                "target_landmark": default_panel,
                "thickness_mm": max(0.1, min(20.0, float(m_thick.group(1)))),
            }
        )

    # 2. Pin
    if any(k in prompt for k in ("大头针", "别针", "钉住", "固定肩点", "固定领口", "固定下摆")) or re.search(
        r"\b(?:add\s+pin|pin\s+(?:the\s+)?(?:shoulder|neck|waist|hem|front|back|panel|collar|sleeve)|pin)\b",
        lower,
    ):
        uv = [0.5, 0.85]
        group = "default"
        if any(k in lower for k in ("肩点", "肩部", "肩", "shoulder")):
            uv = [0.22, 0.94]
            group = "shoulder"
        elif any(k in lower for k in ("领口", "neckline")):
            uv = [0.5, 0.92]
            group = "neckline"
        elif any(k in lower for k in ("腰", "waist")):
            uv = [0.5, 0.12]
            group = "waist"
        elif any(k in lower for k in ("下摆", "hem")):
            uv = [0.5, 0.06]
            group = "hem"
        ops.append(
            {
                "op": "pin",
                "action": "clear" if any(k in lower for k in ("清除大头针", "取消固定", "clear pins", "remove pins")) else "add",
                "target_landmark": default_panel,
                "uv": uv,
                "group": group,
            }
        )

    # 3. Tack
    if any(k in prompt for k in ("假缝", "点缝")) or re.search(r"\b(?:add\s+tack|tack)\b", lower):
        kind = "panel_to_avatar" if any(k in lower for k in ("人台", "身体", "avatar", "body")) else "panel_to_panel"
        ops.append(
            {
                "op": "tack",
                "action": "clear" if any(k in lower for k in ("清除假缝", "clear tacks")) else "add",
                "kind": kind,
                "target_landmark": default_panel,
            }
        )

    # 4. Zipper
    if any(k in prompt for k in ("拉链", "拉锁")) or re.search(r"\bzipper\b", lower):
        open_ratio = 0.0
        m_pct = re.search(r"(?:拉开|打开|开|open(?:ed)?(?:\s+by|\s+ratio)?)\s*[:：=]?\s*(\d+(?:\.\d+)?)\s*%", lower)
        m_dec = re.search(r"(?:open_ratio|open\s+ratio|拉开比例)\s*[:：=]?\s*(0(?:\.\d+)?|1(?:\.0+)?)", lower)
        if m_pct:
            open_ratio = round(max(0.0, min(1.0, float(m_pct.group(1)) / 100.0)), 4)
        elif m_dec:
            open_ratio = round(max(0.0, min(1.0, float(m_dec.group(1)))), 4)
        elif any(k in lower for k in ("拉开一半", "开一半", "半开", "half open", "halfway")):
            open_ratio = 0.5
        elif any(k in lower for k in ("全开", "完全拉开", "fully open")):
            open_ratio = 1.0
        elif any(k in lower for k in ("拉合", "闭合", "拉上", "closed", "zip up")):
            open_ratio = 0.0

        location = "center_front"
        if any(k in lower for k in ("后中", "后背", "center back", "back zipper")):
            location = "center_back"
        elif any(k in lower for k in ("侧缝", "侧边", "side zipper", "side seam")):
            location = "side"

        ops.append(
            {
                "op": "zipper",
                "action": "add",
                "location": location,
                "open_ratio": open_ratio,
                "target_landmark": "bodice_back" if location == "center_back" else default_panel,
            }
        )

    # 5. Internal fold / crease angle
    if any(k in prompt for k in ("折角", "折叠角", "内折角", "折痕角")) or re.search(
        r"\b(?:fold[\s_]+angle|internal[\s_]+fold)\b",
        lower,
    ):
        deg_m = re.search(r"(?:折角|折叠角|内折角|折痕角|fold[\s_]+angle|internal[\s_]+fold)[^0-9]{0,8}(\d+(?:\.\d+)?)\s*(?:度|deg|°)?", lower)
        if not deg_m:
            deg_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", lower)
        angle = float(deg_m.group(1)) if deg_m else 150.0
        ops.append(
            {
                "op": "internal_fold",
                "target_landmark": default_panel,
                "fold_angle_deg": max(0.0, min(360.0, angle)),
                "fold_strength": 25.0,
            }
        )

    # 6. Steam zone
    if has_steam:
        shrink = 0.90
        m_sp = re.search(r"(\d+(?:\.\d+)?)\s*%", lower)
        m_sr = re.search(r"(?:shrinkage|收缩)[^0-9]{0,6}(0\.\d+|1\.\d+)", lower)
        if m_sp:
            shrink = round(max(0.5, min(1.5, 1.0 - float(m_sp.group(1)) / 100.0)), 4)
        elif m_sr:
            shrink = float(m_sr.group(1))
        ops.append(
            {
                "op": "steam_zone",
                "action": "add",
                "target_landmark": default_panel,
                "center_uv": [0.5, 0.5],
                "radius_mm": 60.0,
                "shrinkage": shrink,
            }
        )

    # 7. Seam tape / stay tape
    if any(k in prompt for k in ("贴条", "防拉伸贴条", "止口条", "衬条")) or re.search(r"\b(?:seam[\s_]+tape|stay[\s_]+tape)\b", lower):
        ops.append(
            {
                "op": "seam_tape",
                "action": "add",
                "target_landmark": default_panel,
                "edge_landmark": _extract_edge_landmark_from_text(prompt, default="shoulder"),
                "stretch_scale": 0.98,
                "width_mm": 10.0,
            }
        )

    # 8. Topstitch
    if any(k in prompt for k in ("明线", "压线", "双针明线", "单针明线")) or re.search(r"\b(?:double\s+)?topstitch(?:ing)?\b", lower):
        rows = 2 if any(k in lower for k in ("双针", "双道", "double", "2 rows", "two rows")) else 1
        ops.append(
            {
                "op": "topstitch",
                "action": "add",
                "target_landmark": default_panel,
                "edge_landmark": _extract_edge_landmark_from_text(prompt, default="hem"),
                "rows": rows,
                "offset_mm": 3.0,
            }
        )

    # 9. Puckering
    if any(k in prompt for k in ("抽皱", "缝线抽皱", "起皱")) or re.search(r"\bpucker(?:ing)?\b", lower):
        ops.append(
            {
                "op": "puckering",
                "action": "add",
                "amplitude_mm": 2.5,
                "wavelength_mm": 18.0,
                "width_mm": 12.0,
            }
        )

    # 10. Layer clone
    if any(k in prompt for k in ("复制内衬", "克隆内衬", "层复制", "内衬层", "里布层")) or re.search(
        r"\b(?:layer[\s_]+clone|clone\s+(?:under|over))\b",
        lower,
    ):
        direction = "over" if any(k in lower for k in ("外层", "上层", "over")) else "under"
        ops.append(
            {
                "op": "layer_clone",
                "target_landmark": default_panel,
                "direction": direction,
                "sew_perimeter": True,
            }
        )

    # 11. Auto sew / check sewing length
    if any(k in prompt for k in ("自动缝合", "一键缝合", "检查缝线长度", "缝线长度检查")) or re.search(
        r"\b(?:auto[\s_]+sew|check\s+sewing)\b",
        lower,
    ):
        ops.append(
            {
                "op": "auto_sew",
                "length_tol_pct": 12.0,
                "replace_existing": False,
            }
        )

    return ops


def _extract_pack_uvs(prompt: str, lower: str) -> bool:
    return bool(
        any(k in lower for k in ("打包uv", "排布uv", "uv打包", "uv排版", "uv展开打包"))
        or re.search(r"\b(?:pack[\s_]+uvs?|uv[\s_]+pack(?:ing)?|uv\s+layout)\b", lower)
    )


def _extract_3d_asset_exports(prompt: str, lower: str) -> list[dict[str, Any]]:
    exports: list[dict[str, Any]] = []
    if re.search(r"\b(?:usda|openusd|usd)\b", lower) or "openusd" in lower:
        exports.append({"format": "usda"})
    if any(k in lower for k in ("带厚度obj", "厚obj", "厚度obj", "obj_thick")) or re.search(r"\bthick\s+obj\b", lower):
        exports.append({"format": "obj_thick"})
    if any(k in lower for k in ("薄obj", "单面obj", "obj_thin")) or re.search(r"\bthin\s+obj\b", lower):
        exports.append({"format": "obj_thin"})
    if any(k in lower for k in ("uv图", "uv_svg", "uv布局图")) or re.search(r"\buv[\s_]+svg\b", lower):
        exports.append({"format": "uv_svg"})
    return exports


def _extract_export_formats(prompt: str, lower: str, has_3d_asset_exports: bool = False) -> list[str]:
    formats: list[str] = []
    fmt_map: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("dxf", ("dxf", "aama", "astm")),
        ("rul", ("rul", "放码表", "推码表")),
        ("obj", ("obj", "3d模型", "三维模型")),
        ("mrproj", ("mrproj", "工程文件", "项目文件")),
        ("spec_json", ("spec_json", "spec json", "工艺单", "规格表")),
    )
    for fmt, kws in fmt_map:
        if fmt == "obj" and has_3d_asset_exports and any(
            k in lower for k in ("带厚度obj", "厚obj", "厚度obj", "thick obj", "obj_thick", "薄obj", "单面obj", "thin obj", "obj_thin")
        ):
            continue
        if any(_contains_token(lower, kw) for kw in kws):
            formats.append(fmt)

    if (
        not formats
        and not has_3d_asset_exports
        and (any(k in prompt for k in ("导出", "输出交付", "交付文件")) or re.search(r"\bexport\b", lower))
    ):
        formats = ["dxf", "rul"]
    return formats


def parse_nl_prompt(
    prompt: str,
    context: dict[str, Any] | None = None,
    llm_parser: Callable[[str, dict[str, Any] | None], DesignIntent | dict[str, Any]] | None = None,
) -> DesignIntent:
    """Parse a Chinese or English natural-language pattern-drafting prompt into a `DesignIntent`.

    If `llm_parser` is supplied, delegates parsing to it and normalizes the returned dict/DesignIntent;
    otherwise runs the deterministic bilingual tailoring NLP parser.
    """
    raw = str(prompt or "").strip()
    if llm_parser is not None:
        parsed = llm_parser(raw, context)
        if isinstance(parsed, DesignIntent):
            if not parsed.raw_prompt:
                parsed.raw_prompt = raw
            return parsed
        if isinstance(parsed, dict):
            intent = DesignIntent.from_dict(parsed)
            if not intent.raw_prompt:
                intent.raw_prompt = raw
            return intent
        raise TypeError(f"llm_parser must return DesignIntent or dict, got {type(parsed).__name__}")

    lang = _detect_language(raw)
    lower = raw.lower()

    undo_steps, redo_steps = _extract_undo_redo(raw, lower)
    if (undo_steps > 0 or redo_steps > 0) and len(raw) <= 24:
        return DesignIntent(
            language=lang,
            undo_steps=undo_steps,
            redo_steps=redo_steps,
            raw_prompt=raw,
        )

    grade_sizes = _extract_grade_sizes(raw)
    size_code = _extract_size_code(raw, grade_sizes)
    profile = _extract_profile(lower, size_code)
    template = _extract_template(raw, lower, context)
    fabric = _extract_fabric(lower)
    measurements_cm, fit_adjustments = _extract_measurements_and_fit(raw, lower)
    seam_allowance_mm = _extract_seam_allowance(raw, lower)
    components = _extract_components(raw, lower, template)
    styling_ops = _extract_styling_ops(raw, lower)
    notches = _extract_notches(raw, lower)
    md_ops = _extract_md_ops(raw, lower)
    pack_uvs = _extract_pack_uvs(raw, lower)
    export_3d_assets = _extract_3d_asset_exports(raw, lower)
    neckline_style = _extract_neckline_style(raw, lower)
    export_formats = _extract_export_formats(raw, lower, has_3d_asset_exports=bool(export_3d_assets))

    run_drape = bool(
        any(k in lower for k in ("3d 试穿", "3d试穿", "三维试穿", "试穿", "垂坠模拟", "模拟垂坠", "物理模拟", "布料模拟"))
        or re.search(r"\b(?:drape|simulate|try[\s\-]?on|3d\s+fit)\b", lower)
    )
    run_diagnostics = bool(
        any(k in lower for k in ("合体诊断", "合体检查", "诊断", "穿模检查", "应变检查", "可穿性"))
        or re.search(r"\b(?:diagnostics?|fit\s+check|fit\s+inspect(?:ion)?|inspect\s+fit|wearability|mesh\s+quality)\b", lower)
    )

    # Validate enums defensively
    if template is not None and template not in OUTFIT_TEMPLATES:
        template = None
    if profile is not None and profile not in DRAFTING_PROFILES:
        profile = None
    if fabric is not None and fabric not in _available_fabric_presets():
        fabric = None

    return DesignIntent(
        language=lang,
        template=template,
        profile=profile,
        size_code=size_code,
        measurements_cm=measurements_cm,
        fit_adjustments=fit_adjustments,
        components=components,
        styling_ops=styling_ops,
        seam_allowance_mm=seam_allowance_mm,
        notches=notches,
        fabric=fabric,
        run_drape=run_drape,
        run_diagnostics=run_diagnostics,
        grade_sizes=grade_sizes,
        export_formats=export_formats,
        md_ops=md_ops,
        pack_uvs=pack_uvs,
        export_3d_assets=export_3d_assets,
        neckline_style=neckline_style,
        undo_steps=undo_steps,
        redo_steps=redo_steps,
        raw_prompt=raw,
    )


__all__ = [
    "CANONICAL_FABRIC_PRESETS",
    "DesignIntent",
    "parse_nl_prompt",
]
