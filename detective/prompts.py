from detective.zoom_env import ZoomBox

SYSTEM_PROMPT = (
    "You are an expert GeoGuessr NMPZ Detective. Analyze road markings, signage, "
    "license plates, poles, bollards, architecture, vegetation, and sun angle. "
    "Be concise and output ONLY the requested XML tags with no extra prose: "
    "<clues>1 short sentence of key visual clues</clues> and "
    '<guess>{"country": "ISO2", "lat": 0.0, "lon": 0.0}</guess>.'
)

RERANK_SYSTEM_PROMPT = (
    "You are an expert GeoGuessr NMPZ Detective. Given a street-view image and 5 candidate "
    "locations from a retrieval model, inspect road markings, signage, license plates, poles, "
    "bollards, architecture, vegetation, and sun angle to select the single best candidate (1-5). "
    "Be concise and output ONLY the requested XML tags with no extra prose."
)


def build_rerank_turn1_messages(top5: list[dict], allow_zoom: bool = True) -> list[dict]:
    """Build Turn-1 messages for Top-5 constrained reranking (+ optional zoom)."""
    cand_block = format_candidates_block(top5)
    if allow_zoom:
        instruction = (
            "Inspect this street-view overview and the 5 candidate locations below.\n"
            f"{cand_block}\n"
            "If you need a closer look at signs, plates, poles, or road text, reply ONLY with:\n"
            "<zoom>[x1, y1, x2, y2]</zoom> (normalized 0-1000 coordinates).\n"
            "Otherwise, reply ONLY with:\n"
            "<clues>1 short sentence of key visual clues</clues>\n"
            "<pick>k</pick> where k is an integer from 1 to 5."
        )
    else:
        instruction = (
            "Inspect this street-view image and the 5 candidate locations below.\n"
            f"{cand_block}\n"
            "Reply ONLY with:\n"
            "<clues>1 short sentence of key visual clues</clues>\n"
            "<pick>k</pick> where k is an integer from 1 to 5."
        )
    return [
        {"role": "system", "content": RERANK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": instruction},
            ],
        },
    ]


def build_rerank_turn2_messages(
    turn1_messages: list[dict],
    turn1_reply: str,
    box: ZoomBox,
) -> list[dict]:
    """Build Turn-2 messages appending the high-resolution zoom crop for Top-5 reranking."""
    return [
        *turn1_messages,
        {"role": "assistant", "content": turn1_reply},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        f"Here is the high-resolution crop for [{box.x1}, {box.y1}, {box.x2}, {box.y2}]. "
                        "Now select the single best candidate (1-5). Reply ONLY with:\n"
                        "<clues>1 short sentence of key visual clues</clues>\n"
                        "<pick>k</pick> where k is an integer from 1 to 5."
                    ),
                },
            ],
        },
    ]


def format_candidates_block(top5: list[dict]) -> str:
    """Format Stage 1 Instinct top-5 candidates into concise ranked lines."""
    lines = []
    for i, cand in enumerate(top5[:5], start=1):
        region = cand.get("region") or "unknown"
        conf = float(cand.get("confidence", 0.0)) * 100.0
        lines.append(
            f"#{i} {cand['country_iso2']} ({region}): "
            f"({float(cand['lat']):.2f}, {float(cand['lon']):.2f}) — {conf:.1f}%"
        )
    return "\n".join(lines)


def build_turn1_messages(top5: list[dict] | None = None, allow_zoom: bool = True) -> list[dict]:
    """Build Qwen-VL Turn 1 chat messages with optional Instinct candidates and zoom option."""
    parts: list[str] = []
    if top5:
        parts.append("Stage 1 Instinct top-5 candidates:\n" + format_candidates_block(top5))
    if allow_zoom:
        parts.append(
            "Stage 1 Instinct is uncertain between these candidates. First look for small text, "
            "road signs, license plates, poles, or bollards; if zooming in helps decide, reply ONLY with "
            "<zoom>[x1, y1, x2, y2]</zoom> using [0, 1000] normalized coordinates (0.25% to 40% area, "
            "e.g. <zoom>[400, 350, 700, 600]</zoom>). Otherwise keep #1 unless visual evidence clearly "
            "favors another candidate, and reply with <clues>1 short sentence</clues> and "
            '<guess>{"country": "ISO2", "lat": 0.0, "lon": 0.0}</guess>.'
        )
    else:
        parts.append(
            "Geolocate this photo. Reply with <clues>...</clues> and "
            '<guess>{"country": "ISO2", "lat": 0.0, "lon": 0.0}</guess>.'
        )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "\n\n".join(parts)}]},
    ]


def build_turn2_messages(turn1_messages: list[dict], turn1_reply: str, box: ZoomBox) -> list[dict]:
    """Append Turn 1 reply and native-resolution crop prompt for Turn 2."""
    prompt = (
        f"Native-resolution crop for [{int(round(box.x1))}, {int(round(box.y1))}, "
        f"{int(round(box.x2))}, {int(round(box.y2))}]. "
        "Using this crop and the overview, keep #1 unless the crop clearly favors another candidate, "
        "and reply with <clues>1 short sentence</clues> and "
        '<guess>{"country": "ISO2", "lat": 0.0, "lon": 0.0}</guess>.'
    )
    return [
        *turn1_messages,
        {"role": "assistant", "content": [{"type": "text", "text": turn1_reply}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]
