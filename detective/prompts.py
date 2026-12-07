from detective.zoom_env import ZoomBox

SYSTEM_PROMPT = (
    "You are an expert GeoGuessr NMPZ Detective. Analyze road markings, signage, "
    "license plates, poles, bollards, architecture, vegetation, and sun angle. "
    "Be concise and output ONLY the requested XML tags with no extra prose: "
    "<clues>1 short sentence of key visual clues</clues> and "
    '<guess>{"country": "ISO2", "lat": 0.0, "lon": 0.0}</guess>.'
)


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
