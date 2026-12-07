import numpy as np
from PIL import Image

from common.geo import geoguessr_score, haversine_km, normalize_country_iso2
from detective.prompts import (
    build_rerank_turn1_messages,
    build_rerank_turn2_messages,
    build_turn1_messages,
    build_turn2_messages,
)
from detective.zoom_env import crop_native_resolution, parse_zoom_tag, resize_turn1_view, validate_zoom_box


def run_two_turn_rollout(
    image: Image.Image,
    top5: list[dict] | None,
    generate_fn,
    allow_zoom: bool = True,
    rerank: bool = False,
) -> dict:
    """Run Turn 1 overview + optional native-resolution `<zoom>` Turn 2 rollout."""
    t1_img = resize_turn1_view(image)
    use_rerank = bool(rerank and top5 is not None)
    t1_msgs = (
        build_rerank_turn1_messages(top5=top5, allow_zoom=allow_zoom)
        if use_rerank
        else build_turn1_messages(top5=top5, allow_zoom=allow_zoom)
    )
    t1_reply = str(generate_fn(t1_msgs, [t1_img]))

    if allow_zoom:
        box, zoom_err = parse_zoom_tag(t1_reply)
        if box is not None:
            zoom_valid, _ = validate_zoom_box(box)
            box_list = [box.x1, box.y1, box.x2, box.y2]
            if zoom_valid:
                crop_img = crop_native_resolution(image, box)
                t2_msgs = (
                    build_rerank_turn2_messages(t1_msgs, t1_reply, box)
                    if use_rerank
                    else build_turn2_messages(t1_msgs, t1_reply, box)
                )
                t2_reply = str(generate_fn(t2_msgs, [t1_img, crop_img]))
                return {
                    "turn1": t1_reply,
                    "turn2": t2_reply,
                    "used_zoom": True,
                    "zoom_valid": True,
                    "zoom_box": box_list,
                    "zoom_box_obj": box,
                    "final_text": t2_reply,
                    "final_messages": t2_msgs,
                    "final_images": [t1_img, crop_img],
                }
            return {
                "turn1": t1_reply,
                "turn2": None,
                "used_zoom": True,
                "zoom_valid": False,
                "zoom_box": box_list,
                "zoom_box_obj": box,
                "final_text": t1_reply,
                "final_messages": t1_msgs,
                "final_images": [t1_img],
            }
        if zoom_err is not None:
            return {
                "turn1": t1_reply,
                "turn2": None,
                "used_zoom": True,
                "zoom_valid": False,
                "zoom_box": None,
                "zoom_box_obj": None,
                "final_text": t1_reply,
                "final_messages": t1_msgs,
                "final_images": [t1_img],
            }

    return {
        "turn1": t1_reply,
        "turn2": None,
        "used_zoom": False,
        "zoom_valid": True,
        "zoom_box": None,
        "zoom_box_obj": None,
        "final_text": t1_reply,
        "final_messages": t1_msgs,
        "final_images": [t1_img],
    }


def run_two_turn_rollout_batch(
    images: list[Image.Image],
    top5_list: list[list[dict] | None],
    generate_batch_fn,
    allow_zoom: bool = True,
    rerank: bool = False,
) -> list[dict]:
    """Run batched Turn 1 overview + optional batched native-resolution `<zoom>` Turn 2."""
    if not images:
        return []
    t1_imgs = [resize_turn1_view(img) for img in images]
    t1_msgs_list = [
        build_rerank_turn1_messages(top5=t5, allow_zoom=allow_zoom)
        if (rerank and t5 is not None)
        else build_turn1_messages(top5=t5, allow_zoom=allow_zoom)
        for t5 in top5_list
    ]
    t1_replies = [str(r) for r in generate_batch_fn(t1_msgs_list, [[im] for im in t1_imgs])]

    results: list[dict | None] = [None] * len(images)
    zoom_queue: list[tuple[int, object, Image.Image, list[dict]]] = []

    for idx, (img, t1_img, t1_msgs, t1_reply, t5) in enumerate(zip(images, t1_imgs, t1_msgs_list, t1_replies, top5_list)):
        if allow_zoom:
            box, zoom_err = parse_zoom_tag(t1_reply)
            if box is not None:
                zoom_valid, _ = validate_zoom_box(box)
                box_list = [box.x1, box.y1, box.x2, box.y2]
                if zoom_valid:
                    crop_img = crop_native_resolution(img, box)
                    t2_msgs = (
                        build_rerank_turn2_messages(t1_msgs, t1_reply, box)
                        if (rerank and t5 is not None)
                        else build_turn2_messages(t1_msgs, t1_reply, box)
                    )
                    zoom_queue.append((idx, box, crop_img, t2_msgs))
                    continue
                results[idx] = {
                    "turn1": t1_reply,
                    "turn2": None,
                    "used_zoom": True,
                    "zoom_valid": False,
                    "zoom_box": box_list,
                    "zoom_box_obj": box,
                    "final_text": t1_reply,
                    "final_messages": t1_msgs,
                    "final_images": [t1_img],
                }
                continue
            if zoom_err is not None:
                results[idx] = {
                    "turn1": t1_reply,
                    "turn2": None,
                    "used_zoom": True,
                    "zoom_valid": False,
                    "zoom_box": None,
                    "zoom_box_obj": None,
                    "final_text": t1_reply,
                    "final_messages": t1_msgs,
                    "final_images": [t1_img],
                }
                continue

        results[idx] = {
            "turn1": t1_reply,
            "turn2": None,
            "used_zoom": False,
            "zoom_valid": True,
            "zoom_box": None,
            "zoom_box_obj": None,
            "final_text": t1_reply,
            "final_messages": t1_msgs,
            "final_images": [t1_img],
        }

    if zoom_queue:
        t2_msgs_batch = [item[3] for item in zoom_queue]
        t2_imgs_batch = [[t1_imgs[item[0]], item[2]] for item in zoom_queue]
        t2_replies = [str(r) for r in generate_batch_fn(t2_msgs_batch, t2_imgs_batch)]
        for (idx, box, crop_img, t2_msgs), t2_reply in zip(zoom_queue, t2_replies):
            results[idx] = {
                "turn1": t1_replies[idx],
                "turn2": t2_reply,
                "used_zoom": True,
                "zoom_valid": True,
                "zoom_box": [box.x1, box.y1, box.x2, box.y2],
                "zoom_box_obj": box,
                "final_text": t2_reply,
                "final_messages": t2_msgs,
                "final_images": [t1_imgs[idx], crop_img],
            }

    return [r for r in results if r is not None]


def compute_detective_metrics(records: list[dict]) -> dict:
    """Aggregate locked GeoGuessr, format, and zoom-flip metrics from Detective predictions."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty records")

    dists = np.array(
        [
            haversine_km(float(r["pred_lat"]), float(r["pred_lon"]), float(r["true_lat"]), float(r["true_lon"]))
            for r in records
        ],
        dtype=np.float64,
    )
    scores = geoguessr_score(dists)
    country_hits = sum(
        (t := normalize_country_iso2(r.get("true_country_iso2"))) is not None
        and normalize_country_iso2(r.get("pred_country_iso2")) == t
        for r in records
    )
    format_hits = sum(bool(r.get("format_valid", False)) for r in records)
    zoomed = [r for r in records if r.get("used_zoom")]
    zoom_valid_hits = sum(bool(r.get("zoom_valid", False)) for r in zoomed)

    flips = [
        float(r["distance_km"]) < float(r["instinct_distance_km"])
        for r in zoomed
        if r.get("instinct_distance_km") is not None and r.get("distance_km") is not None
    ]
    deltas = [
        float(r["score_5000"]) - float(r["instinct_score_5000"])
        for r in records
        if r.get("instinct_score_5000") is not None and r.get("score_5000") is not None
    ]

    mean_score = float(np.mean(scores))
    return {
        "count": n,
        "mean_score_5000": round(mean_score, 2),
        "mean_score_25000": round(mean_score * 5.0, 2),
        "median_km": round(float(np.median(dists)), 2),
        "mean_km": round(float(np.mean(dists)), 2),
        "country_acc": round(country_hits / n, 4),
        "recall_25km": round(float(np.mean(dists <= 25.0)), 4),
        "recall_200km": round(float(np.mean(dists <= 200.0)), 4),
        "recall_750km": round(float(np.mean(dists <= 750.0)), 4),
        "format_pass_rate": round(format_hits / n, 4),
        "zoom_rate": round(len(zoomed) / n, 4),
        "zoom_valid_rate": round(zoom_valid_hits / len(zoomed), 4) if zoomed else 1.0,
        "zoom_flip_rate": round(sum(flips) / len(flips), 4) if flips else 0.0,
        "mean_delta_score_vs_instinct": round(float(np.mean(deltas)), 2) if deltas else 0.0,
    }
