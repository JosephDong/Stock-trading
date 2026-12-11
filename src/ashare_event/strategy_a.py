from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from datetime import timedelta

from .common import parse_time
from .news import classify


def matching_issuers(news, universe):
    text = news["title"] + " " + news["content"]
    published = parse_time(news["published_at"])
    matched = {}
    for issuer in universe:
        known_at = issuer["_known_at"] if "_known_at" in issuer else parse_time(issuer["known_from"])
        if known_at > published:
            continue
        name = issuer["name"]
        if len(name) >= 3 and name in text:
            matched[issuer["code"]] = issuer
    return list(matched.values())


def score_news(news, universe, relations, config):
    if config.get('strategy_a_model'):
        from .strategy_a_v2 import score_news_v2
        return score_news_v2(news, universe, relations, config, config['strategy_a_model'])
    prepared_universe = [{**issuer, "_known_at": parse_time(issuer["known_from"])} for issuer in universe]
    history = []
    scored = []
    for row in sorted(news, key=lambda value: (value["published_at"], value["id"])):
        text = row["title"] + " " + row["content"]
        events = classify(text, config)
        event_names = {event["name"] for event in events}
        title_key = re.sub(r"[\W\d_]", "", row["title"]).lower()
        recent = [past for past in history if parse_time(past["published_at"]) >= parse_time(row["published_at"]) - timedelta(days=30)]
        similar = [(SequenceMatcher(None, title_key, past["title_key"]).ratio(), past) for past in recent]
        similarity, prior = max(similar, key=lambda value: value[0]) if similar else (0.0, None)
        novelty = max(0.0, 1 - similarity)
        group_id = prior["event_group"] if similarity >= 0.82 else row["id"]
        history.append({"published_at": row["published_at"], "title_key": title_key, "event_group": group_id})
        negative = [term for term in config["negative_terms"] if term in text]
        uncertain = [term for term in config["uncertain_terms"] if term in text]
        certainty = max([event["certainty"] for event in events] or [0])
        if uncertain:
            certainty *= 0.6
        candidates = []
        issuers = matching_issuers(row, prepared_universe)
        for issuer in issuers:
            name = issuer["name"]
            if any(entity in row["title"] for entity in config.get("distinct_entities", {}).get(issuer["code"], [])):
                continue
            if name not in row["title"] and not re.search(re.escape(name) + r"[：:]?.{0,5}(公告|宣布|发布|中标|签订|签署|投产|交付|获批)", row["content"]):
                continue
            if name in config.get("ambiguous_company_names", []) and not re.search(re.escape(name) + r"[：:]", row["title"]):
                continue
            # Require the issuer and event statement to occur in the same sentence.
            sentences = re.split(r"[。；;！!\n]", text)
            local = " ".join(sentence for sentence in sentences if name in sentence)
            local_events = classify(local, config)
            if not local_events or any(term in local for term in config["negative_terms"] + config.get("adverse_context_terms", [])):
                continue
            if any(term in local for term in ["公司债券", "公司债", "债务融资", "发债", "定增", "融资券"]):
                continue
            if any(term in row["title"] for term in config.get("excluded_news_terms", [])):
                continue
            if "approval" in event_names and not any(term in local for term in ["药", "临床", "注册证", "适航", "认证", "医疗", "上市许可", "产品"]):
                continue
            candidates.append({"code": issuer["code"], "name": name, "strength": 0.85,
                               "path": "新闻明确提到该上市主体及事件", "source": row["url"],
                               "evidence": local[:600], "evidence_known_at": row["published_at"]})
        for edge in relations["edges"]:
            if parse_time(edge["known_from"]) > parse_time(row["published_at"]):
                continue
            if not event_names.intersection(edge["event_types"]):
                continue
            if not any(subject.lower() in text.lower() for subject in edge["subjects"]):
                continue
            if not any(product.lower() in text.lower() for product in edge["products"]):
                continue
            if negative:
                continue
            candidates.append({"code": edge["code"], "name": edge["name"], "strength": edge["strength"],
                               "path": edge["role"], "source": edge["source"], "evidence": edge["evidence"],
                               "evidence_known_at": edge["known_from"]})
        components = {"subject": 1.0 if any(term in text for term in ["华为", "宁德时代", "比亚迪", "英伟达", "DeepSeek", "国务院"]) else 0.6,
                      "certainty": certainty, "novelty": novelty,
                      "scale": min(1.0, sum(term in text for term in config["material_terms"]) / 3)}
        deduplicated = {}
        for candidate in candidates:
            parts = {**components, "transmission": candidate["strength"]}
            score = sum(config["weights"][key] * value for key, value in parts.items())
            if not row["historical_text_safe"]:
                score = 0.0
            candidate = {**candidate, "score": round(score, 4), "components": parts}
            previous = deduplicated.get(candidate["code"])
            if previous is None or previous["score"] < score:
                deduplicated[candidate["code"]] = candidate
        ranked = sorted(deduplicated.values(), key=lambda value: (-value["score"], value["code"]))[:config["max_stocks_per_news"]]
        scored.append({**row, "score": ranked[0]["score"] if ranked else 0.0,
                       "candidates": ranked, "event_group": group_id, "novelty_similarity": round(similarity, 4),
                       "uncertain_terms": uncertain, "negative_terms": negative,
                       "exclusion": "modified_after_decision" if not row["historical_text_safe"] else ("no_verified_positive_mapping" if not ranked else "")})
    return scored


def select_and_split(scored, count, max_hours=168):
    eligible = sorted([row for row in scored if row["score"] > 0], key=lambda row: (-row["score"], row["published_at"], row["id"]))
    representatives, groups = [], set()
    for row in eligible:
        if row["event_group"] in groups:
            continue
        representatives.append(row)
        groups.add(row["event_group"])
        if len(representatives) == count:
            break
    selected = sorted(representatives, key=lambda row: (row["published_at"], row["id"]))
    split1, split2 = math.floor(len(selected) * 0.6), math.floor(len(selected) * 0.8)
    cut1 = parse_time(selected[split1]["published_at"]) if split1 < len(selected) else None
    cut2 = parse_time(selected[split2]["published_at"]) if split2 < len(selected) else None
    for index, row in enumerate(selected):
        row["split"] = "train" if index < split1 else ("validation" if index < split2 else "test")
        boundary = cut1 if row["split"] == "train" else (cut2 if row["split"] == "validation" else None)
        if boundary and parse_time(row["published_at"]) + timedelta(hours=max_hours) >= boundary:
            row["split"] = "purged"
            row["split_reason"] = "holding_window_crosses_next_split"
    # Connected, overlapping same-stock windows remain within one split or are purged.
    for index, row in enumerate(selected):
        codes = {candidate["code"] for candidate in row["candidates"]}
        for later in selected[index + 1:]:
            if parse_time(later["published_at"]) > parse_time(row["published_at"]) + timedelta(hours=max_hours):
                break
            if row["split"] != later["split"] and row["split"] != "purged" and codes.intersection(candidate["code"] for candidate in later["candidates"]):
                row["split"] = "purged"
                row["split_reason"] = "overlapping_stock_across_split"
    return selected
