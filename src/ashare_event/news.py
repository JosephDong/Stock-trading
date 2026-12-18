from __future__ import annotations

import calendar
import hashlib
import html
import random
import re
import time
from datetime import datetime, timedelta

import requests

from .common import CHINA, ROOT, digest, log_event, parse_time, read_json, write_json


def clean_text(value):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def classify(text, config):
    lowered = text.lower()
    return [event for event in config["events"] if any(word.lower() in lowered for word in event["keywords"])]


def whitelisted(text, config):
    if any(term in text[:140] for term in config.get("excluded_news_terms", [])):
        return False
    return bool(classify(text, config)) and any(term.lower() in text.lower() for term in config["subject_terms"])


def fetch_page(cursor, count, config, cache_dir=None):
    cache = (cache_dir or ROOT / "data/raw/news") / (str(cursor) + "_" + str(count) + ".json")
    if cache.exists():
        return read_json(cache)["response"]["data"]["roll_data"]
    params = {"appName": "CailianpressWeb", "os": "web", "sv": "7.7.5", "last_time": str(cursor), "refresh_type": "1", "rn": str(count)}
    query = "&".join(key + "=" + params[key] for key in sorted(params))
    signature = hashlib.md5(hashlib.sha1(query.encode()).hexdigest().encode()).hexdigest()
    url = "https://www.cls.cn/v1/roll/get_roll_list?" + query + "&sign=" + signature
    error = None
    for attempt in range(3):
        try:
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cls.cn/"}, timeout=25)
            response.raise_for_status()
            payload = response.json()
            if payload.get("errno") != 0:
                raise RuntimeError("CLS errno: " + str(payload.get("errno")))
            write_json(cache, {"url": url, "fetched_at": datetime.now(CHINA).isoformat(), "response": payload})
            time.sleep(config["request_pause_seconds"])
            return payload["data"]["roll_data"]
        except (requests.RequestException, ValueError, KeyError, RuntimeError) as exc:
            error = exc
            log_event(ROOT / "data/failures.jsonl", source="cls", cursor=cursor, attempt=attempt + 1, error=str(exc))
            time.sleep(1 + attempt)
    raise RuntimeError("CLS retrieval failed: " + str(error))


def normalize(item, config):
    published = parse_time(item["ctime"])
    modified = parse_time(item["modified_time"]) if item.get("modified_time") else published
    text = clean_text(item.get("content") or item.get("brief") or "")
    title = clean_text(item.get("title"))
    if not title:
        match = re.match(r"[【\[]([^】\]]+)[】\]]", text)
        title = match.group(1) if match else text[:100]
    return {
        "id": str(item["id"]), "title": title, "content": text,
        "published_at": published.isoformat(), "modified_at": modified.isoformat(),
        "source": "财联社", "url": item.get("shareurl") or "https://www.cls.cn/detail/" + str(item["id"]),
        "historical_text_safe": modified <= published + timedelta(minutes=config["processing_minutes"]),
        "event_types": [event["name"] for event in classify(title + " " + text, config)],
        "content_hash": digest(text),
    }


def month_ranges(start, end):
    current = start.replace(day=1, hour=0, minute=0, second=0)
    while current <= end:
        next_month = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield max(start, current), min(end, next_month - timedelta(seconds=1))
        current = next_month


def collect(config, count=None):
    count = count or config["news_count"]
    destination = ROOT / "data" / ("news_" + str(count) + ".json")
    sampling_config = {key: config[key] for key in ["start", "end", "seed", "events", "subject_terms", "processing_minutes", "excluded_news_terms", "page_size", "max_pages_per_anchor"]}
    fingerprint = digest({"sampling_version": 2, "config": sampling_config})
    if destination.exists():
        saved = read_json(destination)
        if saved["config_hash"] == fingerprint and len(saved["news"]) == count:
            return saved["news"]
        write_json(ROOT / "data/snapshots" / ("news_" + str(count) + "_" + saved["config_hash"][:12] + ".json"), saved)
    start, end = parse_time(config["start"]), parse_time(config["end"])
    months = list(month_ranges(start, end))
    if count < len(months):
        indices = sorted(random.Random(config["seed"]).sample(range(len(months)), count))
        months = [months[index] for index in indices]
    results, seen_ids, seen_text = [], set(), set()
    sampling = []
    for month_index, (left, right) in enumerate(months):
        quota = count // len(months) + int(month_index < count % len(months))
        month_rows = []
        for segment in range(4):
            segment_left = left + (right - left) * (segment / 4)
            segment_right = left + (right - left) * ((segment + 1) / 4)
            needed = quota // 4 + int(segment < quota % 4)
            cursor = int(segment_right.timestamp())
            accepted, previous_cursor = 0, None
            for _ in range(config["max_pages_per_anchor"]):
                if accepted >= needed:
                    break
                page = fetch_page(cursor, config["page_size"], config)
                if not page:
                    break
                if min(int(item["ctime"]) for item in page) >= cursor:
                    expanded = fetch_page(cursor, config["page_size"] * 3, config)
                    if not expanded or min(int(item["ctime"]) for item in expanded) >= cursor:
                        raise RuntimeError("Cannot exhaust same-second news boundary at " + str(cursor))
                    page = expanded
                for item in page:
                    published = parse_time(item["ctime"])
                    if not segment_left <= published <= segment_right:
                        continue
                    row = normalize(item, config)
                    if row["id"] in seen_ids or row["content_hash"] in seen_text:
                        continue
                    if not whitelisted(row["title"] + " " + row["content"], config):
                        continue
                    seen_ids.add(row["id"])
                    seen_text.add(row["content_hash"])
                    month_rows.append(row)
                    accepted += 1
                    if accepted >= needed:
                        break
                if accepted >= needed:
                    break
                next_cursor = min(int(item["ctime"]) for item in page)
                if next_cursor < segment_left.timestamp():
                    break
                previous_cursor, cursor = cursor, next_cursor
        results.extend(month_rows)
        sampling.append({"start": left.isoformat(), "end": right.isoformat(), "requested": quota, "accepted": len(month_rows)})
        print("news", month_index + 1, "/", len(months), "accepted", len(results), flush=True)
        write_json(destination, {"config_hash": fingerprint, "news": sorted(results, key=lambda row: row["published_at"]), "sampling": sampling})
    if len(results) != count:
        raise RuntimeError("News sampling incomplete: %s/%s; inspect %s" % (len(results), count, destination))
    return sorted(results, key=lambda row: row["published_at"])
