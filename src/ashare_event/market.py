from __future__ import annotations

import contextlib
import io
import socket
import time
import zlib
from datetime import datetime, timedelta

import baostock as bs
import baostock.util.socketutil as socketutil
import baostock.common.context as connection_context
import baostock.common.contants as constants

from .common import CHINA, ROOT, log_event, parse_time, read_json, write_json


def bounded_send(message):
    """Use the SDK protocol with EOF detection and a finite response deadline."""
    connection = getattr(connection_context, "default_socket", None)
    if connection is None:
        raise ConnectionError("BaoStock socket is not connected")
    connection.settimeout(15)
    connection.sendall((message + "\n").encode("utf-8"))
    received = bytearray()
    deadline = time.monotonic() + 40
    while not received.endswith(b"<![CDATA[]]>\n"):
        if time.monotonic() > deadline:
            raise TimeoutError("BaoStock response deadline exceeded")
        chunk = connection.recv(8192)
        if not chunk:
            raise ConnectionError("BaoStock server closed the connection")
        received.extend(chunk)
        if len(received) > 64 * 1024 * 1024:
            raise ValueError("BaoStock response exceeds 64 MiB")
    head = bytes(received[:constants.MESSAGE_HEADER_LENGTH]).decode("utf-8")
    parts = head.split(constants.MESSAGE_SPLIT)
    if parts[1] in constants.COMPRESSED_MESSAGE_TYPE_TUPLE:
        length = int(parts[2])
        body = bytes(received[constants.MESSAGE_HEADER_LENGTH:constants.MESSAGE_HEADER_LENGTH + length])
        return head + zlib.decompress(body).decode("utf-8")
    return bytes(received).decode("utf-8")


class MarketClient:
    def __init__(self):
        self.connected = False
        self.used_files = set()
        socket.setdefaulttimeout(25)
        socketutil.send_msg = bounded_send

    def login(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = bs.login()
        if result.error_code != "0":
            raise RuntimeError("BaoStock login: " + result.error_msg)
        self.connected = True

    def query(self, method, **kwargs):
        error = None
        for attempt in range(3):
            try:
                if not self.connected:
                    self.login()
                with contextlib.redirect_stdout(io.StringIO()):
                    response = getattr(bs, method)(**kwargs)
                    if response.error_code != "0":
                        raise RuntimeError(response.error_code + " " + response.error_msg)
                    rows = []
                    while response.next():
                        rows.append(dict(zip(response.fields, response.get_row_data())))
                    if response.error_code != "0":
                        raise RuntimeError(response.error_msg)
                return rows
            except Exception as exc:
                error = exc
                log_event(ROOT / "data/failures.jsonl", source="baostock", method=method, arguments=kwargs, attempt=attempt + 1, error=str(exc))
                self.close()
                time.sleep(attempt + 1)
        raise RuntimeError("BaoStock query failed: " + str(error))

    def close(self):
        connection = getattr(connection_context, "default_socket", None)
        if connection is not None:
            connection.close()
            setattr(connection_context, "default_socket", None)
        self.connected = False

    def cached(self, category, key, method, **kwargs):
        path = ROOT / "data/raw/market" / category / (key + ".json")
        self.used_files.add(path)
        if path.exists():
            return read_json(path)["rows"]
        rows = self.query(method, **kwargs)
        write_json(path, {"provider": "baostock", "fetched_at": datetime.now(CHINA).isoformat(), "method": method, "arguments": kwargs, "rows": rows})
        return rows

    def universe(self):
        snapshots = []
        for day in ["2023-12-08", "2024-07-01", "2025-01-02", "2025-07-01"]:
            rows = self.cached("universe", day, "query_all_stock", day=day)
            for row in rows:
                code = row["code"]
                if code.startswith(("sh.600", "sh.601", "sh.603", "sh.605", "sh.688", "sz.000", "sz.001", "sz.002", "sz.003", "sz.300", "sz.301")):
                    snapshots.append({"code": code, "name": row["code_name"], "known_from": day + "T00:00:00+08:00", "source": "baostock.query_all_stock(day=" + day + ")"})
        return snapshots

    def bars(self, code, start, end):
        left, right = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        key = code + "_" + left + "_" + right
        raw = self.cached("minute5", key, "query_history_k_data_plus", code=code,
                          fields="date,time,code,open,high,low,close,volume,amount,adjustflag",
                          start_date=left, end_date=right, frequency="5", adjustflag="3")
        output = []
        for row in raw:
            try:
                end_time = datetime.strptime(row["time"][:14], "%Y%m%d%H%M%S").replace(tzinfo=CHINA)
                output.append({"start": end_time - timedelta(minutes=5), "end": end_time,
                               **{key: float(row[key]) for key in ["open", "high", "low", "close", "volume", "amount"]}})
            except (ValueError, KeyError):
                log_event(ROOT / "data/failures.jsonl", source="baostock", code=code, error="invalid_minute_row", row=row)
        return sorted(output, key=lambda row: row["start"])

    def daily(self, code, start, end, adjustflag="3"):
        left, right = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        key = code + "_" + left + "_" + right + "_" + adjustflag
        return self.cached("daily", key, "query_history_k_data_plus", code=code,
                           fields="date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,pctChg,isST",
                           start_date=left, end_date=right, frequency="d", adjustflag=adjustflag)


def aligned_price(bars, target):
    return next((bar for bar in bars if bar["start"] >= target and bar["volume"] > 0), None)


def adjusted_bars(bars, raw_daily, adjusted_daily):
    raw = {row["date"]: row for row in raw_daily}
    adjusted = {row["date"]: row for row in adjusted_daily}
    result = []
    for bar in bars:
        day = bar["start"].strftime("%Y-%m-%d")
        if day not in raw or day not in adjusted:
            continue
        raw_close = float(raw[day]["close"] or 0)
        adjusted_close = float(adjusted[day]["close"] or 0)
        if raw_close <= 0 or adjusted_close <= 0:
            continue
        factor = adjusted_close / raw_close
        result.append({**bar, "adjustment_factor": factor, **{key: bar[key] * factor for key in ["open", "high", "low", "close"]}})
    return result
