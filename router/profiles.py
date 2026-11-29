"""Empirical latency model. All times include the measured client/network path."""
import bisect
import json
import math
from pathlib import Path


class Profiles:
    def __init__(self, data, model, backends):
        if isinstance(data, (str, Path)):
            data = json.loads(Path(data).read_text())
        if not data or data.get("version") != 1 or data.get("model") != model:
            raise ValueError("profiles must have version=1 and match the served MODEL")
        self.data = data
        self.devices = data["backends"]
        self.curves = {}
        for dev in backends:
            device = self.devices[dev]
            if device.get("url") and device["url"].rstrip("/") != backends[dev].rstrip("/"):
                raise ValueError(f"{dev} profile was collected on a different URL; re-profile the current client path")
            points = device["points"]
            if not points:
                raise ValueError(f"empty profile for {dev}")
            points.sort(key=lambda p: p["prompt_tokens"])
            if len({p["prompt_tokens"] for p in points}) != len(points):
                raise ValueError(f"duplicate profile lengths for {dev}")
            for p in points:
                for key in ("prompt_tokens", "cold_ttft_s", "warm_ttft_s", "warm_cached_tokens",
                            "decode_s_per_token"):
                    if not math.isfinite(p[key]) or p[key] < 0:
                        raise ValueError(f"invalid {key} in {dev} profile")
                if p["prompt_tokens"] < 1 or not 0 < p["warm_cached_tokens"] < p["prompt_tokens"]:
                    raise ValueError(f"profile for {dev} has no usable measured warm prefix")
                for anchor in p.get("partial_points", []):
                    if not 0 < anchor["cached_tokens"] < p["prompt_tokens"]:
                        raise ValueError(f"invalid partial-cache length in {dev} profile")
                    for key in ("cached_tokens", "ttft_s", "decode_s_per_token"):
                        if not math.isfinite(anchor[key]) or anchor[key] < 0:
                            raise ValueError(f"invalid partial-cache {key} in {dev} profile")
            lanes = device.get("queue_parallelism", 1)
            if not math.isfinite(lanes) or lanes < 1 or int(lanes) != lanes:
                raise ValueError("queue_parallelism must be a positive integer")
            capacity = device.get("cache_capacity_tokens")
            if capacity is not None and (not math.isfinite(capacity) or capacity < 1):
                raise ValueError("cache_capacity_tokens must be finite and positive")
            curves = []
            for p in points:
                anchors = {0.0: (p["cold_ttft_s"], p["decode_s_per_token"]),
                           p["warm_cached_tokens"] / p["prompt_tokens"]:
                           (p["warm_ttft_s"], p["decode_s_per_token"])}
                for a in p.get("partial_points", []):
                    anchors[a["cached_tokens"] / p["prompt_tokens"]] = (a["ttft_s"], a["decode_s_per_token"])
                curves.append(sorted((fraction, *value) for fraction, value in anchors.items()))
            self.curves[dev] = curves

    def service(self, dev, n, cached, output):
        lengths = [p["prompt_tokens"] for p in self.devices[dev]["points"]]
        fraction = min(1.0, max(0.0, cached) / max(1, n))

        def at_length(index):
            curve = self.curves[dev][index]
            j = bisect.bisect_left([a[0] for a in curve], fraction)
            if j == 0:
                return curve[0][1:]
            if j == len(curve):
                return curve[-1][1:]
            lo, hi = curve[j - 1], curve[j]
            weight = (fraction - lo[0]) / (hi[0] - lo[0])
            return tuple(lo[k] * (1 - weight) + hi[k] * weight for k in (1, 2))

        i = bisect.bisect_left(lengths, n)
        if i == 0:
            ttft, decode = at_length(0)
        elif i == len(lengths):
            ttft, decode = at_length(len(lengths) - 1)
        else:
            lo, hi = at_length(i - 1), at_length(i)
            weight = (n - lengths[i - 1]) / (lengths[i] - lengths[i - 1])
            ttft, decode = (lo[k] * (1 - weight) + hi[k] * weight for k in (0, 1))
        return max(0.0, ttft) + max(0, output - 1) * decode

    def validate_lengths(self, lengths):
        for dev, device in self.devices.items():
            lo, hi = device["points"][0]["prompt_tokens"], device["points"][-1]["prompt_tokens"]
            if min(lengths) < lo or max(lengths) > hi:
                raise ValueError(f"{dev} profile covers {lo}..{hi} tokens; trace needs "
                                 f"{min(lengths)}..{max(lengths)}. Re-profile this range.")
