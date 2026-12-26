"""Validate benchmark artifacts against raw samples and architecture metadata."""
import argparse
import json
import math
import statistics
from pathlib import Path


def verify(report):
    cfg = report["model_config"]
    assert report["dtype"] == "float32"
    bytes_per_token = 2 * cfg["layers"] * cfg["key_value_heads"] * cfg["head_dim"] * 4
    for row in report["results"]:
        assert row["prefix_cache_bytes"] == bytes_per_token * row["prefix_tokens"]
        for field in ("prefix_build", "full", "hit_including_clone", "clone", "suffix_forward"):
            values = row[field]["samples_ms"]
            assert len(values) == report["trials_per_length"]
            assert all(math.isfinite(x) and x > 0 for x in values)
            assert math.isclose(statistics.median(values), row[field]["median_ms"])
        for total, clone, forward in zip(row["hit_including_clone"]["samples_ms"],
                                          row["clone"]["samples_ms"],
                                          row["suffix_forward"]["samples_ms"]):
            assert math.isclose(total, clone+forward, abs_tol=1e-7)
        assert row["top1_agreement"] == 1
        assert row["pairs"] == report["trials_per_length"]
        assert math.isfinite(row["max_logit_abs_error"])
        full = row["full"]["median_ms"]
        hit = row["hit_including_clone"]["median_ms"]
        build = row["prefix_build"]["median_ms"]
        assert math.isclose(row["warm_speedup"], full / hit)
        expected = math.floor(build/(full-hit))+1 if full>hit else None
        assert row["minimum_requests_to_break_even"] == expected
        for n, avg in row["amortized_ms_by_requests"].items():
            assert math.isclose(avg, (build+int(n)*hit)/int(n))
    print(f"Validated {len(report['results'])} configurations; "
          f"{sum(r['pairs'] for r in report['results'])} paired comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    for path in parser.parse_args().reports:
        verify(json.loads(Path(path).read_text()))
