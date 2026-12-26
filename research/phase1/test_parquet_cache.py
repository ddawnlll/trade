"""Parquet cache layer tests for Binance zip-contained CSV archives (CSV -> Parquet).

Strictly synthetic fixtures plus one real *unsealed* archive (2021-01 BTCUSDT 1h).
Zero sealed-slice reads: all cutoff-boundary cases use synthetic zips built in tmp dirs.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pipeline import data_loader as dl
from research.pipeline.data_loader import (
    FUNDING_COLUMNS,
    KLINE_COLUMNS,
    PARQUET_CACHE_ROOT,
    S3_CACHE_ROOT,
    _drop_sealed_rows_for_cache,
    load_cached_funding,
    load_cached_klines,
    parquet_cache_path_for_zip,
    read_binance_csv_from_zip,
    read_binance_zip_cached,
)
from research.pipeline.splits import SEALED_CUTOFF_MS


def _write_zip(zip_path: Path, csv_text: str, inner_name: str) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_name, csv_text)
    return zip_path


def _kline_csv(open_times_ms: list[int], base: float = 100.0) -> str:
    lines = []
    for i, ot in enumerate(open_times_ms):
        o = base + i
        lines.append(
            f"{ot},{o},{o + 1.0},{o - 1.0},{o + 0.5},10.5,{ot + 3599999},105.0,42,5.2,52.0,0"
        )
    return "\n".join(lines) + "\n"


def _funding_csv(calc_times_ms: list[int]) -> str:
    lines = [f"{ct},8,0.0001" for ct in calc_times_ms]
    return "\n".join(lines) + "\n"


class TestParquetCacheLayer:
    def test_cache_miss_builds_parquet_matches_raw_and_leaves_no_tmp(self, tmp_path: Path) -> None:
        zpath = _write_zip(
            tmp_path / "cache" / "klines" / "SYNUSDT" / "1h" / "SYNUSDT-1h-2021-02.zip",
            _kline_csv([1612137600000, 1612141200000]),
            "SYNUSDT-1h-2021-02.csv",
        )
        cache_root = tmp_path / "pq"
        df_cached = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root
        )
        raw = read_binance_csv_from_zip(zpath, expected_columns=KLINE_COLUMNS)
        pd.testing.assert_frame_equal(df_cached, _drop_sealed_rows_for_cache(raw))
        cpath = parquet_cache_path_for_zip(zpath, cache_root)
        assert cpath.is_file()
        assert list(cpath.parent.glob("*.tmp")) == []
        pd.testing.assert_frame_equal(pd.read_parquet(cpath), df_cached)
        # Second call returns the same frame from cache
        again = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root
        )
        pd.testing.assert_frame_equal(again, df_cached)

    def test_cache_hit_prefers_cached_parquet_over_zip(self, tmp_path: Path) -> None:
        zpath = _write_zip(
            tmp_path / "cache" / "klines" / "SYNUSDT" / "1h" / "SYNUSDT-1h-2021-03.zip",
            _kline_csv([1614556800000, 1614560400000]),
            "SYNUSDT-1h-2021-03.csv",
        )
        cache_root = tmp_path / "pq"
        first = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root
        )
        cpath = parquet_cache_path_for_zip(zpath, cache_root)
        sentinel = first.iloc[[0]].copy()
        sentinel.loc[:, "close"] = 999999.0
        sentinel.to_parquet(cpath, index=False)
        hit = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root
        )
        assert len(hit) == 1
        assert float(hit["close"].iloc[0]) == 999999.0
        # use_cache=False reads the zip directly, ignoring the cache entry
        direct = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root, use_cache=False
        )
        assert len(direct) == 2
        assert float(direct["close"].iloc[0]) != 999999.0

    def test_sealed_rows_never_enter_cache_or_result(self, tmp_path: Path) -> None:
        t_pre1 = SEALED_CUTOFF_MS - 2 * 3_600_000
        t_pre2 = SEALED_CUTOFF_MS - 3_600_000
        t_sealed1 = SEALED_CUTOFF_MS
        t_sealed2 = SEALED_CUTOFF_MS + 3_600_000
        zpath = _write_zip(
            tmp_path / "cache" / "klines" / "SYNUSDT" / "1h" / "SYNUSDT-1h-2023-12.zip",
            _kline_csv([t_pre1, t_pre2, t_sealed1, t_sealed2]),
            "SYNUSDT-1h-2023-12.csv",
        )
        cache_root = tmp_path / "pq"
        df = read_binance_zip_cached(
            zpath, expected_columns=KLINE_COLUMNS, cache_root=cache_root
        )
        assert len(df) == 2
        assert int(df["open_time"].max()) == t_pre2
        cpath = parquet_cache_path_for_zip(zpath, cache_root)
        cached = pd.read_parquet(cpath)
        assert len(cached) == 2
        assert int(cached["open_time"].max()) < SEALED_CUTOFF_MS

        # Funding timestamps are also filtered before caching
        fz = _write_zip(
            tmp_path / "cache" / "fundingRate" / "SYNUSDT" / "SYNUSDT-fundingRate-2023-12.zip",
            _funding_csv([t_pre1 - 1_000_000, t_sealed1]),
            "SYNUSDT-fundingRate-2023-12.csv",
        )
        fdf = read_binance_zip_cached(
            fz, expected_columns=FUNDING_COLUMNS, cache_root=cache_root
        )
        assert len(fdf) == 1
        assert int(fdf["calc_time"].iloc[0]) < SEALED_CUTOFF_MS

    def test_non_string_columns_are_not_cached(self, tmp_path: Path) -> None:
        zpath = _write_zip(
            tmp_path / "cache" / "klines" / "SYNUSDT" / "1h" / "SYNUSDT-1h-2021-04.zip",
            _kline_csv([1617235200000]),
            "SYNUSDT-1h-2021-04.csv",
        )
        cache_root = tmp_path / "pq"
        df = read_binance_zip_cached(zpath, expected_columns=None, cache_root=cache_root)
        assert len(df) == 1
        assert not parquet_cache_path_for_zip(zpath, cache_root).exists()


class TestLoaderCacheIntegration:
    def test_load_cached_klines_unsealed_uses_cache_and_metadata_bypasses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_root = tmp_path / "s3"
        zip_path = cache_root / "klines" / "SYNUSDT" / "1h" / "SYNUSDT-1h-2023-12.zip"
        _write_zip(
            zip_path,
            _kline_csv([SEALED_CUTOFF_MS - 3_600_000, SEALED_CUTOFF_MS]),
            "SYNUSDT-1h-2023-12.csv",
        )
        pq_root = tmp_path / "pq"
        monkeypatch.setattr(dl, "PARQUET_CACHE_ROOT", pq_root)
        cpath = parquet_cache_path_for_zip(zip_path, pq_root)

        # allow_metadata_only=True keeps legacy raw-zip behavior (no filtering, no cache)
        meta = load_cached_klines(
            "SYNUSDT",
            interval="1h",
            year_months=["2023-12"],
            cache_root=cache_root,
            patch_root=None,
            allow_metadata_only=True,
        )
        assert len(meta) == 2
        assert not cpath.exists()

        # Normal unsealed load filters sealed rows and populates the Parquet cache
        out = load_cached_klines(
            "SYNUSDT",
            interval="1h",
            year_months=["2023-12"],
            cache_root=cache_root,
            patch_root=None,
        )
        assert len(out) == 1
        assert int(out["open_time"].iloc[0]) == SEALED_CUTOFF_MS - 3_600_000
        assert cpath.is_file()
        cached = pd.read_parquet(cpath)
        assert len(cached) == 1
        assert int(cached["open_time"].max()) < SEALED_CUTOFF_MS

    def test_load_cached_funding_uses_cache_and_filters_sealed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_root = tmp_path / "s3"
        zip_path = cache_root / "fundingRate" / "SYNUSDT" / "SYNUSDT-fundingRate-2023-12.zip"
        _write_zip(
            zip_path,
            _funding_csv([SEALED_CUTOFF_MS - 28_800_000, SEALED_CUTOFF_MS]),
            "SYNUSDT-fundingRate-2023-12.csv",
        )
        pq_root = tmp_path / "pq"
        monkeypatch.setattr(dl, "PARQUET_CACHE_ROOT", pq_root)
        out = load_cached_funding("SYNUSDT", year_months=["2023-12"], cache_root=cache_root)
        assert len(out) == 1
        cpath = parquet_cache_path_for_zip(zip_path, pq_root)
        assert cpath.is_file()
        cached = pd.read_parquet(cpath)
        assert len(cached) == 1
        assert int(cached["calc_time"].max()) < SEALED_CUTOFF_MS

    def test_real_unsealed_zip_equivalence(self, tmp_path: Path) -> None:
        zp = S3_CACHE_ROOT / "klines" / "BTCUSDT" / "1h" / "BTCUSDT-1h-2021-01.zip"
        if not zp.is_file():
            pytest.skip("real unsealed BTCUSDT 2021-01 zip not present")
        cache_root = tmp_path / "pq"
        built = read_binance_zip_cached(zp, expected_columns=KLINE_COLUMNS, cache_root=cache_root)
        raw = read_binance_csv_from_zip(zp, expected_columns=KLINE_COLUMNS)
        pd.testing.assert_frame_equal(built, _drop_sealed_rows_for_cache(raw))
        assert int(built["open_time"].max()) < SEALED_CUTOFF_MS
        cpath = parquet_cache_path_for_zip(zp, cache_root)
        assert cpath.is_file()
        # deterministic mirror path under cache_root for data/cache zips
        assert cpath == cache_root / zp.relative_to(dl.PROJECT_ROOT / "data" / "cache").with_suffix(
            ".parquet"
        )
