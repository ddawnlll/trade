# CSV -> Parquet Migration Inventory (2026-12-25)

Itemized inventory of the CSV -> Parquet migration: every CSV artifact, every code reader/writer/verifier reference, every hash-lock reference and every documentation reference, with its exact Parquet replacement path and dtype/float-format rule. Companion record: `docs/EVIDENCE.md` §"CSV -> Parquet Migration" (parity table, SHA-256 old->new table, verification results).

## 1. Migrated Research Artifacts (`research/`, CSV originals deleted after exact parity)

| Old CSV path (deleted) | New Parquet path | Rows x Cols | Parity check before deletion | Dtype rule | SHA-256 of Parquet at parity check |
| --- | --- | ---: | --- | --- | --- |
| `research/phase0/symbol_feasibility.csv` | `research/phase0/symbol_feasibility.parquet` | 517 x 130 | `pd.read_csv(...).equals(pd.read_parquet(...)) == True` | pandas CSV inference (`str`/`int64`/`float64`/`bool`); float text `%.8g` preserved via `_round_like_csv(df, 8)` on rerun | `EE5F54EABD92304D2E09AD2192C6B29527C82C3B28186F7B9691886F35A1D3F1` |
| `research/phase0/account_comparison.csv` | `research/phase0/account_comparison.parquet` | 132 x 41 | `equals == True` | pandas CSV inference; float text `%.6g` preserved via `_round_like_csv(df, 6)` on rerun | `F37B7C8241A932A51F77A4AD734A3CE8CED8B6F59FEB37108643B0984CC19A10` |
| `research/phase0/monthly_census.csv` | `research/phase0/monthly_census.parquet` | 71 x 16 | `equals == True` | pandas inference from run_census row dicts | `C94D0050EF7367547FF074BFF1C16059590EAFD10A5DCEA3167490CDB4EDB9CF` |
| `research/phase0/delisted_frozen_audit.csv` | `research/phase0/delisted_frozen_audit.parquet` | 20 x 28 | `equals == True` | pandas inference from run_census row dicts | `2D356C3A3372AAE5910C14637603737120B2E848B17A866468DF87932DA9642C` |
| `research/phase0/funding_interval_audit.csv` | `research/phase0/funding_interval_audit.parquet` | 282 x 28 | `equals == True` | pandas inference from run_census row dicts | `C9E7F1B237D4B53834EC27B7B71B2B17296CBDA3F7F3E4A08F2005CD1C1B62C4` |
| `research/phase0/oi_coverage.csv` | `research/phase0/oi_coverage.parquet` | 30 x 21 | `equals == True` | pandas inference from run_census row dicts | `C47DCC0C026B6F269AD4CF1A743BD4B8CC483B9485BF7A788142E740240175EA` |
| `research/trials.csv` | `research/trials.parquet` | 2,997 x 15 at migration (3,375 after Phase 4B append) | `equals == True` (order preserved; Phase 2 R1 first row `P2R1-0001`) | canonical schema via `artifacts.normalise_trials_frame`: 11 `str` cols (`trial_id, phase, date_utc, author, variant_name, universe, slice, metric_name, status, notes, code_ref`), `account_size_usdt` `int64`, `metric_value, ci_low, ci_high` `float64` (`""` -> `NaN`) | `579E1D9722A03ED1996D30F8A1130703B6BE3D42451F547E4D42D7244F59986F` (at 2,997 rows; changed after 378-row append) |
| `research/phase2/one_minute_coverage_audit.csv` | `research/phase2/one_minute_coverage_audit.parquet` | 1,080 x 6 | `equals == True` | `month, symbol` `str`; `rank_top30, size_bytes` `int64`; `in_1m_archive, listing_ok` `bool` | `7A36CF8AA7CB0C0E0967919111ED653151872437CE279DB915255C92331568FD` |

Global float-text caveat (`measured`): Parquet stores the binary doubles parsed from CSV text (no re-rounding) -> value parity exact; re-exporting to CSV text is not byte-identical in formatting. `run_feasibility.py` keeps `%.8g` / `%.6g` rounding before the Parquet write so deterministic reruns stay value-identical (`value diffs=0` in `verify_phase0.py` check 1).

## 2. Data-Layer Parquet Cache (Binance zip-contained CSV -> Parquet)

Raw zips under `data/cache/**` stay immutable; derived cache under `data/cache/parquet/`.

| Code reference | CSV behavior before | Parquet behavior after | Rule |
| --- | --- | --- | --- |
| `research/pipeline/data_loader.py` `PARQUET_CACHE_ROOT` | (none) | `data/cache/parquet` | new cache root |
| `research/pipeline/data_loader.py` `parquet_cache_path_for_zip()` | (none) | `data/cache/<rel>.zip` -> `data/cache/parquet/<rel>.parquet`; external zips -> `_external/<sha1-16>/<stem>.parquet` | cache key mirrors zip path (symbol/interval/month) |
| `research/pipeline/data_loader.py` `_drop_sealed_rows_for_cache()` | (none) | drops rows with `open_time`/`close_time`/`calc_time` >= `SEALED_CUTOFF_MS` (`2023-12-18 00:00 UTC`) | cache contains unsealed rows only |
| `research/pipeline/data_loader.py` `read_binance_zip_cached()` | (none) | cache-first `pd.read_parquet`; miss -> `read_binance_csv_from_zip` -> sealed filter -> atomic temp+`os.replace` parquet write; non-string columns not cached; corrupt cache rebuilt | values+dtypes identical to raw CSV read (`307/307` exact) |
| `research/pipeline/data_loader.py` `load_cached_klines()` monthly zips | `read_binance_csv_from_zip(p, KLINE_COLUMNS)` | `read_binance_zip_cached(p, KLINE_COLUMNS)`; `allow_metadata_only=True` keeps raw zip read | no sealed rows cached |
| `research/pipeline/data_loader.py` `load_cached_klines()` daily patch zips | `read_binance_csv_from_zip(dp, KLINE_COLUMNS)` | `read_binance_zip_cached(dp, KLINE_COLUMNS)`; `allow_metadata_only=True` keeps raw read | same |
| `research/pipeline/data_loader.py` `load_cached_funding()` | `read_binance_csv_from_zip(p, FUNDING_COLUMNS)` | `read_binance_zip_cached(p, FUNDING_COLUMNS)`; `allow_metadata_only=True` keeps raw read | same |
| `research/pipeline/data_loader.py` `find_missing_pretrain_gap_symbols()` | `read_binance_csv_from_zip(zip_path, KLINE_COLUMNS)` | `read_binance_zip_cached(zip_path, KLINE_COLUMNS)` | same |
| `research/phase2/build_unsealed_dataset.py` `_read_kline_zip_unsealed()` | `read_binance_csv_from_zip(path, KLINE_COLUMNS)` | `read_binance_zip_cached(path, KLINE_COLUMNS)` (+ existing `assert_unsealed` / `< cutoff` re-filter) | sealed 2023-12 rows dropped pre-cache |
| `research/phase2/build_unsealed_dataset.py` `_read_funding_zip_unsealed()` | `read_binance_csv_from_zip(path, FUNDING_COLUMNS)` | `read_binance_zip_cached(path, FUNDING_COLUMNS)` (+ existing `assert_unsealed`) | same |

Verification: `research/phase1/test_parquet_cache.py` (`7` tests); `307/307` cache files (`7.1 MB`) exact-equal to raw reads; `0` rows at/after cutoff in any cache file; `build_unsealed_dataset` 4-zip equivalence exact (`measured`).

## 3. Code Reader / Writer / Verifier Inventory

| File | CSV artifact reference before | Parquet replacement after | Dtype / float rule |
| --- | --- | --- | --- |
| `research/pipeline/artifacts.py` (new) | (new shared helpers) | `TRIALS_COLUMNS`, `write_parquet_atomic`, `normalise_trials_frame`, `read_trials`, `count_trials_rows`, `append_trials_rows` | trials schema / atomic replace |
| `research/phase0/run_census.py` | writers of `monthly_census.csv`, `delisted_frozen_audit.csv`, `funding_interval_audit.csv`, `oi_coverage.csv` (csv.DictWriter) | `pd.DataFrame(rows).to_parquet(PHASE0_DIR / "<name>.parquet", index=False)` | pandas inference from row dicts |
| `research/phase0/run_feasibility.py` | `df.to_csv(out_sym symbol_feasibility.csv, float_format="%.8g")`; `comp_df.to_csv(account_comparison.csv, float_format="%.6g")` | `_round_like_csv(df, 8).to_parquet(symbol_feasibility.parquet, index=False)`; `_round_like_csv(comp_df, 6).to_parquet(account_comparison.parquet, index=False)` | `.8g` / `.6g` rounding preserved |
| `research/phase0/verify_phase0.py` | `read_csv_dicts(...)` on 6 CSV tables; check 1 byte compare of CSVs; check 4a csv.reader headers | `read_parquet_dicts(...)` (bool->"True"/"False", NaN->"", float->repr, rest str); check 1 parquet byte compare then DataFrame-exact/value parity; `4a.census_parquet_columns` reads parquet columns | value parity tol 1e-9 |
| `research/phase1/reproduce_phase1.py` | `TRIALS_CSV_PATH = research/trials.csv`; `check_4b_trials_csv` (header-only line count) | `TRIALS_PARQUET_PATH = research/trials.parquet`; `check_4b_trials_ledger` (canonical schema + 0 Phase 1 rows) | schema match |
| `research/phase1/test_rt_execution.py` | `pd.read` via csv.DictReader on `symbol_feasibility.csv` | `pd.read_parquet(PHASE0_DIR / "symbol_feasibility.parquet")` | value check |
| `research/phase1/test_parquet_cache.py` (new) | (none) | 7 cache-layer tests | parity/seal/atomic |
| `research/phase1/test_parquet_artifacts.py` (new) | (none) | 12 artifact-parity tests (digests/shapes/dtypes/trials append/run_feasibility rerun parity) | exact + tol 1e-9 |
| `research/phase2/build_unsealed_dataset.py` | `FEASIBILITY_CSV = research/phase0/symbol_feasibility.csv`; `pd.read_csv(FEASIBILITY_CSV)` | `FEASIBILITY_PARQUET = ...symbol_feasibility.parquet`; `pd.read_parquet(FEASIBILITY_PARQUET)` | identical specs (parity verified) |
| `research/phase2/run_phase2_edges.py` | `FEASIBILITY_CSV`; `TRIALS_CSV`; `append_trials_csv` (csv.writer append); k_prior line count | `FEASIBILITY_PARQUET`; `TRIALS_PARQUET`; `load_symbol_specs` read_parquet; `append_trials_rows`; `count_trials_rows` | trials schema / atomic append |
| `research/phase2/run_phase2_round2.py` | import `TRIALS_CSV`; `append_r2_trials_csv` (csv.writer) | import `TRIALS_PARQUET`; `append_trials_rows` / `count_trials_rows` | same |
| `research/phase2/run_phase2_round3.py` | import `TRIALS_CSV`; `append_r3_trials_csv` (csv.writer) | import `TRIALS_PARQUET`; `append_trials_rows` / `count_trials_rows` | same |
| `research/phase2/verify_phase2.py` | `TRIALS_CSV = trials.csv`; `pd.read_csv(TRIALS_CSV)` expecting 2,106 rows of all phases | `TRIALS_PARQUET = trials.parquet`; `pd.read_parquet`; ledger audit scoped to `phase2_*` rows (`2,106` expected; later phases out of Phase 2 scope) | audit scope = phase close |
| `research/phase2/run_phase2_postfix_check.py` | text references `research/trials.csv` | text references `research/trials.parquet` | doc-only |
| `research/phase3/run_phase3_models.py` | import `TRIALS_CSV`; `append_p3_trials_csv` (csv.writer); line count | import `TRIALS_PARQUET`; `append_trials_rows`; `count_trials_rows`; print updated | trials schema |
| `research/phase3/verify_phase3.py` | `TRIALS_CSV` imported from edges; csv.DictReader expecting 2,511 rows | `TRIALS_PARQUET`; `pd.read_parquet` scoped to Phase 3-close phases (`phase2_*` + `phase3_stage1` = 2,511) | audit scope = phase close |
| `research/phase4/run_phase4_portfolio.py` | import `TRIALS_CSV`; `csv.DictReader(TRIALS_CSV...)`; `csv.DictWriter` append | import `TRIALS_PARQUET`; `pd.read_parquet(...).to_dict("records")`; `count_trials_rows`/`append_trials_rows` | trials schema |
| `research/phase4/verify_phase4.py` | `TRIALS_CSV`; `csv.DictReader` on trials | `TRIALS_PARQUET`; `pd.read_parquet` scoped to Phase 4-close phases (`2,997` rows incl. `phase4_portfolio`) | audit scope = phase close |
| `research/phase4b/run_phase4b_leverage_rr.py` | import `TRIALS_CSV`; `csv.DictReader`; `csv.DictWriter` append | import `TRIALS_PARQUET`; `pd.read_parquet`; `count_trials_rows`/`append_trials_rows` | trials schema (378 rows appended: 2,997 -> 3,375) |
| `research/phase4b/verify_phase4b.py` | (new file, Parquet-native) asserts `trials.csv` absent, `trials.parquet` present & schema/rows | unchanged by migration (its `TRIALS_CSV` constant only checks CSV absence) | n/a |
| `research/pipeline/synthetic.py` | comment `research/phase0/symbol_feasibility.csv` | comment `research/phase0/symbol_feasibility.parquet` | n/a |
| `research/phase0/run_census.py` / `verify_phase0.py` zip-CSV readers | `zf.namelist()` `.csv` members inside raw Binance zips | unchanged (raw zips are CSV-bearing source of truth) | n/a |

## 4. SHA-256 Lock & Embedded Hash Reference Inventory

| Lock file | Target document | Old SHA-256 | New SHA-256 |
| --- | --- | --- | --- |
| `research/phase1/phase1_preregistration.sha256` | `phase1_preregistration.md` | `32FE039393776D6BFF3A0E69CAC8EAC707283B01930FCC83FF2A63471D336361` | `DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520` |
| `research/phase2/phase2_preregistration.sha256` | `phase2_preregistration.md` | `6F7589F3092CDBC31A3F4168063E98393A016DED10343E7863BF857B85310655` | `EE2BC90DAD5EA8085E7D9E137354BABD22412E2CD1380B5A40E6C2AFE7CD9E2B` |
| `research/phase2/phase2_round2_prereg.sha256` | `phase2_round2_prereg.md` | `2E170889D824A7DEF4D13857989F374C4A046848E77CF3E649D342CAF55B2293` | `5DB65C34CC875B7D2F711E5E93AA030C82BC94FDACB34DAA94196276399CAE7F` |
| `research/phase2/phase2_round3_prereg.sha256` | `phase2_round3_prereg.md` | `BD76F1FB3D35A76CE1BAEE47ADD5BFD0682B1CC2F96F6FD5DA235BA89D32E966` | `1EC5B253C33793C9DF311D8CE1DE122EC869A0363C3761AED201CB8F54806C65` |
| `research/phase3/phase3_preregistration.sha256` | `phase3_preregistration.md` | `DAB8B055C90D6F294DF8148061321815626247AA2F329AAEBD59BF551942DA7F` | `421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C` |
| `research/phase4/phase4_preregistration.sha256` | `phase4_preregistration.md` | `F35843B44F361E4EF8F227908461D9DC71FA83A4DB4539723D82424B936CF9C4` | `ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712` |
| `research/phase4b/phase4b_preregistration.sha256` | `phase4b_preregistration.md` | `909B90A98A1F482386AC5FD40F0C3D6B1ADE3EFFC8BC2B278BA9F1D8905B66A9` | `14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7` |
| `research/phase5/final_test_spec.sha256` | `final_test_spec.md` | `F0407649F8B9EF46FBEAA0FF034E9D204FBC7BD9D61615BF48FDF6A170A7B151` | `DCBB73423127A5F531488365392C2CC4C122B2F843992E815A9413267B12BA76` |

Embedded hash references updated to the new digests (old->new replacement, no numeric/verdict change):
- Scripts/constants: `research/phase1/reproduce_phase1.py` (`EXPECTED_SHA256`), `research/phase2/run_phase2_round2.py` (`PREREG_R2_EXPECTED_SHA256`), `research/phase2/run_phase2_round3.py` (`PREREG_R3_EXPECTED_SHA256`), `research/phase3/run_phase3_models.py` (docstring), `research/phase3/verify_phase3.py` (`EXPECTED_PREREG_SHA`, docstring `DAB8B055...`→`421533AD...`), `research/phase4/verify_phase4.py` (`EXPECTED_PREREG_SHA`), `research/phase4b/verify_phase4b.py` (`EXPECTED_PREREG_SHA`).
- Locked results JSON metadata fields `prereg_sha256`: `research/phase2/phase2_round2_results.json`, `research/phase2/phase2_round3_results.json`, `research/phase3/phase3_stage1_results.json`, `research/phase4/phase4_results.json`, `research/phase4b/phase4b_results.json` (metadata only; result numbers unchanged).
- Docs quoting hashes: `docs/DECISIONS.md`, `docs/SYSTEM_DESIGN.md`, `research/phase1/attempt_log.md`, `research/phase1/red_team_review.md`, `research/phase1/reproduction_report.md`, `research/phase2/dataset_integrity_check.md`, `research/phase2/phase2_round2_report.md`, `research/phase2/phase2_round3_report.md`, `research/phase2/red_team_review.md`, `research/phase2/verification_report.md`, `research/phase3/phase3_stage1_report.md`, `research/phase3/red_team_review.md`, `research/phase3/verification_report.md`, `research/phase4/phase4_report.md`, `research/phase4/red_team_review.md`, `research/phase4/verification_report.md`, `research/phase5/final_test_spec.md`; abbreviated prefixes (`6F7589F3...`, `2E170889...`, `BD76F1FB...`, `DAB8B055...`, `F35843B4...`, `32FE0393...1D336361`) updated to the new equivalents.
- All `8/8` lock files match their targets after update (`measured`).

## 5. Documentation Reference Inventory

All docs (40 `.md` files) referencing migrated artifact names now use the `.parquet` names (`trials.parquet`, `symbol_feasibility.parquet`, `account_comparison.parquet`, `monthly_census.parquet`, `delisted_frozen_audit.parquet`, `funding_interval_audit.parquet`, `oi_coverage.parquet`, `one_minute_coverage_audit.parquet`):

- `docs/`: `DECISIONS.md`, `EVIDENCE.md`, `RED_TEAM.md`, `SYSTEM_DESIGN.md`
- `research/phase0/`: `account_100_feasibility.md`, `census_report.md`, `phase0_preregistration.md`, `red_team_review.md`, `verification_report.md` (+ `verification_report.md` check id `4a.census_parquet_columns`)
- `research/phase1/`: `phase1_preregistration.md`, `red_team_review.md`, `reproduction_report.md`
- `research/phase2/`: `arxiv_literature_review.md`, `one_minute_coverage_audit.md`, `phase2_postfix_report.md`, `phase2_preregistration.md`, `phase2_round1_report.md`, `phase2_round2_arxiv.md`, `phase2_round2_prereg.md`, `phase2_round2_report.md`, `phase2_round3_prereg.md`, `phase2_round3_report.md`, `red_team_review.md`, `verification_report.md`
- `research/phase3/`: `arxiv_ml_notes.md`, `phase3_preregistration.md`, `phase3_stage1_report.md`, `red_team_review.md`, `verification_report.md`
- `research/phase4/`: `phase4_preregistration.md`, `phase4_report.md`, `red_team_review.md`, `verification_report.md`
- `research/phase4b/`: `arxiv_stop_leverage.md`, `phase4b_preregistration.md`, `phase4b_report.md`, `red_team_review.md`, `verification_report.md`
- `research/phase5/`: `final_test_spec.md`
- `research/round1/`: `statistician.md`

Remaining `.csv` mentions in docs/code are intentionally non-stale: migration-history statements (e.g. `trials.csv absent`, old->new hash table), the pre-migration `.csv` descriptions in `decisions`/`evidence`, raw zip-internal CSV member checks, and synthetic test fixture names.

## 6. Verification Summary (`measured`)

- `pytest -q -p no:cacheprovider research/phase1`: **`117 passed / 0 failed`** (`105` before the artifact-parity tests + `12` new `test_parquet_artifacts.py`).
- `research/phase0/verify_phase0.py`: `26 PASS / 0 FAIL / 1 INFO`.
- `research/phase3/verify_phase3.py`: `32 PASS / 0 FAIL / 0 WARN`.
- `research/phase4/verify_phase4.py`: `26 PASS / 0 FAIL / 1 WARN`.
- `research/phase2/verify_phase2.py` full run: `38 PASS / 7 FAIL (45 total)` — the `7` FAILs are the **pre-existing post-lock provenance drift** (`RT-P2-*` patches at `13:26` modified Phase 2 `.py` files and `13:29` `hourly_panel.parquet` after R1/R2/R3 JSONs were frozen at `12:42`/`13:04`/`13:20`), documented in `research/phase2/verification_report.md` §2–§4 with matching measured values (`var_sr` K=117 calc `8.5421e-5` vs JSON `8.5979e-5`, `K_eff_all` `6.0510` vs `6.052`, `8` DSR mismatches >1e-4, `23` endpoint Net PnL mismatches >$0.02); unchanged by the migration. All migration-scope checks PASS (check 1 prereg locks `5/5`, check 2 Parquet trials audit `8/8`, check 3 `12/12`, check 5 `12/12`, check 4a exit `0`).
- Seal guard: `assert_unsealed` pre-cutoff allowed, cutoff blocked `2/2`; `0` rows `>= 2023-12-18 00:00 UTC` in `307/307` cache files.
- Raw `data/cache/**` zips (excl. new `parquet/`) modified after goal start: `0`; `data/unsealed_panel/*.parquet` mtimes unchanged (`2026-12-25 13:29:36`).
- `research/`: `0` CSV files; `8` Parquet artifacts; `trials.parquet` `3,375` rows x `15` cols, `0` duplicate keys (378 Phase 4B rows appended via the migrated helper after migration).
