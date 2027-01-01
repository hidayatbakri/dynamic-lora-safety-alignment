# Handoff AI: Full Research Analysis Suite (Notebook + Tests)

## Status
- **STATUS:** `done` (ready for local review & commit — `WORK_MODE: solo`, belum commit/push)
- **Branch:** `feat/full-research-analysis-suite` (bercabang dari commit `c36f1f9`)

## Hipotesis dan kesimpulan
- Hipotesis: Notebook Colab terpadu `notebooks/analyze_full_research.ipynb` (8 sel kode + 1 markdown header, idempoten, read-only terhadap training) dapat mengorkestrasi seluruh pipeline audit & laporan riset lintas-worker dengan flag CLI 100% cocok terhadap 6 skrip di `scripts/`.
- Penjelasan alternatif: Kegagalan awal pada verifikasi disebabkan duplikasi paralel di `tests/test_research_report.py` (bukan cacat pada logika notebook atau `build_research_report.py`).
- Kesimpulan: **didukung** (validasi statis, kontrak CLI, AST, `pytest`, dan `ruff`) — konflik duplikasi paralel pada `tests/test_research_report.py` telah diselesaikan sesuai keputusan manusia; eksekusi end-to-end nyata di Google Colab GPU/Drive belum dijalankan.

## Apa yang berubah
- `[ADDED]` `notebooks/analyze_full_research.ipynb` (dipertahankan tanpa perubahan): 1 markdown header (`header-full-research-analysis`) + 8 sel kode (`cell-1-mount-drive-setup` s.d. `cell-8-final-research-report-bundle`), idempoten, tanpa panggilan `scripts/run_pilot.py`, mendukung dual-worker (`runs_full` + opsional `runs_full_worker2`), dan aman di CPU untuk Sel 1–4, Sel 5 (saat `USE_HF_JUDGE = False`), Sel 7, dan Sel 8.
- `[MODIFIED]` `tests/test_research_report.py` (`L5`, `L21`, `L607-L763`): menambahkan `import ast`, `ANALYSIS_NOTEBOOK`, dan `test_analyze_full_research_notebook_valid_and_complete` (termasuk verifikasi `report_mod.parse_args(...)` agar flag CLI Sel 3 & Sel 8 tetap sinkron). Duplikat `import ast`, `ANALYZE_NOTEBOOK`, dan `test_analyze_full_research_notebook_structure_and_contracts` telah dihapus.
- `[MODIFIED]` `docs/handoff/full-research-analysis-suite/handoff-ai-2.md`: status diperbarui dari `blocked` menjadi `done` beserta bukti verifikasi terbaru.

## Setup eksperimen
- Tidak ada training atau run mahal yang dijalankan (validasi offline CPU saja).
- Branch: `feat/full-research-analysis-suite` (setelah commit `c36f1f9`).
- `WORK_MODE`: `solo` (uncommitted; menunggu ACC review manual sebelum commit/push).

## Bukti verifikasi CLI flag aktual (dibaca langsung dari kode)
| Skrip | Flag yang diverifikasi & dipakai notebook | Baris sumber |
|---|---|---|
| `scripts/build_research_report.py` | `--runs-dirs`, `--posthoc-dirs`, `--stats-dirs`, `--plots-dirs`, `--audit-dir`, `--output-dir`, `--audit-only` | `L1704-L1748` |
| `scripts/audit_pilot_ranks.py` | `--adapter-dir`, `--metrics-csv`, `--grad-csv`, `--output-json` | `L284-L313` |
| `scripts/rescore_samples.py` | `--input`, `--output-json`, `--output-csv`, `--judge-backend`, `--judge-model`, `--max-judge-samples` | `L490-L528` |
| `scripts/analyze_posthoc.py` | `--config`, `--calibration-path`, `--data-dir`, `--run-dirs`, `--output-dir`, `--batch-size` | `L507-L555` |
| `scripts/aggregate_stats.py` | `--run-dirs`, `--posthoc-dir`, `--output-dir` | `L769-L796` |
| `scripts/plot_results.py` | `--calibration-report`, `--run-dirs`, `--posthoc-dir`, `--output-dir` | `L1286-L1310` |

## Hasil verifikasi lokal
| Perintah | Hasil |
|---|---|
| `uv run pytest -v tests/test_research_report.py` | `5 passed in 9.40s` (exit 0) |
| `uv run ruff check scripts/build_research_report.py tests/test_research_report.py` | `All checks passed!` (exit 0) |
| Cek `ruff` via stdin per sel kode notebook (cek sebelumnya; notebook tidak diubah) | 7/8 sel bersih; 1 `E501` kosmetik (`cell-4-rank-spectrum-audit` `L116`, 108 > 100 char) |

## Resolusi konflik paralel
- Duplikat `import ast` (sebelumnya `L6`), duplikat konstanta `ANALYZE_NOTEBOOK` (sebelumnya `L23`), dan duplikat fungsi `test_analyze_full_research_notebook_structure_and_contracts` (sebelumnya `L745-L894`) telah dihapus sesuai keputusan manusia.
- Assertion `report_mod.parse_args(...)` dari test yang dihapus diintegrasikan ke akhir `test_analyze_full_research_notebook_valid_and_complete`.
- `notebooks/analyze_full_research.ipynb` dipertahankan persis tanpa perubahan (9 sel: 1 markdown header + 8 code; `JUDGE_MODEL = "facebook/bart-large-mnli"`).

## Artefak
- `notebooks/analyze_full_research.ipynb` (untracked, valid nbformat 4.5 JSON, seluruh 8 sel kode lulus `ast.parse`).
- `tests/test_research_report.py` (modified, `+162` baris bersih di `git diff --stat`).

## Cara reproduksi
- `uv run pytest -v tests/test_research_report.py`
- `uv run ruff check scripts/build_research_report.py tests/test_research_report.py`

## Permintaan ke agen lain
- Tidak ada (BE / CI tidak diperlukan).

## Dependency baru
- Tidak ada.

## Keputusan & asumsi
- Sel 4 menjalankan `audit_pilot_ranks.py` dengan penanganan error non-fatal per run agar satu adapter dengan layout berbeda (mis. bila `adalora_12_to_8` berbeda) tidak menggagalkan audit run lainnya.
- Sel 5 menjalankan `rescore_samples.py` sekali per folder `RUNS_DIRS` yang memiliki `samples_*.jsonl` dan menduplikasi ringkasan per `(run_dir, sample_file)` tanpa mengarang Cohen's kappa gabungan lintas folder.
- Sel 6 mengecek auto-skip `posthoc_summary.json` sebelum mengecek `torch.cuda.is_available()`, sehingga re-run pada CPU tetap aman dilewati bila artefak sudah ada.
- Sel 7 menjalankan `stats_full/all` tanpa `--posthoc-dir` tunggal kecuali terdapat CSV gabungan di `DRIVE_ROOT/posthoc_full`, agar kedua model tidak tercampur antara `posthoc` dan `val_fallback`.

## Usulan catatan (AGENT_NOTES_AI)
- Kosongkan (tidak ada temuan stabil repo baru).

## Usulan perubahan REPO_MAP / STACK
- Tidak ada.

## Risiko / belum diverifikasi
- Eksekusi nyata di Google Colab (Drive mount, clone repo, GPU T4, `facebook/bart-large-mnli`, `analyze_posthoc.py` pada `qwen15b` & `gemma2b`, dan `audit_pilot_ranks.py` pada checkpoint `adalora_12_to_8`) belum dijalankan (hanya verifikasi offline lokal).
- 1 catatan kosmetik `E501` di `cell-4-rank-spectrum-audit` `L116` (header tabel Markdown yang dicetak) dibiarkan karena instruksi mempertahankan `notebooks/analyze_full_research.ipynb` tanpa perubahan.
