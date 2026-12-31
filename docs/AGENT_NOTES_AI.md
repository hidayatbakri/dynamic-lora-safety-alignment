# AGENT NOTES (AI)

Batas: maks. 120 baris. Entri maks. 3 baris. Kode menang atas catatan.
Format: `- [F-001 | tanggal | bukti: path:baris atau perintah atau run-id → hasil] teks`
Perubahan hanya lewat commit `docs(notes)` dalam PR yang disetujui manusia.
Angka hasil eksperimen disimpan di tracker/handoff, bukan di sini.

## FAKTA TERVERIFIKASI
- [F-001 | 2026-12-31 | bukti: `uv sync` → 68 paket terpasang; `uv.lock`] Python `3.12.16` via `uv 0.13.9` dengan library inti: `torch==2.14.1+cu126`, `transformers==5.27.1`, `peft==0.22.0`, `accelerate==1.16.0`, `datasets==5.2.0`, `safetensors==0.8.0`, `numpy==2.6.0`, `scikit-learn==1.10.0`, `pyyaml==6.0.5`.
- [F-002 | 2026-12-31 | bukti: `nvidia-smi` & import `torch` → `cuda: True`] GPU lokal `NVIDIA GeForce RTX 3050 Laptop GPU`, `4096 MiB` VRAM, driver `617.14`, kompatibel dengan wheel `torch` indeks `pytorch-cu126`.
- [F-003 | 2026-12-31 | bukti: `uv run ruff check .`, `uv run mypy src`, `uv run pytest -v` → semua exit 0] Gerbang kualitas dasar lulus (`ruff`: All checks passed, `mypy`: 2 source files strict clean, `pytest`: 3/3 passed offline).
- [F-004 | 2026-12-31 | bukti: `AGENTS.md:L1-L3`] `WORK_MODE: solo` aktif di repo ini; dilarang `git commit`/`git push` sebelum review lokal dan ACC manusia.

## KESALAHAN & PENCEGAHAN
(format: gejala → akar → aturan pencegahan)
- [K-001 | 2026-12-31 | bukti: `uv sync` warning] Warning `Failed to hardlink files; falling back to full copy` → cache `uv` dan direktori proyek `D:` berada pada filesystem berbeda → perlakukan non-fatal atau jalankan dengan `UV_LINK_MODE=copy`.
- [K-002 | 2026-12-31 | bukti: verifikasi CUDA/pytest Tahap 1] Cold-start import `torch` CUDA di Windows memakan ~60–90 detik pada pemanggilan pertama → inisialisasi/scan DLL CUDA oleh OS/antivirus → beri waktu cukup dan jangan batalkan test terlalu cepat.
- [K-003 | 2026-12-31 | bukti: `uv run mypy src` note] Catatan `unused section(s)` untuk `[[tool.mypy.overrides]]` → paket ML belum diimpor di `src/` → normal pada tahap scaffold; jangan hapus override sebelum modul ML ditambahkan.

## POLA REFERENSI
- [P-001 | 2026-12-31 | bukti: `src/dynamic_lora_safety_alignment/utils.py:L1-L33`] Acuan modul utilitas Python ber-type-hint ketat (`from __future__ import annotations`, lolos `mypy --strict`).
- [P-002 | 2026-12-31 | bukti: `tests/test_smoke.py:L1-L86`] Acuan smoke test deterministik offline (tanpa akses jaringan).

## ASUMSI & PERTANYAAN TERBUKA
(belum fakta; jangan dijadikan dasar keputusan tanpa verifikasi)
- [A-001 | 2026-12-31 | bukti: `docs/STACK.md`] Base LLM, dataset safety alignment, tracker eksperimen, dan ambang konfirmasi run mahal untuk batas VRAM `4096 MiB` belum diputuskan manusia.
- [A-002 | 2026-12-31 | bukti: `docs/STACK.md`, `docs/REPO_MAP.md`] Kedua dokumen masih berstatus `DRAF` otomatis dan menunggu konfirmasi manusia sebelum dianggap terkunci.
