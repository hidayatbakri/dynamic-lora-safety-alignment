# REPO MAP

> STATUS: DRAF otomatis oleh agen, belum dikonfirmasi manusia.

> Lokasi di repo: `docs/REPO_MAP.md` (di-commit ke git). Dibaca semua agen **sebelum** menjelajah repo.
> Dijaga ringkas (< ~150 baris). Pemeliharaan: manusia atau agen atas permintaan; perubahan lewat PR.
> Isi `{{...}}`. Agen tidak boleh menebak nilai yang masih kosong.

Terakhir diperbarui: 2026-12-31

---

## 1. STRUKTUR TINGKAT ATAS

```
src/dynamic_lora_safety_alignment/   # paket Python inti (__init__.py, utils.py)
configs/                             # placeholder konfigurasi eksperimen (.gitkeep)
scripts/                             # placeholder skrip (.gitkeep)
tests/                               # smoke test offline (test_smoke.py)
docs/                                # STACK.md, REPO_MAP.md, AGENT_NOTES_AI.md
.gemini/agents/                      # definisi agen lokal (ai_engineer_2.md)
pyproject.toml                       # manifest proyek, dependensi, ruff/mypy/pytest
uv.lock                              # lockfile uv (hasil generate)
.python-version                      # pin Python 3.12
.gitignore                           # abaikan .venv/, state/, checkpoint, outputs, logs
AGENTS.md                            # konfigurasi lokal (WORK_MODE: solo)
```

## 2. ENTRY POINT

| Komponen | Entry point | Catatan |
|---|---|---|
| Paket Python | `src/dynamic_lora_safety_alignment/__init__.py` | Ekspor `get_device_info`, `seed_everything` |
| Utilitas inti | `src/dynamic_lora_safety_alignment/utils.py` | Helper RNG deterministik & inspeksi CUDA |
| Smoke test | `tests/test_smoke.py` | Verifikasi import inti, determinisme, metadata device |
| Server / Routing / FE | TIDAK ADA | Proyek riset ML/Python lokal |

## 3. KONVENSI

- Struktur paket: `src/` layout (`src/dynamic_lora_safety_alignment/`), konfigurasi terpisah di `configs/`
- Penamaan file dan test: modul `snake_case.py`, test `tests/test_*.py`
- Standar kualitas: `ruff` (`E`, `F`, `I`, `UP`, `B`, `line-length = 100`), `mypy --strict`, `pytest` offline & deterministik
- Pola referensi per lapisan: lihat `docs/STACK.md` bagian POLA REFERENSI

## 4. KEPEMILIKAN

| Path | Pemilik |
|---|---|
| `src/**`, `configs/**`, `scripts/**`, `tests/**` | `ai_engineer` / `ai_engineer_2` (batas file/modul non-overlapping saat paralel) |
| `docs/handoff/<task-id>/**` | Agen pembuat handoff |
| `docs/audit/**` | Security Auditor |
| `docs/STACK.md`, `docs/REPO_MAP.md`, `docs/AGENT_NOTES_AI.md`, `AGENTS.md` | Manusia (perubahan lewat PR) |
| `.gemini/agents/**` | Manusia / konfigurasi agen lokal |

---

## 5. DAFTAR KHUSUS (dirujuk agen)

### 5.1 CI_CONFIG_FILES
File konfigurasi yang **boleh diubah agen CI** walau berada di luar `.github/`. Pemiliknya diberi tahu lewat handoff.

```
pyproject.toml
.python-version
```

### 5.2 SENSITIVE_PATHS
Perubahan pada path ini **memicu Security Auditor** (`[DIFF]`) secara otomatis.

```
pyproject.toml        # manifest dependency & indeks paket
uv.lock               # lockfile dependency
.env                  # secret lokal (diabaikan git)
.env.*                # secret lokal (diabaikan git)
```
Kata kunci pemicu tambahan pada handoff: `AUDIT: DIPERLUKAN`.

### 5.3 VERSION_FILES
Berkas yang memuat versi rilis. **Hanya diubah di PR `release/vX.Y.Z`** oleh agen CI, bersama `CHANGELOG.md`.

```
pyproject.toml  ([project].version, saat ini 0.1.0)
CHANGELOG.md    (belum dibuat)
```

### 5.4 BERKAS HASIL GENERATE (tidak dibaca, tidak di-merge manual)
```
uv.lock   # regenerasi lewat `uv sync` / `uv lock`
```

---

## 6. HAL YANG PERLU DIKETAHUI AGEN

- Cara menjalankan lokal dan test: lihat `docs/STACK.md` bagian COMMANDS.
- Lingkungan yang boleh disentuh agen: lokal/test (lihat `docs/STACK.md` bagian 8).
- Hardware lokal terverifikasi: `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM, driver `617.14`, CUDA `12.6`).
- Mode kerja lokal: `WORK_MODE: solo` di `AGENTS.md` (review lokal via `git status`/`git diff` sebelum commit/push).
- Area rawan/utang teknis yang diketahui: {{belum dicatat; akan diisi setelah desain eksperimen diputuskan}}
- Layanan eksternal dan mock/sandbox-nya: TIDAK ADA
