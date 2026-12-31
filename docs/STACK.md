# STACK TERKUNCI DAN KEPUTUSAN ARSITEKTUR

> STATUS: DRAF otomatis oleh agen, belum dikonfirmasi manusia.

> Lokasi di repo: `docs/STACK.md` (di-commit ke git).
> Dibaca oleh semua agen (BE, FE, CI, Security Auditor, AI).
> **Agen dilarang mengedit file ini.** Perubahan hanya lewat PR yang disetujui manusia.
> Placeholder `{{...}}` harus diisi. Agen tidak boleh menebak nilai yang masih kosong.
> Hapus baris panduan (yang diawali `>`) setelah diisi bila ingin lebih ringkas.

Terakhir diperbarui: 2026-12-31 | Pemilik: {{nama/tim}}

---

## 1. STACK TERKUNCI

### 1.1 Backend / Runtime Python & ML

| Komponen | Pilihan & versi | Catatan |
|---|---|---|
| Bahasa | Python 3.12 (CPython 3.12.16 via `uv 0.13.9`, `.python-version = 3.12`) | Build backend: `hatchling`; package layout: `src/dynamic_lora_safety_alignment` |
| Framework HTTP | TIDAK ADA | Proyek riset ML/Python lokal; bukan layanan web |
| Database | TIDAK ADA | |
| ORM / query builder | TIDAK ADA | |
| Tool migration | TIDAK ADA | |
| Validasi input | TIDAK ADA | |
| Auth, JWT, hashing | TIDAK ADA | |
| Logging | TIDAK ADA | Standar yang diinginkan: {{...}} |
| Cache / queue | TIDAK ADA | |
| Library ML/LLM inti | `torch 2.14.1+cu126`, `numpy 2.6.0`, `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `datasets 5.2.0`, `safetensors 0.8.0`, `pyyaml 6.0.5`, `scikit-learn 1.10.0` | Sumber `torch`: indeks `pytorch-cu126` (`explicit = true`) di `pyproject.toml`; versi terkunci di `uv.lock` |
| Test | `pytest 9.2.0` | `testpaths = ["tests"]` |
| Lint / format | `ruff 0.17.8`, `mypy 2.5.0` | `ruff`: target `py312`, `line-length = 100`, `select = ["E", "F", "I", "UP", "B"]`; `mypy`: `strict = true` |
| SAST / dependency audit | TIDAK ADA | |

### 1.2 Frontend

| Komponen | Pilihan & versi | Catatan |
|---|---|---|
| Framework / bahasa | TIDAK ADA | |
| Router | TIDAK ADA | |
| Data fetching / cache server state | TIDAK ADA | |
| State global | TIDAK ADA | |
| Form + validasi | TIDAK ADA | |
| Styling / design system | TIDAK ADA | |
| HTTP client | TIDAK ADA | |
| Generator tipe API | TIDAK ADA | |
| Mock jaringan | TIDAK ADA | |
| i18n | TIDAK ADA | |
| Test | TIDAK ADA | |
| E2E | TIDAK ADA | |
| Lint / format | TIDAK ADA | |

### 1.3 Infra dan CI

| Komponen | Pilihan | Catatan |
|---|---|---|
| CI | TIDAK ADA | Belum ada `.github/workflows/**` |
| Container | TIDAK ADA | |
| Hosting / deploy | TIDAK ADA | Hardware lokal terverifikasi: `NVIDIA GeForce RTX 3050 Laptop GPU`, `4096 MiB` VRAM, driver `617.14`, CUDA `12.6` (`torch.cuda.is_available() == True`) |

---

## 2. KEPUTUSAN ARSITEKTUR TERKUNCI

> Bagian ini mencegah agen menebak hal yang sama dengan jawaban berbeda.

| Keputusan | Pilihan | Catatan |
|---|---|---|
| Model autentikasi | TIDAK ADA | |
| Mekanisme CSRF | TIDAK ADA | |
| Refresh token | TIDAK ADA | |
| Tenancy | TIDAK ADA | |
| Format ID | {{...}} | |
| Representasi uang | TIDAK ADA | |
| Representasi waktu | {{...}} | |
| Bentuk error API | TIDAK ADA | |
| Gaya pagination | TIDAK ADA | |
| Versioning API | TIDAK ADA | |
| Skema versi rilis | `vMAJOR.MINOR.PATCH` (SemVer, awalan `v`) | Pola: `^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$`; tag annotated, tidak pernah dipindah/dihapus/dipakai ulang |
| Kebijakan pra-1.0 (`v0.x.y`) | {{breaking boleh di MINOR \| tetap SemVer ketat}} | |
| Sumber versi | `pyproject.toml` (`[project].version`, saat ini `0.1.0`) + tag git | Hanya diubah di PR `release/vX.Y.Z` |
| Konvensi commit/judul PR | Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`, `ci`; `!` = breaking) | Bahasa Inggris; atomic per tahap |
| Format changelog | {{Keep a Changelog \| dikelompokkan: Breaking, Fitur, Perbaikan, Keamanan}} | `CHANGELOG.md` belum dibuat |
| Hubungan versi API dan versi rilis | TIDAK ADA | |
| Kompatibilitas migration | TIDAK ADA | |
| Idempotensi | TIDAK ADA | |
| Soft delete | TIDAK ADA | |
| Base LLM, dataset safety alignment, tracker eksperimen, & ambang run mahal | {{...}} | Belum diputuskan manusia |

---

## 3. DILARANG

> Daftar awal di bawah berlaku umum. Hapus yang tidak relevan dan tambahkan yang khas stack Anda.

**Umum**
- Mengganti atau menambah komponen stack di bagian 1 tanpa persetujuan
- Secret, kredensial, atau kunci API di kode, fixture, contoh, atau log
- Query SQL dengan penyambungan/interpolasi string dari input
- Mem-bind request langsung ke model DB; menerima `role`/`tenant_id`/`owner_id`/`price` dari klien
- Float untuk nilai uang
- Migration tanpa `down`, atau operasi destruktif tanpa persetujuan manusia
- Auto-migrate ORM terhadap database bersama/produksi
- Menonaktifkan test, melonggarkan lint/typecheck, atau `skip` agar pipeline hijau
- Token akses/refresh di `localStorage`/`sessionStorage` (kecuali keputusan eksplisit tercatat di bagian 2)
- `dangerouslySetInnerHTML` / `v-html` / `innerHTML` dengan data tak tepercaya
- Variabel lingkungan berawalan publik (`VITE_*`, `NEXT_PUBLIC_*`, `REACT_APP_*`) berisi secret
- Menambah library UI kit atau library state kedua
- Push langsung ke `main`; rewrite history git

**Khas stack ini**
- Meng-commit `.venv/`, `state/`, `.env`, `.env.*`, bobot/checkpoint ML (`*.pt`, `*.pth`, `*.bin`, `*.safetensors`, `*.ckpt`), `checkpoints/`, `data/raw/`, `outputs/`, dan `logs/` (diatur di `.gitignore`)
- Commit atau push otomatis sebelum ACC manusia (`WORK_MODE: solo` di `AGENTS.md`)
- Mengubah sumber wheel `torch` di `pyproject.toml` atau meng-upgrade versi mayor library inti (`torch`, `transformers`, `peft`, dll.) tanpa persetujuan manusia

---

## 4. COMMANDS

> Dipakai oleh agen apa adanya. Kosongkan yang memang tidak ada dan tulis `TIDAK ADA`.
> Perintah harus dapat dijalankan dari root repo atau tuliskan `cd` yang diperlukan.
> Perintah **tidak boleh mengubah state bersama** (tidak menyentuh produksi).

### 4.1 Python / ML (Backend slot)

```
CMD_TEST_UNIT    : uv run pytest -v
CMD_TEST_INTEG   : TIDAK ADA
CMD_LINT         : uv run ruff check .
CMD_TYPECHECK    : uv run mypy src
CMD_CONTRACT     : TIDAK ADA
CMD_MIGRATE_UP   : TIDAK ADA
CMD_MIGRATE_DOWN : TIDAK ADA
CMD_SAST_LOKAL   : TIDAK ADA
CMD_DEP_AUDIT    : TIDAK ADA
CMD_SECRET_SCAN  : TIDAK ADA
```

### 4.2 Frontend

```
CMD_FE_TEST       : TIDAK ADA
CMD_FE_LINT       : TIDAK ADA
CMD_FE_TYPECHECK  : TIDAK ADA
CMD_FE_BUILD      : TIDAK ADA
CMD_FE_GEN_CLIENT : TIDAK ADA
CMD_FE_MOCK       : TIDAK ADA
CMD_FE_A11Y       : TIDAK ADA
CMD_FE_DEP_AUDIT  : TIDAK ADA
```

### 4.3 CI (rujukan untuk agen CI)

```
CMD_CI_LOCAL_REPRO : uv run ruff check . && uv run mypy src && uv run pytest -v
```

---

## 5. POLA REFERENSI (tiru ini, jangan menyimpulkan dari banyak file)

> Tunjuk **satu** file contoh yang dianggap standar emas untuk tiap lapisan.

| Lapisan | File contoh |
|---|---|
| Utilitas / modul Python inti | `src/dynamic_lora_safety_alignment/utils.py` |
| Test unit / smoke offline | `tests/test_smoke.py` |
| BE handler / service / repository / migration | TIDAK ADA |
| FE komponen / hook / test | TIDAK ADA |

---

## 6. DESIGN SYSTEM, ANGGARAN, DAN TARGET (Frontend)

| Hal | Nilai |
|---|---|
| Lokasi token (warna/spasi/tipografi) | TIDAK ADA |
| Lokasi komponen dasar | TIDAK ADA |
| Anggaran bundle awal (gzip) | TIDAK ADA |
| Anggaran per-rute | TIDAK ADA |
| Target Web Vitals | TIDAK ADA |
| Browser didukung | TIDAK ADA |
| Target aksesibilitas | TIDAK ADA |
| Source map produksi | TIDAK ADA |

---

## 7. KEBIJAKAN DEPENDENCY BARU

1. Cari dulu di manifest dan kode: apakah kebutuhan sudah terpenuhi oleh yang ada?
2. Alasan tertulis di handoff: masalah yang diselesaikan dan alternatif yang dipertimbangkan.
3. Periksa: lisensi ({{daftar lisensi yang diizinkan}}), aktivitas pemeliharaan, jumlah dependensi transitif, ukuran bundle (FE), riwayat kerentanan.
4. Jalankan `CMD_DEP_AUDIT` (saat tersedia) dan lampirkan ringkasannya.
5. Pin versi; `uv.lock` ikut di-commit.
6. Tandai `AUDIT: DIPERLUKAN` pada handoff.
7. Upgrade versi mayor bukan wewenang agen fitur.

---

## 8. BATAS LINGKUNGAN BAGI AGEN

| Lingkungan | Boleh? |
|---|---|
| Lokal / test (GPU lokal RTX 3050 Laptop 4096 MiB VRAM, offline test) | Ya |
| Staging | TIDAK ADA |
| Produksi | **Tidak pernah** (tanpa baca data, tanpa migration, tanpa deploy) |
| Panggilan ke layanan pihak ketiga nyata / API berbayar | Tidak, tanpa konfirmasi manusia |

---

## 9. RIWAYAT KEPUTUSAN (ADR singkat)

| Tanggal | Keputusan | Alasan | Disetujui oleh |
|---|---|---|---|
| {{YYYY-MM-DD}} | {{...}} | {{...}} | {{...}} |
