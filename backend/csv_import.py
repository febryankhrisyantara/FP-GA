import io
import re
import pandas as pd

from backend.common import MAX_SESI_PER_HARI

WEEKDAY_ALIASES = {
    "senin": "senin",
    "monday": "senin",
    "selasa": "selasa",
    "tuesday": "selasa",
    "rabu": "rabu",
    "wednesday": "rabu",
    "kamis": "kamis",
    "thursday": "kamis",
    "jumat": "jumat",
    "jum'at": "jumat",
    "friday": "jumat",
}

INDO_MONTH_MAP = {
    "januari": "jan",
    "februari": "feb",
    "maret": "mar",
    "april": "apr",
    "mei": "may",
    "juni": "jun",
    "juli": "jul",
    "agustus": "aug",
    "agu": "aug",
    "agt": "aug",
    "september": "sep",
    "oktober": "oct",
    "okt": "oct",
    "november": "nov",
    "nopember": "nov",
    "nop": "nov",
    "desember": "dec",
    "des": "dec",
}

EMPTY_TOKENS = {"", "-", "tidak ada", "none", "nihil", "nan", "n/a"}


def check_dosen_capacity(entry, current_unavailability, sessions, total_days_available):
    """Memeriksa apakah dosen masih memiliki cukup slot setelah menambahkan entry."""
    jml_bimbing = sum(1 for s in sessions if s["pembimbing"] == entry["kode"])
    blocked_slots = set()
    for u in current_unavailability + [entry]:
        if u["kode"] == entry["kode"]:
            if u["sesi"] is None:
                for s in range(1, MAX_SESI_PER_HARI + 1):
                    blocked_slots.add((u["hari"], s))
            else:
                blocked_slots.add((u["hari"], u["sesi"]))

    total_kapasitas = total_days_available * MAX_SESI_PER_HARI
    sisa_slot = total_kapasitas - len(blocked_slots)
    return sisa_slot >= jml_bimbing, jml_bimbing, sisa_slot


def _decode_csv(csv_bytes):
    if isinstance(csv_bytes, str):
        return csv_bytes
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return csv_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return csv_bytes.decode("utf-8", errors="replace")


def _resolve_dosen(raw_val, dosen_codes, kode_to_nama):
    text = str(raw_val).strip()
    if not text or text.lower() in EMPTY_TOKENS:
        return None, "Nama/kode dosen kosong."

    lower_text = text.lower()
    kode_lookup = {k.lower(): k for k in dosen_codes}
    nama_lookup = {v.strip().lower(): k for k, v in kode_to_nama.items()}
    combined_lookup = {f"{k} - {kode_to_nama[k]}".lower(): k for k in dosen_codes}

    if lower_text in kode_lookup:
        return kode_lookup[lower_text], None
    if lower_text in nama_lookup:
        return nama_lookup[lower_text], None
    if lower_text in combined_lookup:
        return combined_lookup[lower_text], None

    partial_matches = [
        k for k in dosen_codes
        if lower_text in kode_to_nama[k].lower()
    ]
    if len(partial_matches) == 1:
        return partial_matches[0], None
    if len(partial_matches) > 1:
        return None, f"Dosen '{text}' ambigu (cocok dengan {', '.join(partial_matches)})."

    return None, f"Dosen '{text}' tidak ditemukan dalam daftar dosen."


def _normalize_date_token(token):
    normalized = token.strip().lower()
    for indo, eng in INDO_MONTH_MAP.items():
        normalized = re.sub(rf"\b{indo}\b", eng, normalized)
    return normalized


def _resolve_days(raw_days, unique_dates):
    """Mengurai string hari tidak tersedia menjadi daftar nomor hari (1..N) dan daftar token tak valid."""
    if pd.isna(raw_days):
        return [], []

    text = str(raw_days).strip()
    if text.lower() in EMPTY_TOKENS:
        return [], []

    total_days = len(unique_dates)
    weekday_to_days = {}
    date_to_day = {}
    for idx in range(total_days):
        hari_ke = idx + 1
        hari_nm = str(unique_dates.iloc[idx]["hari"]).strip().lower().replace("'", "")
        weekday_to_days.setdefault(hari_nm, []).append(hari_ke)
        tgl = pd.to_datetime(unique_dates.iloc[idx]["tanggal"]).date()
        date_to_day[tgl] = hari_ke

    tokens = [t.strip() for t in re.split(r"[,;|\n]+", text) if t.strip()]
    resolved_days = []
    invalid_tokens = []

    for token in tokens:
        lower_tok = token.lower().replace("'", "")
        if lower_tok in EMPTY_TOKENS:
            continue

        if lower_tok in WEEKDAY_ALIASES:
            canonical_day = WEEKDAY_ALIASES[lower_tok]
            matched = weekday_to_days.get(canonical_day, [])
            if matched:
                resolved_days.extend(matched)
            else:
                invalid_tokens.append(token)
            continue

        day_match = re.match(r"^(?:hari\s*|h\s*)?(\d+)$", lower_tok)
        if day_match:
            hari_ke = int(day_match.group(1))
            if 1 <= hari_ke <= total_days:
                resolved_days.append(hari_ke)
            else:
                invalid_tokens.append(token)
            continue

        norm_date_str = _normalize_date_token(token)
        parsed_date = None
        dayfirst_order = (False,) if re.match(r"^\d{4}[-/]", norm_date_str) else (True, False)
        for dayfirst in dayfirst_order:
            try:
                parsed_date = pd.to_datetime(norm_date_str, dayfirst=dayfirst).date()
                break
            except (ValueError, TypeError):
                continue

        if parsed_date is not None and parsed_date in date_to_day:
            resolved_days.append(date_to_day[parsed_date])
        else:
            invalid_tokens.append(token)

    # Deduplicate preserving order
    unique_resolved = list(dict.fromkeys(resolved_days))
    return unique_resolved, invalid_tokens


def parse_unavailability_csv(
    csv_bytes,
    dosen_codes,
    kode_to_nama,
    unique_dates,
    sessions,
    existing_unavailability=None,
):
    """
    Mem-parsing file CSV batasan dosen dengan kolom:
    'No.', 'Dosen', 'Hari Tidak Tersedia'.
    """
    text = _decode_csv(csv_bytes)
    if not text.strip():
        return {
            "added": [],
            "skipped_duplicates": 0,
            "warnings": [],
            "errors": ["File CSV kosong."],
        }

    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    except Exception as exc:
        return {
            "added": [],
            "skipped_duplicates": 0,
            "warnings": [],
            "errors": [f"Gagal membaca CSV: {exc}"],
        }

    col_map = {str(c).strip().lower(): c for c in df.columns}
    dosen_col = col_map.get("dosen")
    hari_col = col_map.get("hari tidak tersedia")

    missing = []
    if dosen_col is None:
        missing.append("Dosen")
    if hari_col is None:
        missing.append("Hari Tidak Tersedia")

    if missing:
        return {
            "added": [],
            "skipped_duplicates": 0,
            "warnings": [],
            "errors": [
                f"Kolom wajib tidak ditemukan: {', '.join(missing)}. "
                "Pastikan CSV memiliki kolom 'No.', 'Dosen', dan 'Hari Tidak Tersedia'."
            ],
        }

    working_list = list(existing_unavailability or [])
    added = []
    skipped_duplicates = 0
    warnings = []
    total_days = len(unique_dates)

    for row_idx, row in df.iterrows():
        row_num = row_idx + 2  # Header di baris 1
        raw_dosen = row[dosen_col]
        if pd.isna(raw_dosen) or not str(raw_dosen).strip():
            continue

        kode, err = _resolve_dosen(raw_dosen, dosen_codes, kode_to_nama)
        if err:
            warnings.append(f"Baris {row_num}: {err}")
            continue

        days, invalid_tokens = _resolve_days(row[hari_col], unique_dates)
        if invalid_tokens:
            warnings.append(
                f"Baris {row_num} ({kode}): Hari tidak dikenali: {', '.join(invalid_tokens)}"
            )

        for hari_ke in days:
            entry = {"kode": kode, "hari": hari_ke, "sesi": None}
            if entry in working_list:
                skipped_duplicates += 1
                continue

            is_valid, jml_bimbing, sisa_slot = check_dosen_capacity(
                entry, working_list, sessions, total_days
            )
            if not is_valid:
                warnings.append(
                    f"Baris {row_num} ({kode}, Hari {hari_ke}): Ditolak karena dosen "
                    f"membimbing {jml_bimbing} sesi dan sisa slot tinggal {sisa_slot}."
                )
                continue

            working_list.append(entry)
            added.append(entry)

    return {
        "added": added,
        "skipped_duplicates": skipped_duplicates,
        "warnings": warnings,
        "errors": [],
    }


def build_csv_template(dosen_codes, kode_to_nama):
    """Membuat template CSV contoh dengan kolom No., Dosen, Hari Tidak Tersedia."""
    lines = ["No.,Dosen,Hari Tidak Tersedia"]
    for idx, kode in enumerate(dosen_codes, start=1):
        nama = kode_to_nama[kode].replace('"', '""')
        contoh_hari = '"Senin, Rabu"' if idx == 1 else ('"Hari 2, Hari 5"' if idx == 2 else '""')
        lines.append(f'{idx},"{nama}",{contoh_hari}')
    return ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
