from pathlib import Path
import math
import random
from datetime import datetime, timedelta
import pandas as pd

# ==============================================================================
# KONFIGURASI DATASET & ATURAN PENJADWALAN
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
FILE_DOSEN = BASE_DIR / "dosen_2.xlsx"
FILE_MAHASISWA = BASE_DIR / "mahasiswa_2.xlsx"
FILE_KELOMPOK = BASE_DIR / "kelompok_2.xlsx"
FILE_SLOT = BASE_DIR / "slot_waktu_2.xlsx"

MAX_SESI_PER_HARI = 4
JAM_MULAI_HARIAN = "08:00"
DURASI_KELOMPOK_MENIT = 90
DURASI_INDIVIDU_MENIT = 45

# Bobot Penalti (Hard Constraint jauh lebih besar dari Soft Constraint)
PENALTY_UNAVAILABLE = 100000.0     # Hard: Dosen bertugas saat tidak tersedia
PENALTY_OVER_DAILY_LIMIT = 50000.0 # Hard: Dosen bertugas > 2 sesi dalam 1 hari
PENALTY_LATE_DAY = 500.0           # Prioritas tinggi agar selesai di Hari 1-10 jika memungkinkan
PENALTY_EXAMINER_BALANCE = 25.0    # Soft: Ketimpangan jumlah menguji antar dosen
PENALTY_GROUP_CLUMPING = 15.0      # Soft: Lebih dari 1 sesi kelompok di hari yang sama
PENALTY_CONSECUTIVE_DOSEN = 5.0    # Soft: Dosen bertugas 2 sesi berturut-turut


def load_data():
    df_dosen = pd.read_excel(FILE_DOSEN)
    df_mhs = pd.read_excel(FILE_MAHASISWA)
    df_kel = pd.read_excel(FILE_KELOMPOK)
    df_slot = pd.read_excel(FILE_SLOT)

    dosen_codes = df_dosen["kode_dosen"].str.strip().tolist()
    nama_to_kode = dict(zip(df_dosen["nama_dosen"].str.strip(), df_dosen["kode_dosen"].str.strip()))
    kode_to_nama = dict(zip(df_dosen["kode_dosen"].str.strip(), df_dosen["nama_dosen"].str.strip()))

    unique_dates = (
        df_slot[["minggu", "tanggal", "hari"]]
        .drop_duplicates()
        .sort_values("tanggal")
        .reset_index(drop=True)
    )

    sessions = []
    grouped_students = set()
    sesi_counter = 1

    # Sesi Kelompok (90 menit) - beberapa mahasiswa berkelompok dihitung 1 sesi
    for _, row in df_kel.iterrows():
        kode_pembimbing = str(row["kode_dosen"]).strip()
        anggota = [m.strip() for m in str(row["daftar_mahasiswa"]).split(";") if m.strip()]
        for m in anggota:
            grouped_students.add(m)
        sessions.append({
            "id_sesi": f"S{sesi_counter:02d}",
            "tipe": "Kelompok",
            "peserta": "; ".join(anggota),
            "pembimbing": kode_pembimbing,
            "durasi": DURASI_KELOMPOK_MENIT,
        })
        sesi_counter += 1

    # Sesi Individu (45 menit)
    for _, row in df_mhs.iterrows():
        nama_mhs = str(row["nama_lengkap"]).strip()
        if nama_mhs not in grouped_students:
            nama_pembimbing = str(row["dosen_pembimbing"]).strip()
            kode_pembimbing = nama_to_kode[nama_pembimbing]
            sessions.append({
                "id_sesi": f"S{sesi_counter:02d}",
                "tipe": "Individu",
                "peserta": nama_mhs,
                "pembimbing": kode_pembimbing,
                "durasi": DURASI_INDIVIDU_MENIT,
            })
            sesi_counter += 1

    return dosen_codes, kode_to_nama, sessions, unique_dates


def get_slot_info(slot_idx):
    hari_ke = (slot_idx // MAX_SESI_PER_HARI) + 1
    sesi_ke = (slot_idx % MAX_SESI_PER_HARI) + 1
    return hari_ke, sesi_ke


def pick_valid_examiners(pembimbing, dosen_codes, hari_ke, sesi_ke, unavailable_set, current_pair=None):
    """Memilih 2 dosen penguji yang bukan pembimbing DAN tersedia di (hari_ke, sesi_ke)."""
    kandidat_tersedia = [
        d for d in dosen_codes
        if d != pembimbing and (d, hari_ke, sesi_ke) not in unavailable_set
    ]

    if current_pair is not None:
        p1, p2 = current_pair
        if p1 in kandidat_tersedia and p2 in kandidat_tersedia and p1 != p2:
            return (p1, p2)
        if p1 in kandidat_tersedia and len(kandidat_tersedia) >= 2:
            sisa = [d for d in kandidat_tersedia if d != p1]
            return (p1, random.choice(sisa))
        if p2 in kandidat_tersedia and len(kandidat_tersedia) >= 2:
            sisa = [d for d in kandidat_tersedia if d != p2]
            return (random.choice(sisa), p2)

    if len(kandidat_tersedia) >= 2:
        return tuple(random.sample(kandidat_tersedia, 2))

    fallback = [d for d in dosen_codes if d != pembimbing]
    return tuple(random.sample(fallback, 2))


def repair_solution(solution, sessions, dosen_codes, unavailable_set):
    """
    Memperbaiki solusi agar tidak ada dosen (pembimbing maupun penguji)
    yang ditempatkan pada slot waktu yang diblokir di unavailable_set.
    """
    order = solution["order"]
    examiners = solution["examiners"]
    total_slots = len(order)
    num_sessions = len(sessions)

    # 1. Perbaiki posisi sesi jika Dosen Pembimbing-nya berhalangan di slot tersebut
    for slot_idx in range(total_slots):
        sess_idx = order[slot_idx]
        if sess_idx >= num_sessions:
            continue

        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pemb = sessions[sess_idx]["pembimbing"]

        if (pemb, hari_ke, sesi_ke) in unavailable_set:
            valid_targets = []
            for target_idx in range(total_slots):
                if target_idx == slot_idx:
                    continue
                t_hari, t_sesi = get_slot_info(target_idx)
                t_sess_idx = order[target_idx]

                if (pemb, t_hari, t_sesi) not in unavailable_set:
                    if t_sess_idx >= num_sessions:
                        valid_targets.append(target_idx)
                    else:
                        t_pemb = sessions[t_sess_idx]["pembimbing"]
                        if (t_pemb, hari_ke, sesi_ke) not in unavailable_set:
                            valid_targets.append(target_idx)

            if not valid_targets:
                for target_idx in range(total_slots):
                    if target_idx == slot_idx:
                        continue
                    t_hari, t_sesi = get_slot_info(target_idx)
                    if (pemb, t_hari, t_sesi) not in unavailable_set:
                        valid_targets.append(target_idx)

            if valid_targets:
                valid_targets.sort()
                top_candidates = valid_targets[:max(1, len(valid_targets) // 2)]
                chosen_target = random.choice(top_candidates)
                order[slot_idx], order[chosen_target] = order[chosen_target], order[slot_idx]

    # 2. Pastikan seluruh pasangan penguji di setiap sesi aktif valid & tersedia
    for slot_idx in range(total_slots):
        sess_idx = order[slot_idx]
        if sess_idx >= num_sessions:
            continue

        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pemb = sessions[sess_idx]["pembimbing"]
        examiners[sess_idx] = pick_valid_examiners(
            pemb, dosen_codes, hari_ke, sesi_ke, unavailable_set, current_pair=examiners[sess_idx]
        )


def create_initial_solution(sessions, dosen_codes, unavailable_set, total_days):
    num_sessions = len(sessions)
    total_slots = total_days * MAX_SESI_PER_HARI

    early_slots = list(range(num_sessions))
    random.shuffle(early_slots)
    late_slots = list(range(num_sessions, total_slots))

    order = early_slots + late_slots
    examiners = [None] * num_sessions
    sol = {"order": order, "examiners": examiners}
    repair_solution(sol, sessions, dosen_codes, unavailable_set)
    return sol


def evaluate_solution(solution, sessions, dosen_codes, unavailable_set, total_days):
    order = solution["order"]
    examiners = solution["examiners"]
    num_sessions = len(sessions)
    min_ideal_days = math.ceil(num_sessions / MAX_SESI_PER_HARI)

    penalty = 0.0
    hard_violations = 0
    examiner_counts = {d: 0 for d in dosen_codes}
    target_examiner = (num_sessions * 2) / len(dosen_codes)

    for day_idx in range(total_days):
        hari_ke = day_idx + 1
        start = day_idx * MAX_SESI_PER_HARI
        end = start + MAX_SESI_PER_HARI
        day_slots = order[start:end]

        daily_dosen_sessions = {d: [] for d in dosen_codes}
        group_count_today = 0
        active_pos_in_day = 0

        for pos_in_day, sess_idx in enumerate(day_slots):
            if sess_idx >= num_sessions:
                continue

            active_pos_in_day += 1
            slot_pos_idx = pos_in_day + 1
            sess = sessions[sess_idx]
            pemb = sess["pembimbing"]
            p1, p2 = examiners[sess_idx]

            if hari_ke > min_ideal_days:
                penalty += (hari_ke - min_ideal_days) * PENALTY_LATE_DAY

            if sess["tipe"] == "Kelompok":
                group_count_today += 1

            for d in (pemb, p1, p2):
                daily_dosen_sessions[d].append(active_pos_in_day)
                if (d, hari_ke, slot_pos_idx) in unavailable_set:
                    penalty += PENALTY_UNAVAILABLE
                    hard_violations += 1

            examiner_counts[p1] += 1
            examiner_counts[p2] += 1

        if group_count_today > 1:
            penalty += (group_count_today - 1) * PENALTY_GROUP_CLUMPING

        for d, s_list in daily_dosen_sessions.items():
            if len(s_list) > 2:
                excess = len(s_list) - 2
                penalty += excess * PENALTY_OVER_DAILY_LIMIT
                hard_violations += excess
            for i in range(len(s_list) - 1):
                if s_list[i + 1] - s_list[i] == 1:
                    penalty += PENALTY_CONSECUTIVE_DOSEN

    for d, count in examiner_counts.items():
        penalty += abs(count - target_examiner) * PENALTY_EXAMINER_BALANCE

    return 1.0 / (1.0 + penalty), penalty, hard_violations


def build_schedule_and_rekap(best_sol, dosen_codes, kode_to_nama, sessions, unique_dates):
    """Menyusun baris tabel jadwal dan rekapitulasi beban dosen dari solusi terbaik."""
    num_sessions = len(sessions)
    total_days = len(unique_dates)
    schedule_rows = []
    days_used_set = set()

    for day_idx in range(total_days):
        hari_ke = day_idx + 1
        date_info = unique_dates.iloc[day_idx]
        tanggal_str = pd.to_datetime(date_info["tanggal"]).strftime("%d %b %Y")
        nama_hari = str(date_info["hari"]).capitalize()
        current_time = datetime.strptime(JAM_MULAI_HARIAN, "%H:%M")

        start = day_idx * MAX_SESI_PER_HARI
        end = start + MAX_SESI_PER_HARI

        sesi_counter_today = 0
        for slot_offset, sess_idx in enumerate(best_sol["order"][start:end]):
            if sess_idx >= num_sessions:
                continue

            sesi_counter_today += 1
            slot_ke_harian = slot_offset + 1
            days_used_set.add(hari_ke)

            sess = sessions[sess_idx]
            p1, p2 = best_sol["examiners"][sess_idx]
            end_time = current_time + timedelta(minutes=sess["durasi"])

            schedule_rows.append({
                "id": sess["id_sesi"],
                "hari_ke": hari_ke,
                "tanggal": f"{nama_hari}, {tanggal_str}",
                "sesi": f"Sesi {sesi_counter_today} (Slot {slot_ke_harian})",
                "waktu": f"{current_time.strftime('%H:%M')} - {end_time.strftime('%H:%M')}",
                "durasi": f"{sess['durasi']} mnt",
                "jenis": sess["tipe"],
                "mahasiswa": sess["peserta"],
                "pembimbing": f"{sess['pembimbing']} ({kode_to_nama[sess['pembimbing']]})",
                "penguji_1": f"{p1} ({kode_to_nama[p1]})",
                "penguji_2": f"{p2} ({kode_to_nama[p2]})",
                "raw_dosen": [sess["pembimbing"], p1, p2],
            })
            current_time = end_time

    rekap_rows = []
    for d in dosen_codes:
        jml_bimbing = sum(1 for s in sessions if s["pembimbing"] == d)
        jml_uji = sum(1 for p1, p2 in best_sol["examiners"] if d in (p1, p2))
        rekap_rows.append({
            "kode": d,
            "nama": kode_to_nama[d],
            "bimbing": jml_bimbing,
            "uji": jml_uji,
            "total": jml_bimbing + jml_uji,
        })

    max_day_used = max(days_used_set) if days_used_set else 0
    total_active_days = len(days_used_set)
    return schedule_rows, rekap_rows, max_day_used, total_active_days
