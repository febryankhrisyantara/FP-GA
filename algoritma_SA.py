import random
import math
from datetime import datetime, timedelta
import pandas as pd
from nicegui import ui, run

# ==============================================================================
# 1. KONFIGURASI DATASET & ATURAN PENJADWALAN
# ==============================================================================
FILE_DOSEN = "dosen_2.xlsx"
FILE_MAHASISWA = "mahasiswa_2.xlsx"
FILE_KELOMPOK = "kelompok_2.xlsx"
FILE_SLOT = "slot_waktu_2.xlsx"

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


# ==============================================================================
# 2. LOAD DATA & HELPER PENJADWALAN
# ==============================================================================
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


def repair_state(state_sol, sessions, dosen_codes, unavailable_set):
    """
    Memperbaiki solusi agar tidak ada dosen (pembimbing maupun penguji)
    yang ditempatkan pada slot waktu yang diblokir di unavailable_set.
    """
    order = state_sol["order"]
    examiners = state_sol["examiners"]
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


def create_initial_state(sessions, dosen_codes, unavailable_set, total_days):
    num_sessions = len(sessions)
    total_slots = total_days * MAX_SESI_PER_HARI

    early_slots = list(range(num_sessions))
    random.shuffle(early_slots)
    late_slots = list(range(num_sessions, total_slots))

    order = early_slots + late_slots
    examiners = [None] * num_sessions
    sol = {"order": order, "examiners": examiners}
    repair_state(sol, sessions, dosen_codes, unavailable_set)
    return sol


def evaluate_cost(state_sol, sessions, dosen_codes, unavailable_set, total_days):
    order = state_sol["order"]
    examiners = state_sol["examiners"]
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


# ==============================================================================
# 3. ENGINE SIMULATED ANNEALING
# ==============================================================================
def generate_neighbor(current_sol, sessions, dosen_codes, unavailable_set):
    """
    Menghasilkan solusi tetangga menggunakan 3 operator:
    1. Swap posisi 2 slot pada urutan jadwal.
    2. Ganti penguji pada satu sesi secara acak (valid & tersedia).
    3. Balance-aware move: alihkan tugas penguji dari dosen berbeban tinggi ke dosen berbeban rendah.
    """
    neighbor = {
        "order": current_sol["order"][:],
        "examiners": current_sol["examiners"][:],
    }
    num_sessions = len(sessions)
    total_slots = len(neighbor["order"])

    r = random.random()
    if r < 0.45:
        # Operator 1: Swap 2 slot dalam jadwal
        swap_limit = num_sessions if not unavailable_set else total_slots
        i, j = random.sample(range(swap_limit), 2)
        neighbor["order"][i], neighbor["order"][j] = neighbor["order"][j], neighbor["order"][i]
        repair_state(neighbor, sessions, dosen_codes, unavailable_set)

    elif r < 0.75:
        # Operator 2: Ganti salah satu / pasangan penguji pada 1 sesi
        sess_idx = random.randrange(num_sessions)
        slot_idx = neighbor["order"].index(sess_idx)
        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pemb = sessions[sess_idx]["pembimbing"]
        p1, p2 = neighbor["examiners"][sess_idx]

        kandidat = [
            d for d in dosen_codes
            if d != pemb and (d, hari_ke, sesi_ke) not in unavailable_set
        ]
        if len(kandidat) >= 2:
            if random.random() < 0.5:
                sisa = [d for d in kandidat if d != p2]
                if sisa:
                    neighbor["examiners"][sess_idx] = (random.choice(sisa), p2)
            else:
                sisa = [d for d in kandidat if d != p1]
                if sisa:
                    neighbor["examiners"][sess_idx] = (p1, random.choice(sisa))
        else:
            neighbor["examiners"][sess_idx] = pick_valid_examiners(
                pemb, dosen_codes, hari_ke, sesi_ke, unavailable_set, current_pair=None
            )

    else:
        # Operator 3: Pemerataan beban penguji (pindahkan dari dosen kelebihan ke dosen kekurangan)
        examiner_counts = {d: 0 for d in dosen_codes}
        for p1, p2 in neighbor["examiners"]:
            examiner_counts[p1] += 1
            examiner_counts[p2] += 1

        target = (num_sessions * 2) / len(dosen_codes)
        over_loaded = [d for d, c in examiner_counts.items() if c > target]
        under_loaded = [d for d, c in examiner_counts.items() if c < target]

        moved = False
        if over_loaded and under_loaded:
            random.shuffle(over_loaded)
            random.shuffle(under_loaded)
            session_order = list(range(num_sessions))
            random.shuffle(session_order)

            for sess_idx in session_order:
                p1, p2 = neighbor["examiners"][sess_idx]
                pemb = sessions[sess_idx]["pembimbing"]
                slot_idx = neighbor["order"].index(sess_idx)
                hari_ke, sesi_ke = get_slot_info(slot_idx)

                for d_over in over_loaded:
                    if d_over not in (p1, p2):
                        continue
                    other = p2 if d_over == p1 else p1
                    for d_under in under_loaded:
                        if (
                            d_under != pemb
                            and d_under != other
                            and (d_under, hari_ke, sesi_ke) not in unavailable_set
                        ):
                            if d_over == p1:
                                neighbor["examiners"][sess_idx] = (d_under, p2)
                            else:
                                neighbor["examiners"][sess_idx] = (p1, d_under)
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break

        if not moved:
            # Fallback ke penggantian acak jika beban sudah merata atau tidak ada pertukaran langsung
            sess_idx = random.randrange(num_sessions)
            slot_idx = neighbor["order"].index(sess_idx)
            hari_ke, sesi_ke = get_slot_info(slot_idx)
            pemb = sessions[sess_idx]["pembimbing"]
            neighbor["examiners"][sess_idx] = pick_valid_examiners(
                pemb, dosen_codes, hari_ke, sesi_ke, unavailable_set, current_pair=None
            )

    return neighbor


def optimize_schedule_sa(
    dosen_codes,
    kode_to_nama,
    sessions,
    unique_dates,
    unavailable_set,
    initial_temp=1000.0,
    cooling_rate=0.995,
    iter_per_temp=20,
    min_temp=0.1,
):
    num_sessions = len(sessions)
    total_days = len(unique_dates)

    current_sol = create_initial_state(sessions, dosen_codes, unavailable_set, total_days)
    current_fit, current_pen, current_hard = evaluate_cost(
        current_sol, sessions, dosen_codes, unavailable_set, total_days
    )

    best_sol = {"order": current_sol["order"][:], "examiners": current_sol["examiners"][:]}
    best_fitness = current_fit
    best_penalty = current_pen
    best_hard_violations = current_hard

    temp = float(initial_temp)
    total_iterations = 0

    while temp > min_temp:
        for _ in range(int(iter_per_temp)):
            total_iterations += 1
            neighbor = generate_neighbor(current_sol, sessions, dosen_codes, unavailable_set)
            n_fit, n_pen, n_hard = evaluate_cost(
                neighbor, sessions, dosen_codes, unavailable_set, total_days
            )

            delta = n_pen - current_pen
            if delta <= 0 or random.random() < math.exp(-delta / temp):
                current_sol = neighbor
                current_fit, current_pen, current_hard = n_fit, n_pen, n_hard

                if current_pen < best_penalty:
                    best_sol = {"order": current_sol["order"][:], "examiners": current_sol["examiners"][:]}
                    best_fitness = current_fit
                    best_penalty = current_pen
                    best_hard_violations = current_hard

            if best_penalty == 0.0:
                break

        if best_penalty == 0.0:
            break
        temp *= cooling_rate

    # Susun baris tabel jadwal (lewati slot kosong >= num_sessions)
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

    # Susun baris tabel rekap dosen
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

    return (
        schedule_rows,
        rekap_rows,
        best_fitness,
        best_penalty,
        best_hard_violations,
        total_iterations,
        temp,
        max_day_used,
        total_active_days,
    )


# ==============================================================================
# 4. ANTARMUKA WEB MODERN DENGAN NICEGUI
# ==============================================================================
def start_app():
    dosen_codes, kode_to_nama, sessions, unique_dates = load_data()
    total_days_available = len(unique_dates)

    state = {
        "unavailability": [],
        "all_schedule": [],
        "rekap": [],
        "fitness": 0.0,
        "penalty": 0.0,
        "hard_violations": 0,
        "iterations": 0,
    }

    @ui.page("/")
    def main_page():
        ui.colors(primary="#0f766e", secondary="#1e40af", accent="#d97706", positive="#15803d")

        with ui.header().classes("bg-teal-900 text-white shadow-md px-6 py-3 flex items-center justify-between"):
            with ui.row().classes("items-center gap-3"):
                ui.icon("thermostat", size="28px")
                with ui.column().classes("gap-0"):
                    ui.label("Sistem Optimasi Jadwal Sidang Proposal").classes("text-lg font-bold leading-tight")
                    ui.label("Simulated Annealing • Pemerataan Beban Penguji • Durasi Dinamis (90 mnt / 45 mnt)").classes("text-xs text-teal-200")
            status_badge = ui.badge("Siap", color="green").classes("text-sm px-3 py-1")

        with ui.row().classes("w-full no-wrap gap-5 p-5 bg-slate-50 min-h-screen"):

            # ================= SIDEBAR KIRI =================
            with ui.column().classes("w-96 shrink-0 gap-4"):

                with ui.card().classes("w-full shadow-sm border border-slate-200"):
                    ui.label("1. Parameter Simulated Annealing").classes("font-bold text-slate-800 text-base")
                    with ui.row().classes("w-full gap-3"):
                        input_temp = ui.number("Suhu Awal (T0)", value=1000.0, min=50.0, max=10000.0, step=50.0).classes("col")
                        input_alpha = ui.number("Cooling Rate", value=0.995, min=0.80, max=0.999, step=0.005, format="%.3f").classes("col")
                    with ui.row().classes("w-full gap-3"):
                        input_iter = ui.number("Iterasi / Suhu", value=20, min=5, max=200, step=5).classes("col")
                        input_tmin = ui.number("Suhu Akhir", value=0.1, min=0.001, max=10.0, step=0.05, format="%.3f").classes("col")

                with ui.card().classes("w-full shadow-sm border border-slate-200"):
                    ui.label("2. Batasan Ketidaktersediaan Dosen").classes("font-bold text-slate-800 text-base")
                    ui.label("Jika banyak dosen berhalangan di Hari 1–10, jadwal otomatis meluas hingga Hari 15:").classes("text-xs text-slate-500 -mt-2")

                    dosen_opts = {k: f"{k} - {kode_to_nama[k]}" for k in dosen_codes}
                    sel_dosen = ui.select(dosen_opts, value=dosen_codes[0], label="Pilih Dosen").classes("w-full")

                    hari_opts = {}
                    for idx in range(total_days_available):
                        tgl = pd.to_datetime(unique_dates.iloc[idx]["tanggal"]).strftime("%d %b %Y")
                        hari_nm = str(unique_dates.iloc[idx]["hari"]).capitalize()
                        hari_opts[idx + 1] = f"Hari {idx + 1} ({hari_nm}, {tgl})"
                    sel_hari = ui.select(hari_opts, value=1, label="Pilih Hari (Hari 1–15)").classes("w-full")

                    sesi_opts = {0: "Semua Sesi (Seharian)", 1: "Slot/Sesi 1", 2: "Slot/Sesi 2", 3: "Slot/Sesi 3", 4: "Slot/Sesi 4"}
                    sel_sesi = ui.select(sesi_opts, value=0, label="Pilih Slot Sesi").classes("w-full")

                    def add_constraint():
                        sesi_val = None if sel_sesi.value == 0 else int(sel_sesi.value)
                        entry = {"kode": sel_dosen.value, "hari": int(sel_hari.value), "sesi": sesi_val}

                        jml_bimbing = sum(1 for s in sessions if s["pembimbing"] == entry["kode"])
                        blocked_slots = set()
                        for u in state["unavailability"] + [entry]:
                            if u["kode"] == entry["kode"]:
                                if u["sesi"] is None:
                                    for s in range(1, MAX_SESI_PER_HARI + 1):
                                        blocked_slots.add((u["hari"], s))
                                else:
                                    blocked_slots.add((u["hari"], u["sesi"]))

                        total_kapasitas = total_days_available * MAX_SESI_PER_HARI
                        sisa_slot = total_kapasitas - len(blocked_slots)
                        if sisa_slot < jml_bimbing:
                            ui.notify(
                                f"Tidak valid! Dosen {entry['kode']} membimbing {jml_bimbing} sesi, sisa slot di 15 hari tinggal {sisa_slot}.",
                                type="negative",
                            )
                            return

                        if entry not in state["unavailability"]:
                            state["unavailability"].append(entry)
                            refresh_chips()
                        else:
                            ui.notify("Batasan tersebut sudah ada dalam daftar.", type="warning")

                    ui.button("+ Tambah Batasan", on_click=add_constraint, icon="add").props("outline color=primary").classes("w-full mt-2")
                    ui.separator().classes("my-2")
                    ui.label("Batasan Aktif:").classes("text-xs font-semibold text-slate-700")

                    chips_container = ui.column().classes("w-full gap-1 mt-1")

                    def refresh_chips():
                        chips_container.clear()
                        with chips_container:
                            if not state["unavailability"]:
                                ui.label("Belum ada batasan aktif (semua dosen tersedia).").classes("text-xs italic text-slate-400")
                            for idx, item in enumerate(state["unavailability"]):
                                sesi_lbl = "Seharian" if item["sesi"] is None else f"Slot {item['sesi']}"
                                text_chip = f"{item['kode']} • {hari_opts[item['hari']]} ({sesi_lbl})"

                                def remove_item(i=idx):
                                    state["unavailability"].pop(i)
                                    refresh_chips()

                                ui.chip(text_chip, removable=True, color="red-100", text_color="red-900", icon="block").on(
                                    "remove", remove_item
                                ).classes("text-xs")

                    refresh_chips()

                btn_run = ui.button("Jalankan Optimasi SA", icon="play_arrow", color="primary").classes("w-full py-3 font-bold shadow-md")

            # ================= AREA KANAN =================
            with ui.column().classes("flex-1 gap-4 min-w-0"):

                with ui.row().classes("w-full gap-4"):
                    with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-teal-700"):
                        ui.label("Rentang Hari Terpakai").classes("text-xs text-slate-500 uppercase font-semibold")
                        lbl_days_used = ui.label("10 Hari (Hari 1–10)").classes("text-lg font-bold text-slate-800")
                        ui.label(f"{len(sessions)} Sesi • Maks {total_days_available} Hari Tersedia").classes("text-xs text-slate-500")

                    with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-emerald-600"):
                        ui.label("Pelanggaran Hard Constraint").classes("text-xs text-slate-500 uppercase font-semibold")
                        lbl_hard = ui.label("-").classes("text-lg font-bold text-emerald-700")
                        lbl_iter = ui.label("Menunggu proses...").classes("text-xs text-slate-500")

                    with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-amber-500"):
                        ui.label("Total Penalti & Fitness").classes("text-xs text-slate-500 uppercase font-semibold")
                        lbl_penalty = ui.label("-").classes("text-lg font-bold text-amber-700")
                        lbl_fitness = ui.label("Target penalti ideal = 0.0").classes("text-xs text-slate-500")

                with ui.card().classes("w-full shadow-sm border border-slate-200 p-4"):
                    with ui.tabs().classes("w-full text-teal-900") as tabs:
                        tab_jadwal = ui.tab("Tabel Jadwal Sidang", icon="calendar_month")
                        tab_rekap = ui.tab("Rekapitulasi Beban Dosen", icon="groups")

                    with ui.tab_panels(tabs, value=tab_jadwal).classes("w-full pt-3"):

                        with ui.tab_panel(tab_jadwal).classes("p-0"):
                            with ui.row().classes("w-full items-center justify-between mb-3 gap-3"):
                                search_input = ui.input(placeholder="Cari mahasiswa / dosen...").props("dense outlined clearable").classes("w-64")
                                with ui.row().classes("gap-2"):
                                    filter_hari = ui.select(
                                        ["Semua Hari"] + [f"Hari {i}" for i in range(1, total_days_available + 1)],
                                        value="Semua Hari",
                                        label="Filter Hari",
                                    ).props("dense outlined").classes("w-36")
                                    filter_dosen = ui.select(
                                        ["Semua Dosen"] + dosen_codes,
                                        value="Semua Dosen",
                                        label="Filter Dosen",
                                    ).props("dense outlined").classes("w-36")

                            columns_jadwal = [
                                {"name": "hari_ke", "label": "Hari", "field": "hari_ke", "align": "center", "sortable": True},
                                {"name": "tanggal", "label": "Tanggal", "field": "tanggal", "align": "left", "sortable": True},
                                {"name": "sesi", "label": "Sesi", "field": "sesi", "align": "center"},
                                {"name": "waktu", "label": "Waktu", "field": "waktu", "align": "center"},
                                {"name": "durasi", "label": "Durasi", "field": "durasi", "align": "center"},
                                {"name": "jenis", "label": "Jenis", "field": "jenis", "align": "center", "sortable": True},
                                {"name": "mahasiswa", "label": "Mahasiswa / Kelompok", "field": "mahasiswa", "align": "left"},
                                {"name": "pembimbing", "label": "Pembimbing", "field": "pembimbing", "align": "left"},
                                {"name": "penguji_1", "label": "Penguji 1", "field": "penguji_1", "align": "left"},
                                {"name": "penguji_2", "label": "Penguji 2", "field": "penguji_2", "align": "left"},
                            ]

                            table_jadwal = ui.table(
                                columns=columns_jadwal,
                                rows=[],
                                row_key="id",
                                pagination={"rowsPerPage": 12, "sortBy": "hari_ke"},
                            ).classes("w-full")

                            table_jadwal.add_slot("body-cell-hari_ke", """
                                <q-td :props="props">
                                    Hari {{ props.value }}
                                </q-td>
                            """)

                            table_jadwal.add_slot("body-cell-jenis", """
                                <q-td :props="props">
                                    <q-badge :color="props.value === 'Kelompok' ? 'blue-8' : 'teal-6'" class="q-px-sm q-py-xs">
                                        {{ props.value }}
                                    </q-badge>
                                </q-td>
                            """)

                            def apply_table_filter():
                                rows = state["all_schedule"]
                                if filter_hari.value != "Semua Hari":
                                    target_hari = int(filter_hari.value.replace("Hari ", ""))
                                    rows = [r for r in rows if r["hari_ke"] == target_hari]
                                if filter_dosen.value != "Semua Dosen":
                                    rows = [r for r in rows if filter_dosen.value in r["raw_dosen"]]
                                table_jadwal.rows = rows
                                table_jadwal.update()

                            search_input.bind_value_to(table_jadwal, "filter")
                            filter_hari.on_value_change(apply_table_filter)
                            filter_dosen.on_value_change(apply_table_filter)

                        with ui.tab_panel(tab_rekap).classes("p-0"):
                            columns_rekap = [
                                {"name": "kode", "label": "Kode", "field": "kode", "align": "center", "sortable": True},
                                {"name": "nama", "label": "Nama Lengkap Dosen", "field": "nama", "align": "left", "sortable": True},
                                {"name": "bimbing", "label": "Jumlah Membimbing", "field": "bimbing", "align": "center", "sortable": True},
                                {"name": "uji", "label": "Jumlah Menguji", "field": "uji", "align": "center", "sortable": True},
                                {"name": "total", "label": "Total Kehadiran", "field": "total", "align": "center", "sortable": True},
                            ]
                            table_rekap = ui.table(columns=columns_rekap, rows=[], row_key="kode").classes("w-full")

            async def run_optimization_handler():
                btn_run.disable()
                status_badge.text = "Mengoptimasi (SA)..."
                status_badge.props("color=orange")

                unavailable_set = set()
                for item in state["unavailability"]:
                    if item["sesi"] is None:
                        for s in range(1, MAX_SESI_PER_HARI + 1):
                            unavailable_set.add((item["kode"], item["hari"], s))
                    else:
                        unavailable_set.add((item["kode"], item["hari"], item["sesi"]))

                sched, rekap, fit, pen, hard_v, iters, final_temp, max_day, active_days = await run.io_bound(
                    optimize_schedule_sa,
                    dosen_codes,
                    kode_to_nama,
                    sessions,
                    unique_dates,
                    unavailable_set,
                    float(input_temp.value),
                    float(input_alpha.value),
                    int(input_iter.value),
                    float(input_tmin.value),
                )

                state["all_schedule"] = sched
                state["rekap"] = rekap
                state["fitness"] = fit
                state["penalty"] = pen
                state["hard_violations"] = hard_v
                state["iterations"] = iters

                lbl_days_used.text = f"{active_days} Hari Aktif (s/d Hari {max_day})"
                lbl_hard.text = f"{hard_v} Pelanggaran"
                lbl_hard.classes(replace="text-lg font-bold text-emerald-700" if hard_v == 0 else "text-lg font-bold text-red-700")
                lbl_iter.text = f"Selesai pada {iters} iterasi (T akhir: {final_temp:.2f})"
                lbl_penalty.text = f"Penalti: {pen:.1f}"
                lbl_fitness.text = f"Nilai Fitness: {fit:.6f}"

                apply_table_filter()
                table_rekap.rows = rekap
                table_rekap.update()

                if hard_v == 0:
                    status_badge.text = f"Valid • Selesai di Hari {max_day}"
                    status_badge.props("color=green")
                    ui.notify(f"Jadwal valid ditemukan via SA (rentang hingga Hari {max_day})!", type="positive")
                else:
                    status_badge.text = f"Peringatan ({hard_v} Bentrok)"
                    status_badge.props("color=red")
                    ui.notify(f"Terdapat {hard_v} bentrok batasan karena constraint terlalu padat.", type="warning")

                btn_run.enable()

            btn_run.on_click(run_optimization_handler)
            ui.timer(0.2, run_optimization_handler, once=True)

    ui.run(title="Optimasi Jadwal Sidang (SA) - NiceGUI", port=8081, reload=False)


if __name__ in {"__main__", "__mp_main__"}:
    start_app()
