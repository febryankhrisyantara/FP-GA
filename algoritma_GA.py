import random
import math
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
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
# 2. LOAD DATA & ENGINE GENETIC ALGORITHM (ELASTIS HINGGA 15 HARI)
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

    # Sesi Kelompok (90 menit)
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


def repair_chromosome(individual, sessions, dosen_codes, unavailable_set):
    """
    Memperbaiki kromosom secara langsung agar TIDAK ADA dosen (pembimbing maupun penguji)
    yang ditempatkan pada slot waktu yang diblokir di unavailable_set (termasuk slot Hari 11-15).
    """
    order = individual["order"]
    examiners = individual["examiners"]
    total_slots = len(order)
    num_sessions = len(sessions)

    # 1. Perbaiki posisi sesi jika Dosen Pembimbing-nya berhalangan di slot tersebut
    for slot_idx in range(total_slots):
        sess_idx = order[slot_idx]
        if sess_idx >= num_sessions:  # Slot kosong (dummy)
            continue

        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pemb = sessions[sess_idx]["pembimbing"]

        if (pemb, hari_ke, sesi_ke) in unavailable_set:
            valid_targets = []
            # Prioritaskan swap ke slot kosong yang tersedia atau tukar 2 arah yang aman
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
                # Urutkan target agar lebih memprioritaskan slot hari yang lebih awal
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


def create_individual(sessions, dosen_codes, unavailable_set, total_days):
    num_sessions = len(sessions)
    total_slots = total_days * MAX_SESI_PER_HARI

    # Indeks 0..39 = sesi sidang nyata; indeks 40..59 = slot kosong cadangan
    # Mulai murni dari Hari 1-10 tanpa mengacak ke Hari 11-15 di awal
    early_slots = list(range(num_sessions))
    random.shuffle(early_slots)
    late_slots = list(range(num_sessions, total_slots))

    order = early_slots + late_slots

    examiners = [None] * num_sessions
    ind = {"order": order, "examiners": examiners}
    repair_chromosome(ind, sessions, dosen_codes, unavailable_set)
    return ind


def evaluate_fitness(individual, sessions, dosen_codes, unavailable_set, total_days):
    order = individual["order"]
    examiners = individual["examiners"]
    num_sessions = len(sessions)
    min_ideal_days = math.ceil(num_sessions / MAX_SESI_PER_HARI)  # 10 hari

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
                continue  # Lewati slot kosong

            active_pos_in_day += 1
            slot_pos_idx = pos_in_day + 1
            sess = sessions[sess_idx]
            pemb = sess["pembimbing"]
            p1, p2 = examiners[sess_idx]

            # Penalti besar jika melewati hari ke-10 (agar tetap selesai dalam 10 hari bila tidak terpaksa)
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


def tournament_selection(population, fitnesses, k=3):
    selected = random.sample(range(len(population)), k)
    best_idx = max(selected, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def order_crossover(parent1, parent2):
    size = len(parent1["order"])
    a, b = sorted(random.sample(range(size), 2))
    child_order = [-1] * size
    segment = set(parent1["order"][a:b])
    child_order[a:b] = parent1["order"][a:b]
    p2_rem = [item for item in parent2["order"] if item not in segment]

    ptr = 0
    for i in range(size):
        if child_order[i] == -1:
            child_order[i] = p2_rem[ptr]
            ptr += 1

    num_sessions = len(parent1["examiners"])
    child_examiners = [
        parent1["examiners"][i] if random.random() < 0.5 else parent2["examiners"][i]
        for i in range(num_sessions)
    ]
    return {"order": child_order, "examiners": child_examiners}


def mutate(individual, sessions, dosen_codes, unavailable_set, mutation_rate=0.25):
    total_slots = len(individual["order"])
    num_sessions = len(sessions)

    if random.random() < mutation_rate:
        # Jika tidak ada batasan ketidaktersediaan, batasi swap di 40 slot pertama (Hari 1-10)
        swap_limit = num_sessions if not unavailable_set else total_slots
        i, j = random.sample(range(swap_limit), 2)
        individual["order"][i], individual["order"][j] = (
            individual["order"][j],
            individual["order"][i],
        )

    if random.random() < mutation_rate:
        sess_idx = random.randrange(num_sessions)
        slot_idx = individual["order"].index(sess_idx)
        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pembimbing = sessions[sess_idx]["pembimbing"]
        individual["examiners"][sess_idx] = pick_valid_examiners(
            pembimbing, dosen_codes, hari_ke, sesi_ke, unavailable_set, current_pair=None
        )

    repair_chromosome(individual, sessions, dosen_codes, unavailable_set)


def optimize_schedule(dosen_codes, kode_to_nama, sessions, unique_dates, unavailable_set, pop_size=120, generations=500):
    num_sessions = len(sessions)
    total_days = len(unique_dates)  # 15 hari penuh dari dataset slot_waktu_2.xlsx
    population = [create_individual(sessions, dosen_codes, unavailable_set, total_days) for _ in range(pop_size)]

    best_individual = None
    best_fitness = -1.0
    best_penalty = float("inf")
    best_hard_violations = 999
    stopped_gen = generations

    for gen in range(generations):
        evaluated = [evaluate_fitness(ind, sessions, dosen_codes, unavailable_set, total_days) for ind in population]
        fitnesses = [ev[0] for ev in evaluated]
        penalties = [ev[1] for ev in evaluated]
        hard_viols = [ev[2] for ev in evaluated]

        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_penalty = penalties[gen_best_idx]
            best_hard_violations = hard_viols[gen_best_idx]
            best_individual = {
                "order": population[gen_best_idx]["order"][:],
                "examiners": population[gen_best_idx]["examiners"][:],
            }

        if best_penalty == 0.0:
            stopped_gen = gen + 1
            break

        sorted_indices = np.argsort(fitnesses)[::-1]
        next_population = [
            {"order": population[idx]["order"][:], "examiners": population[idx]["examiners"][:]}
            for idx in sorted_indices[:4]
        ]

        while len(next_population) < pop_size:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            if random.random() < 0.85:
                child = order_crossover(p1, p2)
                repair_chromosome(child, sessions, dosen_codes, unavailable_set)
            else:
                child = {"order": p1["order"][:], "examiners": p1["examiners"][:]}
            mutate(child, sessions, dosen_codes, unavailable_set, 0.25)
            next_population.append(child)

        population = next_population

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
        for slot_offset, sess_idx in enumerate(best_individual["order"][start:end]):
            if sess_idx >= num_sessions:
                continue  # Abaikan slot cadangan yang tidak terpakai

            sesi_counter_today += 1
            slot_ke_harian = slot_offset + 1
            days_used_set.add(hari_ke)

            sess = sessions[sess_idx]
            p1, p2 = best_individual["examiners"][sess_idx]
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
        jml_uji = sum(1 for p1, p2 in best_individual["examiners"] if d in (p1, p2))
        rekap_rows.append({
            "kode": d,
            "nama": kode_to_nama[d],
            "bimbing": jml_bimbing,
            "uji": jml_uji,
            "total": jml_bimbing + jml_uji,
        })

    max_day_used = max(days_used_set) if days_used_set else 0
    total_active_days = len(days_used_set)

    return schedule_rows, rekap_rows, best_fitness, best_penalty, best_hard_violations, stopped_gen, max_day_used, total_active_days


# ==============================================================================
# 3. ANTARMUKA WEB MODERN DENGAN NICEGUI
# ==============================================================================
dosen_codes, kode_to_nama, sessions, unique_dates = load_data()
total_days_available = len(unique_dates)  # 15 Hari Kerja

state = {
    "unavailability": [],      # List of {"kode": str, "hari": int, "sesi": int|None}
    "all_schedule": [],
    "rekap": [],
    "fitness": 0.0,
    "penalty": 0.0,
    "hard_violations": 0,
    "gen": 0,
}


@ui.page("/")
def main_page():
    ui.colors(primary="#1e40af", secondary="#0f766e", accent="#d97706", positive="#15803d")

    with ui.header().classes("bg-blue-900 text-white shadow-md px-6 py-3 flex items-center justify-between"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("event_note", size="28px")
            with ui.column().classes("gap-0"):
                ui.label("Sistem Optimasi Jadwal Sidang Proposal").classes("text-lg font-bold leading-tight")
                ui.label("Genetic Algorithm • Elastis 10–15 Hari • Durasi Dinamis (90 mnt / 45 mnt)").classes("text-xs text-blue-200")
        status_badge = ui.badge("Siap", color="green").classes("text-sm px-3 py-1")

    with ui.row().classes("w-full no-wrap gap-5 p-5 bg-slate-50 min-h-screen"):

        # ================= SIDEBAR KIRI =================
        with ui.column().classes("w-96 shrink-0 gap-4"):

            with ui.card().classes("w-full shadow-sm border border-slate-200"):
                ui.label("1. Parameter Genetic Algorithm").classes("font-bold text-slate-800 text-base")
                with ui.row().classes("w-full gap-3"):
                    input_pop = ui.number("Populasi", value=120, min=20, max=500, step=10).classes("col")
                    input_gen = ui.number("Max Generasi", value=500, min=50, max=2000, step=50).classes("col")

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

                    # Validasi kapasitas terhadap total 60 slot (15 hari x 4 slot)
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
                            type="negative"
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

            btn_run = ui.button("Jalankan Optimasi Jadwal", icon="play_arrow", color="primary").classes("w-full py-3 font-bold shadow-md")

        # ================= AREA KANAN =================
        with ui.column().classes("flex-1 gap-4 min-w-0"):

            with ui.row().classes("w-full gap-4"):
                with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-blue-700"):
                    ui.label("Rentang Hari Terpakai").classes("text-xs text-slate-500 uppercase font-semibold")
                    lbl_days_used = ui.label("10 Hari (Hari 1–10)").classes("text-lg font-bold text-slate-800")
                    ui.label("40 Sesi • Maks 15 Hari Tersedia").classes("text-xs text-slate-500")

                with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-emerald-600"):
                    ui.label("Pelanggaran Hard Constraint").classes("text-xs text-slate-500 uppercase font-semibold")
                    lbl_hard = ui.label("-").classes("text-lg font-bold text-emerald-700")
                    lbl_gen = ui.label("Menunggu proses...").classes("text-xs text-slate-500")

                with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-amber-500"):
                    ui.label("Total Penalti & Fitness").classes("text-xs text-slate-500 uppercase font-semibold")
                    lbl_penalty = ui.label("-").classes("text-lg font-bold text-amber-700")
                    lbl_fitness = ui.label("Target penalti ideal = 0.0").classes("text-xs text-slate-500")

            with ui.card().classes("w-full shadow-sm border border-slate-200 p-4"):
                with ui.tabs().classes("w-full text-blue-900") as tabs:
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
                                    label="Filter Hari"
                                ).props("dense outlined").classes("w-36")
                                filter_dosen = ui.select(
                                    ["Semua Dosen"] + dosen_codes,
                                    value="Semua Dosen",
                                    label="Filter Dosen"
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
                            pagination={"rowsPerPage": 12, "sortBy": "hari_ke"}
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
            status_badge.text = "Mengoptimasi..."
            status_badge.props("color=orange")

            unavailable_set = set()
            for item in state["unavailability"]:
                if item["sesi"] is None:
                    for s in range(1, MAX_SESI_PER_HARI + 1):
                        unavailable_set.add((item["kode"], item["hari"], s))
                else:
                    unavailable_set.add((item["kode"], item["hari"], item["sesi"]))

            sched, rekap, fit, pen, hard_v, gen, max_day, active_days = await run.io_bound(
                optimize_schedule,
                dosen_codes,
                kode_to_nama,
                sessions,
                unique_dates,
                unavailable_set,
                int(input_pop.value),
                int(input_gen.value),
            )

            state["all_schedule"] = sched
            state["rekap"] = rekap
            state["fitness"] = fit
            state["penalty"] = pen
            state["hard_violations"] = hard_v
            state["gen"] = gen

            lbl_days_used.text = f"{active_days} Hari Aktif (s/d Hari {max_day})"
            lbl_hard.text = f"{hard_v} Pelanggaran"
            lbl_hard.classes(replace="text-lg font-bold text-emerald-700" if hard_v == 0 else "text-lg font-bold text-red-700")
            lbl_gen.text = f"Selesai pada Generasi ke-{gen}"
            lbl_penalty.text = f"Penalti: {pen:.1f}"
            lbl_fitness.text = f"Nilai Fitness: {fit:.6f}"

            apply_table_filter()
            table_rekap.rows = rekap
            table_rekap.update()

            if hard_v == 0:
                status_badge.text = f"Valid • Selesai di Hari {max_day}"
                status_badge.props("color=green")
                ui.notify(f"Jadwal valid ditemukan (rentang hingga Hari {max_day})!", type="positive")
            else:
                status_badge.text = f"Peringatan ({hard_v} Bentrok)"
                status_badge.props("color=red")
                ui.notify(f"Terdapat {hard_v} bentrok batasan karena constraint terlalu padat.", type="warning")

            btn_run.enable()

        btn_run.on_click(run_optimization_handler)
        ui.timer(0.2, run_optimization_handler, once=True)


ui.run(title="Optimasi Jadwal Sidang - NiceGUI", port=8080, reload=False)