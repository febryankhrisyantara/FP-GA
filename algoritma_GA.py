import tkinter as tk
from tkinter import ttk, messagebox
import random
import math
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# ==============================================================================
# 1. KONFIGURASI DATASET & ATURAN DASAR
# ==============================================================================
FILE_DOSEN = "dosen_2.xlsx"
FILE_MAHASISWA = "mahasiswa_2.xlsx"
FILE_KELOMPOK = "kelompok_2.xlsx"
FILE_SLOT = "slot_waktu_2.xlsx"

MAX_SESI_PER_HARI = 4
JAM_MULAI_HARIAN = "08:00"
DURASI_KELOMPOK_MENIT = 90
DURASI_INDIVIDU_MENIT = 45

PENALTY_UNAVAILABLE = 1000.0
PENALTY_OVER_DAILY_LIMIT = 500.0
PENALTY_EXAMINER_BALANCE = 25.0
PENALTY_GROUP_CLUMPING = 15.0
PENALTY_CONSECUTIVE_DOSEN = 5.0


# ==============================================================================
# 2. FUNGSI LOAD DATA & ENGINE GENETIC ALGORITHM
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


def pick_valid_examiners(pembimbing, dosen_codes, hari_ke, sesi_ke, unavailable_set):
    kandidat = [d for d in dosen_codes if d != pembimbing]
    avail_kandidat = [d for d in kandidat if (d, hari_ke, sesi_ke) not in unavailable_set]
    if len(avail_kandidat) >= 2:
        kandidat = avail_kandidat
    return tuple(random.sample(kandidat, 2))


def create_individual(sessions, dosen_codes, unavailable_set):
    num_sessions = len(sessions)
    order = list(range(num_sessions))
    random.shuffle(order)

    examiners = [None] * num_sessions
    for slot_idx, sess_idx in enumerate(order):
        hari_ke = (slot_idx // MAX_SESI_PER_HARI) + 1
        sesi_ke = (slot_idx % MAX_SESI_PER_HARI) + 1
        pembimbing = sessions[sess_idx]["pembimbing"]
        examiners[sess_idx] = pick_valid_examiners(
            pembimbing, dosen_codes, hari_ke, sesi_ke, unavailable_set
        )
    return {"order": order, "examiners": examiners}


def evaluate_fitness(individual, sessions, dosen_codes, unavailable_set):
    order = individual["order"]
    examiners = individual["examiners"]
    num_sessions = len(sessions)
    total_days = math.ceil(num_sessions / MAX_SESI_PER_HARI)

    penalty = 0.0
    examiner_counts = {d: 0 for d in dosen_codes}
    target_examiner = (num_sessions * 2) / len(dosen_codes)

    for day_idx in range(total_days):
        hari_ke = day_idx + 1
        start = day_idx * MAX_SESI_PER_HARI
        end = min(start + MAX_SESI_PER_HARI, num_sessions)
        day_slots = order[start:end]

        daily_dosen_sessions = {d: [] for d in dosen_codes}
        group_count_today = 0

        for pos_in_day, sess_idx in enumerate(day_slots):
            sesi_ke = pos_in_day + 1
            sess = sessions[sess_idx]
            pemb = sess["pembimbing"]
            p1, p2 = examiners[sess_idx]

            if sess["tipe"] == "Kelompok":
                group_count_today += 1

            for d in (pemb, p1, p2):
                daily_dosen_sessions[d].append(sesi_ke)
                if (d, hari_ke, sesi_ke) in unavailable_set:
                    penalty += PENALTY_UNAVAILABLE

            examiner_counts[p1] += 1
            examiner_counts[p2] += 1

        if group_count_today > 1:
            penalty += (group_count_today - 1) * PENALTY_GROUP_CLUMPING

        for d, s_list in daily_dosen_sessions.items():
            if len(s_list) > 2:
                penalty += (len(s_list) - 2) * PENALTY_OVER_DAILY_LIMIT
            for i in range(len(s_list) - 1):
                if s_list[i + 1] - s_list[i] == 1:
                    penalty += PENALTY_CONSECUTIVE_DOSEN

    for d, count in examiner_counts.items():
        penalty += abs(count - target_examiner) * PENALTY_EXAMINER_BALANCE

    return 1.0 / (1.0 + penalty), penalty


def tournament_selection(population, fitnesses, k=3):
    selected = random.sample(range(len(population)), k)
    best_idx = max(selected, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def order_crossover(parent1, parent2):
    size = len(parent1["order"])
    a, b = sorted(random.sample(range(size), 2))
    child_order = [-1] * size
    child_order[a:b] = parent1["order"][a:b]
    p2_rem = [item for item in parent2["order"] if item not in child_order[a:b]]

    ptr = 0
    for i in range(size):
        if child_order[i] == -1:
            child_order[i] = p2_rem[ptr]
            ptr += 1

    child_examiners = [
        parent1["examiners"][i] if random.random() < 0.5 else parent2["examiners"][i]
        for i in range(size)
    ]
    return {"order": child_order, "examiners": child_examiners}


def mutate(individual, sessions, dosen_codes, unavailable_set, mutation_rate=0.25):
    size = len(individual["order"])
    if random.random() < mutation_rate:
        i, j = random.sample(range(size), 2)
        individual["order"][i], individual["order"][j] = (
            individual["order"][j],
            individual["order"][i],
        )
    if random.random() < mutation_rate:
        sess_idx = random.randrange(size)
        slot_idx = individual["order"].index(sess_idx)
        hari_ke = (slot_idx // MAX_SESI_PER_HARI) + 1
        sesi_ke = (slot_idx % MAX_SESI_PER_HARI) + 1
        pembimbing = sessions[sess_idx]["pembimbing"]
        individual["examiners"][sess_idx] = pick_valid_examiners(
            pembimbing, dosen_codes, hari_ke, sesi_ke, unavailable_set
        )


def optimize_schedule(dosen_codes, kode_to_nama, sessions, unique_dates, unavailable_set, pop_size=120, generations=500):
    num_sessions = len(sessions)
    population = [create_individual(sessions, dosen_codes, unavailable_set) for _ in range(pop_size)]

    best_individual = None
    best_fitness = -1.0
    best_penalty = float("inf")
    stopped_gen = generations

    for gen in range(generations):
        evaluated = [evaluate_fitness(ind, sessions, dosen_codes, unavailable_set) for ind in population]
        fitnesses = [ev[0] for ev in evaluated]
        penalties = [ev[1] for ev in evaluated]

        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_penalty = penalties[gen_best_idx]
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
            else:
                child = {"order": p1["order"][:], "examiners": p1["examiners"][:]}
            mutate(child, sessions, dosen_codes, unavailable_set, 0.25)
            next_population.append(child)

        population = next_population

    # Susun baris tabel jadwal
    schedule_rows = []
    total_days = math.ceil(num_sessions / MAX_SESI_PER_HARI)

    for day_idx in range(total_days):
        hari_ke = day_idx + 1
        date_info = unique_dates.iloc[day_idx]
        tanggal_str = pd.to_datetime(date_info["tanggal"]).strftime("%Y-%m-%d")
        nama_hari = str(date_info["hari"]).capitalize()
        current_time = datetime.strptime(JAM_MULAI_HARIAN, "%H:%M")

        start = day_idx * MAX_SESI_PER_HARI
        end = min(start + MAX_SESI_PER_HARI, num_sessions)

        for pos_in_day, sess_idx in enumerate(best_individual["order"][start:end]):
            sesi_ke = pos_in_day + 1
            sess = sessions[sess_idx]
            p1, p2 = best_individual["examiners"][sess_idx]
            end_time = current_time + timedelta(minutes=sess["durasi"])

            schedule_rows.append({
                "hari_ke": f"Hari {hari_ke}",
                "tanggal": f"{nama_hari}, {tanggal_str}",
                "sesi": f"Sesi {sesi_ke}",
                "waktu": f"{current_time.strftime('%H:%M')} - {end_time.strftime('%H:%M')}",
                "durasi": f"{sess['durasi']} mnt",
                "jenis": sess["tipe"],
                "mahasiswa": sess["peserta"],
                "pembimbing": f"{sess['pembimbing']} - {kode_to_nama[sess['pembimbing']]}",
                "penguji_1": f"{p1} - {kode_to_nama[p1]}",
                "penguji_2": f"{p2} - {kode_to_nama[p2]}",
                "raw_hari": hari_ke,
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

    return schedule_rows, rekap_rows, best_fitness, best_penalty, stopped_gen


# ==============================================================================
# 3. ANTARMUKA PENGGUNA GRAFIS (GUI TKINTER)
# ==============================================================================
class PenjadwalanSidangApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Optimasi Jadwal Sidang Proposal - Genetic Algorithm")
        self.root.geometry("1360x760")

        try:
            self.dosen_codes, self.kode_to_nama, self.sessions, self.unique_dates = load_data()
        except Exception as e:
            messagebox.showerror("Error Memuat Dataset", f"Gagal membaca file Excel:\n{e}")
            self.root.destroy()
            return

        self.unavailability_list = []  # List of dict {"kode": str, "hari": int, "sesi": int|None}
        self.all_schedule_rows = []

        self._build_ui()
        self.jalankan_optimasi()  # Langsung generate jadwal awal saat aplikasi dibuka

    def _build_ui(self):
        # Style tabel
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

        # Container Utama (Kiri: Panel Kontrol & Constraint, Kanan: Tabel Hasil)
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ================= PANEL KIRI =================
        left_frame = ttk.Frame(main_pane, width=340)
        main_pane.add(left_frame, weight=1)

        # Box 1: Parameter GA
        param_group = ttk.LabelFrame(left_frame, text=" 1. Parameter Genetic Algorithm ", padding=10)
        param_group.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(param_group, text="Ukuran Populasi:").grid(row=0, column=0, sticky="w", pady=3)
        self.var_pop = tk.IntVar(value=120)
        ttk.Entry(param_group, textvariable=self.var_pop, width=10).grid(row=0, column=1, sticky="e", pady=3)

        ttk.Label(param_group, text="Maksimal Generasi:").grid(row=1, column=0, sticky="w", pady=3)
        self.var_gen = tk.IntVar(value=500)
        ttk.Entry(param_group, textvariable=self.var_gen, width=10).grid(row=1, column=1, sticky="e", pady=3)

        # Box 2: Panel Dinamis Ketidaktersediaan Dosen
        unavail_group = ttk.LabelFrame(left_frame, text=" 2. Panel Ketidaktersediaan Dosen (Dinamis) ", padding=10)
        unavail_group.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        ttk.Label(unavail_group, text="Pilih Dosen:").pack(anchor="w")
        dosen_options = [f"{k} - {self.kode_to_nama[k]}" for k in self.dosen_codes]
        self.cb_dosen = ttk.Combobox(unavail_group, values=dosen_options, state="readonly")
        self.cb_dosen.current(0)
        self.cb_dosen.pack(fill=tk.X, pady=(2, 8))

        ttk.Label(unavail_group, text="Pilih Hari (Hari ke-1 s/d 10):").pack(anchor="w")
        total_days = math.ceil(len(self.sessions) / MAX_SESI_PER_HARI)
        hari_options = []
        for idx in range(total_days):
            tgl = pd.to_datetime(self.unique_dates.iloc[idx]["tanggal"]).strftime("%d %b %Y")
            hari_nm = str(self.unique_dates.iloc[idx]["hari"]).capitalize()
            hari_options.append(f"Hari {idx + 1} ({hari_nm}, {tgl})")
        self.cb_hari = ttk.Combobox(unavail_group, values=hari_options, state="readonly")
        self.cb_hari.current(0)
        self.cb_hari.pack(fill=tk.X, pady=(2, 8))

        ttk.Label(unavail_group, text="Pilih Sesi:").pack(anchor="w")
        sesi_options = ["Semua Sesi (Seharian)", "Sesi 1", "Sesi 2", "Sesi 3", "Sesi 4"]
        self.cb_sesi = ttk.Combobox(unavail_group, values=sesi_options, state="readonly")
        self.cb_sesi.current(0)
        self.cb_sesi.pack(fill=tk.X, pady=(2, 8))

        btn_frame = ttk.Frame(unavail_group)
        btn_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(btn_frame, text="+ Tambah Batasan", command=self.tambah_batasan).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(btn_frame, text="Hapus Terpilih", command=self.hapus_batasan).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(3, 0))

        ttk.Label(unavail_group, text="Daftar Batasan Aktif:").pack(anchor="w")
        self.listbox_unavail = tk.Listbox(unavail_group, height=8, font=("Segoe UI", 9))
        self.listbox_unavail.pack(fill=tk.BOTH, expand=True, pady=(2, 0))

        # Tombol Eksekusi Utama
        self.btn_run = ttk.Button(
            left_frame,
            text="▶ JALANKAN OPTIMASI JADWAL (GA)",
            command=self.jalankan_optimasi
        )
        self.btn_run.pack(fill=tk.X, ipady=8)

        # ================= PANEL KANAN =================
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=4)

        # Bar Status & Filter
        top_bar = ttk.Frame(right_frame)
        top_bar.pack(fill=tk.X, pady=(0, 8))

        self.lbl_status = ttk.Label(
            top_bar,
            text="Status: Menunggu optimasi...",
            font=("Segoe UI", 10, "bold"),
            foreground="#1a5fb4"
        )
        self.lbl_status.pack(side=tk.LEFT)

        filter_box = ttk.Frame(top_bar)
        filter_box.pack(side=tk.RIGHT)
        ttk.Label(filter_box, text="Filter Hari:").pack(side=tk.LEFT, padx=(0, 4))
        self.cb_filter_hari = ttk.Combobox(
            filter_box,
            values=["Semua Hari"] + [f"Hari {i}" for i in range(1, total_days + 1)],
            state="readonly",
            width=12
        )
        self.cb_filter_hari.current(0)
        self.cb_filter_hari.pack(side=tk.LEFT, padx=(0, 10))
        self.cb_filter_hari.bind("<<ComboboxSelected>>", lambda e: self.render_tabel_jadwal())

        ttk.Label(filter_box, text="Filter Dosen:").pack(side=tk.LEFT, padx=(0, 4))
        self.cb_filter_dosen = ttk.Combobox(
            filter_box,
            values=["Semua Dosen"] + self.dosen_codes,
            state="readonly",
            width=13
        )
        self.cb_filter_dosen.current(0)
        self.cb_filter_dosen.pack(side=tk.LEFT)
        self.cb_filter_dosen.bind("<<ComboboxSelected>>", lambda e: self.render_tabel_jadwal())

        # Notebook (Tab 1: Tabel Jadwal Sidang, Tab 2: Tabel Rekap Beban Dosen)
        notebook = ttk.Notebook(right_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # --- TAB 1: JADWAL SIDANG ---
        tab_jadwal = ttk.Frame(notebook)
        notebook.add(tab_jadwal, text="  Tabel Jadwal Sidang (40 Sesi)  ")

        cols_jadwal = ("hari_ke", "tanggal", "sesi", "waktu", "durasi", "jenis", "mahasiswa", "pembimbing", "penguji_1", "penguji_2")
        self.tree_jadwal = ttk.Treeview(tab_jadwal, columns=cols_jadwal, show="headings")

        headers_jadwal = {
            "hari_ke": ("Hari", 65),
            "tanggal": ("Tanggal", 135),
            "sesi": ("Sesi", 60),
            "waktu": ("Waktu", 100),
            "durasi": ("Durasi", 65),
            "jenis": ("Jenis", 75),
            "mahasiswa": ("Mahasiswa / Kelompok", 240),
            "pembimbing": ("Dosen Pembimbing", 180),
            "penguji_1": ("Dosen Penguji 1", 180),
            "penguji_2": ("Dosen Penguji 2", 180),
        }
        for col, (title, width) in headers_jadwal.items():
            self.tree_jadwal.heading(col, text=title)
            self.tree_jadwal.column(col, width=width, anchor="w" if col in ("mahasiswa", "pembimbing", "penguji_1", "penguji_2") else "center")

        self.tree_jadwal.tag_configure("kelompok", background="#eef6ff")
        self.tree_jadwal.tag_configure("individu", background="#ffffff")

        scroll_y1 = ttk.Scrollbar(tab_jadwal, orient=tk.VERTICAL, command=self.tree_jadwal.yview)
        scroll_x1 = ttk.Scrollbar(tab_jadwal, orient=tk.HORIZONTAL, command=self.tree_jadwal.xview)
        self.tree_jadwal.configure(yscrollcommand=scroll_y1.set, xscrollcommand=scroll_x1.set)

        scroll_y1.pack(side=tk.RIGHT, fill=tk.Y)
        scroll_x1.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree_jadwal.pack(fill=tk.BOTH, expand=True)

        # --- TAB 2: REKAP BEBAN DOSEN ---
        tab_rekap = ttk.Frame(notebook)
        notebook.add(tab_rekap, text="  Rekapitulasi Beban Dosen  ")

        cols_rekap = ("kode", "nama", "bimbing", "uji", "total")
        self.tree_rekap = ttk.Treeview(tab_rekap, columns=cols_rekap, show="headings")

        headers_rekap = {
            "kode": ("Kode Dosen", 110),
            "nama": ("Nama Lengkap Dosen", 280),
            "bimbing": ("Jumlah Membimbing", 160),
            "uji": ("Jumlah Menguji", 160),
            "total": ("Total Kehadiran Sidang", 180),
        }
        for col, (title, width) in headers_rekap.items():
            self.tree_rekap.heading(col, text=title)
            self.tree_rekap.column(col, width=width, anchor="w" if col == "nama" else "center")

        self.tree_rekap.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def tambah_batasan(self):
        kode = self.cb_dosen.get().split(" - ")[0].strip()
        hari_idx = self.cb_hari.current() + 1
        sesi_idx = self.cb_sesi.current()  # 0 = Seharian, 1..4 = Sesi 1..4
        sesi_val = None if sesi_idx == 0 else sesi_idx

        entry = {"kode": kode, "hari": hari_idx, "sesi": sesi_val}
        if entry in self.unavailability_list:
            return

        self.unavailability_list.append(entry)
        label_sesi = "Seharian" if sesi_val is None else f"Sesi {sesi_val}"
        self.listbox_unavail.insert(tk.END, f"[{kode}] Tidak tersedia: Hari {hari_idx} ({label_sesi})")

    def hapus_batasan(self):
        sel = self.listbox_unavail.curselection()
        if not sel:
            return
        idx = sel[0]
        self.listbox_unavail.delete(idx)
        self.unavailability_list.pop(idx)

    def jalankan_optimasi(self):
        self.btn_run.config(state=tk.DISABLED)
        self.lbl_status.config(text="Status: Sedang menjalankan Genetic Algorithm...", foreground="#c64600")
        self.root.update_idletasks()

        unavailable_set = set()
        for item in self.unavailability_list:
            if item["sesi"] is None:
                for s in range(1, MAX_SESI_PER_HARI + 1):
                    unavailable_set.add((item["kode"], item["hari"], s))
            else:
                unavailable_set.add((item["kode"], item["hari"], item["sesi"]))

        schedule_rows, rekap_rows, best_fitness, best_penalty, stopped_gen = optimize_schedule(
            self.dosen_codes,
            self.kode_to_nama,
            self.sessions,
            self.unique_dates,
            unavailable_set,
            pop_size=self.var_pop.get(),
            generations=self.var_gen.get(),
        )

        self.all_schedule_rows = schedule_rows
        self.render_tabel_jadwal()
        self.render_tabel_rekap(rekap_rows)

        status_color = "#26a269" if best_penalty == 0 else "#c64600"
        self.lbl_status.config(
            text=f"Selesai (Gen {stopped_gen}) | Fitness: {best_fitness:.4f} | Total Penalti: {best_penalty:.1f}",
            foreground=status_color
        )
        self.btn_run.config(state=tk.NORMAL)

    def render_tabel_jadwal(self):
        for item in self.tree_jadwal.get_children():
            self.tree_jadwal.delete(item)

        filter_hari = self.cb_filter_hari.get()
        filter_dosen = self.cb_filter_dosen.get()

        for row in self.all_schedule_rows:
            if filter_hari != "Semua Hari" and row["hari_ke"] != filter_hari:
                continue
            if filter_dosen != "Semua Dosen" and filter_dosen not in row["raw_dosen"]:
                continue

            tag = "kelompok" if row["jenis"] == "Kelompok" else "individu"
            self.tree_jadwal.insert(
                "",
                tk.END,
                values=(
                    row["hari_ke"],
                    row["tanggal"],
                    row["sesi"],
                    row["waktu"],
                    row["durasi"],
                    row["jenis"],
                    row["mahasiswa"],
                    row["pembimbing"],
                    row["penguji_1"],
                    row["penguji_2"],
                ),
                tags=(tag,)
            )

    def render_tabel_rekap(self, rekap_rows):
        for item in self.tree_rekap.get_children():
            self.tree_rekap.delete(item)

        for r in rekap_rows:
            self.tree_rekap.insert(
                "",
                tk.END,
                values=(r["kode"], r["nama"], r["bimbing"], r["uji"], r["total"])
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = PenjadwalanSidangApp(root)
    root.mainloop()