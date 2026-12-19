import pandas as pd
from nicegui import run, ui

from backend import (
    MAX_SESI_PER_HARI,
    build_csv_template,
    check_dosen_capacity,
    load_data,
    optimize_schedule_ga,
    optimize_schedule_greedy_pso,
    optimize_schedule_sa,
    parse_unavailability_csv,
)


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
    }

    @ui.page("/")
    def main_page():
        ui.colors(primary="#1e40af", secondary="#0f766e", accent="#d97706", positive="#15803d")

        with ui.header().classes("bg-blue-900 text-white shadow-md px-6 py-3 flex items-center justify-between"):
            with ui.row().classes("items-center gap-3"):
                ui.icon("event_note", size="28px")
                with ui.column().classes("gap-0"):
                    ui.label("Sistem Optimasi Jadwal Sidang Proposal").classes("text-lg font-bold leading-tight")
                    ui.label("Simulated Annealing, Genetic Algorithm & Greedy-PSO • Elastis 10–15 Hari • Durasi Dinamis (90 mnt / 45 mnt)").classes(
                        "text-xs text-blue-200"
                    )
            status_badge = ui.badge("Siap", color="green").classes("text-sm px-3 py-1")

        with ui.row().classes("w-full no-wrap gap-5 p-5 bg-slate-50 min-h-screen"):

            # ================= SIDEBAR KIRI =================
            with ui.column().classes("w-96 shrink-0 gap-4"):

                with ui.card().classes("w-full shadow-sm border border-slate-200"):
                    ui.label("1. Algoritma & Parameter").classes("font-bold text-slate-800 text-base")
                    sel_algo = ui.select(
                        {
                            "sa": "Simulated Annealing (SA)",
                            "ga": "Genetic Algorithm (GA)",
                            "greedy_pso": "Greedy + PSO (Hybrid)",
                        },
                        value="sa",
                        label="Pilih Algoritma",
                    ).classes("w-full")

                    # Parameter SA
                    with ui.column().classes("w-full gap-2").bind_visibility_from(sel_algo, "value", value="sa"):
                        with ui.row().classes("w-full gap-3"):
                            input_temp = ui.number("Suhu Awal (T0)", value=1000.0, min=50.0, max=10000.0, step=50.0).classes("col")
                            input_alpha = ui.number("Cooling Rate", value=0.995, min=0.80, max=0.999, step=0.005, format="%.3f").classes("col")
                        with ui.row().classes("w-full gap-3"):
                            input_iter = ui.number("Iterasi / Suhu", value=20, min=5, max=200, step=5).classes("col")
                            input_tmin = ui.number("Suhu Akhir", value=0.1, min=0.001, max=10.0, step=0.05, format="%.3f").classes("col")

                    # Parameter GA
                    with ui.row().classes("w-full gap-3").bind_visibility_from(sel_algo, "value", value="ga"):
                        input_pop = ui.number("Populasi", value=120, min=20, max=500, step=10).classes("col")
                        input_gen = ui.number("Max Generasi", value=500, min=50, max=2000, step=50).classes("col")

                    # Parameter Greedy-PSO
                    with ui.column().classes("w-full gap-2").bind_visibility_from(sel_algo, "value", value="greedy_pso"):
                        with ui.row().classes("w-full gap-3"):
                            input_particles = ui.number("Jumlah Partikel", value=40, min=10, max=200, step=5).classes("col")
                            input_pso_iter = ui.number("Max Iterasi", value=150, min=20, max=1000, step=10).classes("col")
                        with ui.row().classes("w-full gap-3"):
                            input_w = ui.number("Inertia (w)", value=0.70, min=0.10, max=1.20, step=0.05, format="%.2f").classes("col")
                            input_c1 = ui.number("Kognitif (c1)", value=1.50, min=0.10, max=3.00, step=0.10, format="%.2f").classes("col")
                            input_c2 = ui.number("Sosial (c2)", value=1.50, min=0.10, max=3.00, step=0.10, format="%.2f").classes("col")

                with ui.card().classes("w-full shadow-sm border border-slate-200"):
                    ui.label("2. Batasan Ketidaktersediaan Dosen").classes("font-bold text-slate-800 text-base")
                    ui.label("Jika banyak dosen berhalangan di Hari 1–10, jadwal otomatis meluas hingga Hari 15:").classes(
                        "text-xs text-slate-500 -mt-2"
                    )

                    dosen_opts = {k: f"{k} - {kode_to_nama[k]}" for k in dosen_codes}
                    sel_dosen = ui.select(dosen_opts, value=dosen_codes[0], label="Pilih Dosen").classes("w-full")

                    hari_opts = {}
                    for idx in range(total_days_available):
                        tgl = pd.to_datetime(unique_dates.iloc[idx]["tanggal"]).strftime("%d %b %Y")
                        hari_nm = str(unique_dates.iloc[idx]["hari"]).capitalize()
                        hari_opts[idx + 1] = f"Hari {idx + 1} ({hari_nm}, {tgl})"
                    sel_hari = ui.select(hari_opts, value=1, label="Pilih Hari (Hari 1–15)").classes("w-full")

                    sesi_opts = {
                        0: "Semua Sesi (Seharian)",
                        1: "Slot/Sesi 1",
                        2: "Slot/Sesi 2",
                        3: "Slot/Sesi 3",
                        4: "Slot/Sesi 4",
                    }
                    sel_sesi = ui.select(sesi_opts, value=0, label="Pilih Slot Sesi").classes("w-full")

                    def add_constraint():
                        sesi_val = None if sel_sesi.value == 0 else int(sel_sesi.value)
                        entry = {"kode": sel_dosen.value, "hari": int(sel_hari.value), "sesi": sesi_val}

                        is_valid, jml_bimbing, sisa_slot = check_dosen_capacity(
                            entry, state["unavailability"], sessions, total_days_available
                        )
                        if not is_valid:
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

                    ui.button("+ Tambah Batasan", on_click=add_constraint, icon="add").props("outline color=primary").classes(
                        "w-full mt-2"
                    )

                    ui.separator().classes("my-2")
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Import Batasan dari CSV").classes("text-xs font-semibold text-slate-700")
                        ui.button(
                            "Template CSV",
                            icon="download",
                            on_click=lambda: ui.download(
                                build_csv_template(dosen_codes, kode_to_nama),
                                "template_batasan_dosen.csv",
                            ),
                        ).props("flat dense size=sm color=primary")

                    ui.label('Kolom: "No.", "Dosen", "Hari Tidak Tersedia" (contoh: Senin, Rabu atau Hari 1, Hari 3)').classes(
                        "text-[11px] text-slate-500 -mt-1"
                    )

                    async def handle_csv_upload(e):
                        csv_bytes = await e.file.read()
                        result = parse_unavailability_csv(
                            csv_bytes=csv_bytes,
                            dosen_codes=dosen_codes,
                            kode_to_nama=kode_to_nama,
                            unique_dates=unique_dates,
                            sessions=sessions,
                            existing_unavailability=state["unavailability"],
                        )
                        e.sender.reset()

                        if result["errors"]:
                            for err_msg in result["errors"]:
                                ui.notify(err_msg, type="negative")
                            return

                        added_count = len(result["added"])
                        if added_count > 0:
                            state["unavailability"].extend(result["added"])
                            refresh_chips()
                            msg = f"Berhasil mengimpor {added_count} batasan dari CSV."
                            if result["skipped_duplicates"] > 0:
                                msg += f" ({result['skipped_duplicates']} duplikat dilewati)"
                            ui.notify(msg, type="positive")
                        elif result["skipped_duplicates"] > 0:
                            ui.notify(
                                f"Semua {result['skipped_duplicates']} batasan dari CSV sudah ada dalam daftar.",
                                type="info",
                            )
                        else:
                            ui.notify("Tidak ada batasan baru yang ditambahkan dari CSV.", type="warning")

                        for warn_msg in result["warnings"][:5]:
                            ui.notify(warn_msg, type="warning", timeout=6000)
                        if len(result["warnings"]) > 5:
                            ui.notify(
                                f"Terdapat {len(result['warnings']) - 5} peringatan lainnya.",
                                type="warning",
                            )

                    ui.upload(
                        label="Pilih atau tarik file CSV",
                        auto_upload=True,
                        max_file_size=1_000_000,
                        on_upload=handle_csv_upload,
                    ).props('accept=".csv,text/csv" flat bordered').classes("w-full")

                    ui.separator().classes("my-2")
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Batasan Aktif:").classes("text-xs font-semibold text-slate-700")

                        def clear_all_constraints():
                            state["unavailability"].clear()
                            refresh_chips()
                            ui.notify("Semua batasan telah dihapus.", type="info")

                        btn_clear_all = ui.button(
                            "Hapus Semua",
                            icon="delete_sweep",
                            on_click=clear_all_constraints,
                        ).props("flat dense size=sm color=negative")

                    chips_container = ui.column().classes("w-full gap-1 mt-1")

                    def refresh_chips():
                        btn_clear_all.set_visibility(len(state["unavailability"]) > 0)
                        chips_container.clear()
                        with chips_container:
                            if not state["unavailability"]:
                                ui.label("Belum ada batasan aktif (semua dosen tersedia).").classes(
                                    "text-xs italic text-slate-400"
                                )
                            for idx, item in enumerate(state["unavailability"]):
                                sesi_lbl = "Seharian" if item["sesi"] is None else f"Slot {item['sesi']}"
                                text_chip = f"{item['kode']} • {hari_opts[item['hari']]} ({sesi_lbl})"

                                def remove_item(i=idx):
                                    state["unavailability"].pop(i)
                                    refresh_chips()

                                ui.chip(
                                    text_chip,
                                    removable=True,
                                    color="red-100",
                                    text_color="red-900",
                                    icon="block",
                                ).on("remove", remove_item).classes("text-xs")

                    refresh_chips()

                btn_run = ui.button("Jalankan Optimasi Jadwal", icon="play_arrow", color="primary").classes(
                    "w-full py-3 font-bold shadow-md"
                )

            # ================= AREA KANAN =================
            with ui.column().classes("flex-1 gap-4 min-w-0"):

                with ui.row().classes("w-full gap-4"):
                    with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-blue-700"):
                        ui.label("Rentang Hari Terpakai").classes("text-xs text-slate-500 uppercase font-semibold")
                        lbl_days_used = ui.label("10 Hari (Hari 1–10)").classes("text-lg font-bold text-slate-800")
                        ui.label(f"{len(sessions)} Sesi • Maks {total_days_available} Hari Tersedia").classes(
                            "text-xs text-slate-500"
                        )

                    with ui.card().classes("flex-1 p-3 shadow-sm border-l-4 border-emerald-600"):
                        ui.label("Pelanggaran Hard Constraint").classes("text-xs text-slate-500 uppercase font-semibold")
                        lbl_hard = ui.label("-").classes("text-lg font-bold text-emerald-700")
                        lbl_progress = ui.label("Menunggu proses...").classes("text-xs text-slate-500")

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
                                search_input = ui.input(placeholder="Cari mahasiswa / dosen...").props(
                                    "dense outlined clearable"
                                ).classes("w-64")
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

                            table_jadwal.add_slot(
                                "body-cell-hari_ke",
                                """
                                <q-td :props="props">
                                    Hari {{ props.value }}
                                </q-td>
                                """,
                            )

                            table_jadwal.add_slot(
                                "body-cell-jenis",
                                """
                                <q-td :props="props">
                                    <q-badge :color="props.value === 'Kelompok' ? 'blue-8' : 'teal-6'" class="q-px-sm q-py-xs">
                                        {{ props.value }}
                                    </q-badge>
                                </q-td>
                                """,
                            )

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
                algo_labels = {
                    "sa": "SA",
                    "ga": "GA",
                    "greedy_pso": "Greedy-PSO",
                }
                algo_name = algo_labels.get(sel_algo.value, sel_algo.value)
                status_badge.text = f"Mengoptimasi ({algo_name})..."
                status_badge.props("color=orange")

                unavailable_set = set()
                for item in state["unavailability"]:
                    if item["sesi"] is None:
                        for s in range(1, MAX_SESI_PER_HARI + 1):
                            unavailable_set.add((item["kode"], item["hari"], s))
                    else:
                        unavailable_set.add((item["kode"], item["hari"], item["sesi"]))

                if sel_algo.value == "sa":
                    result = await run.io_bound(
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
                elif sel_algo.value == "greedy_pso":
                    result = await run.io_bound(
                        optimize_schedule_greedy_pso,
                        dosen_codes,
                        kode_to_nama,
                        sessions,
                        unique_dates,
                        unavailable_set,
                        int(input_particles.value),
                        int(input_pso_iter.value),
                        float(input_w.value),
                        float(input_c1.value),
                        float(input_c2.value),
                    )
                else:
                    result = await run.io_bound(
                        optimize_schedule_ga,
                        dosen_codes,
                        kode_to_nama,
                        sessions,
                        unique_dates,
                        unavailable_set,
                        int(input_pop.value),
                        int(input_gen.value),
                    )

                state["all_schedule"] = result["schedule"]
                state["rekap"] = result["rekap"]
                state["fitness"] = result["fitness"]
                state["penalty"] = result["penalty"]
                state["hard_violations"] = result["hard_violations"]

                hard_v = result["hard_violations"]
                max_day = result["max_day"]
                active_days = result["active_days"]

                lbl_days_used.text = f"{active_days} Hari Aktif (s/d Hari {max_day})"
                lbl_hard.text = f"{hard_v} Pelanggaran"
                lbl_hard.classes(
                    replace="text-lg font-bold text-emerald-700" if hard_v == 0 else "text-lg font-bold text-red-700"
                )
                lbl_progress.text = f"[{algo_name}] {result['progress_text']}"
                lbl_penalty.text = f"Penalti: {result['penalty']:.1f}"
                lbl_fitness.text = f"Nilai Fitness: {result['fitness']:.6f}"

                apply_table_filter()
                table_rekap.rows = result["rekap"]
                table_rekap.update()

                if hard_v == 0:
                    status_badge.text = f"Valid ({algo_name}) • Selesai di Hari {max_day}"
                    status_badge.props("color=green")
                    ui.notify(f"Jadwal valid ditemukan via {algo_name} (rentang hingga Hari {max_day})!", type="positive")
                else:
                    status_badge.text = f"Peringatan ({hard_v} Bentrok)"
                    status_badge.props("color=red")
                    ui.notify(f"Terdapat {hard_v} bentrok batasan karena constraint terlalu padat.", type="warning")

                btn_run.enable()

            btn_run.on_click(run_optimization_handler)
            ui.timer(0.2, run_optimization_handler, once=True)

    ui.run(title="Optimasi Jadwal Sidang - NiceGUI", port=8080, reload=False)


if __name__ in {"__main__", "__mp_main__"}:
    start_app()
