import math
import random

from backend.common import (
    build_schedule_and_rekap,
    create_initial_solution,
    evaluate_solution,
    get_slot_info,
    pick_valid_examiners,
    repair_solution,
)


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
        swap_limit = num_sessions if not unavailable_set else total_slots
        i, j = random.sample(range(swap_limit), 2)
        neighbor["order"][i], neighbor["order"][j] = neighbor["order"][j], neighbor["order"][i]
        repair_solution(neighbor, sessions, dosen_codes, unavailable_set)

    elif r < 0.75:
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
    total_days = len(unique_dates)

    current_sol = create_initial_solution(sessions, dosen_codes, unavailable_set, total_days)
    current_fit, current_pen, current_hard = evaluate_solution(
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
            n_fit, n_pen, n_hard = evaluate_solution(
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

    schedule_rows, rekap_rows, max_day_used, total_active_days = build_schedule_and_rekap(
        best_sol, dosen_codes, kode_to_nama, sessions, unique_dates
    )

    return {
        "schedule": schedule_rows,
        "rekap": rekap_rows,
        "fitness": best_fitness,
        "penalty": best_penalty,
        "hard_violations": best_hard_violations,
        "progress_text": f"Selesai pada {total_iterations} iterasi (T akhir: {temp:.2f})",
        "max_day": max_day_used,
        "active_days": total_active_days,
    }
