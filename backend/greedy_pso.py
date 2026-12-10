import math
import random
import numpy as np

from backend.common import (
    MAX_SESI_PER_HARI,
    PENALTY_CONSECUTIVE_DOSEN,
    PENALTY_EXAMINER_BALANCE,
    PENALTY_GROUP_CLUMPING,
    PENALTY_LATE_DAY,
    PENALTY_OVER_DAILY_LIMIT,
    PENALTY_UNAVAILABLE,
    build_schedule_and_rekap,
    evaluate_solution,
    get_slot_info,
)


# Menyusun satu urutan jadwal awal secara Greedy dengan mendahulukan sesi kelompok dan pembimbing dengan slot tersedia paling sedikit.
# Setiap sesi ditempatkan ke slot kosong dengan estimasi penalti terkecil, lalu sisa slot diisi indeks kosong (dummy).
def build_greedy_order(sessions, total_days, unavailable_set):
    num_sessions = len(sessions)
    total_slots = total_days * MAX_SESI_PER_HARI
    if num_sessions == 0:
        return list(range(total_slots))

    min_ideal_days = math.ceil(num_sessions / MAX_SESI_PER_HARI)

    # Hitung ketersediaan slot per pembimbing untuk prioritas Most Constrained Variable
    pemb_available_count = {}
    for sess in sessions:
        pemb = sess["pembimbing"]
        if pemb not in pemb_available_count:
            avail = 0
            for slot_idx in range(total_slots):
                hari_ke, sesi_ke = get_slot_info(slot_idx)
                if (pemb, hari_ke, sesi_ke) not in unavailable_set:
                    avail += 1
            pemb_available_count[pemb] = avail

    session_indices = sorted(
        range(num_sessions),
        key=lambda idx: (
            0 if sessions[idx]["tipe"] == "Kelompok" else 1,
            pemb_available_count[sessions[idx]["pembimbing"]],
            idx,
        ),
    )

    order = [None] * total_slots
    pemb_day_slots = [dict() for _ in range(total_days)]
    group_day_count = [0] * total_days

    for sess_idx in session_indices:
        sess = sessions[sess_idx]
        pemb = sess["pembimbing"]
        is_group = sess["tipe"] == "Kelompok"

        best_slot = None
        best_cost = float("inf")

        for slot_idx in range(total_slots):
            if order[slot_idx] is not None:
                continue

            hari_ke, sesi_ke = get_slot_info(slot_idx)
            day_idx = hari_ke - 1
            cost = slot_idx * 1e-4  # Tie-breaker: prioritaskan slot lebih awal

            if (pemb, hari_ke, sesi_ke) in unavailable_set:
                cost += PENALTY_UNAVAILABLE

            existing_slots = pemb_day_slots[day_idx].get(pemb, [])
            if len(existing_slots) >= 2:
                cost += PENALTY_OVER_DAILY_LIMIT

            if hari_ke > min_ideal_days:
                cost += (hari_ke - min_ideal_days) * PENALTY_LATE_DAY

            if is_group and group_day_count[day_idx] >= 1:
                cost += PENALTY_GROUP_CLUMPING

            for prev_sesi in existing_slots:
                if abs(prev_sesi - sesi_ke) == 1:
                    cost += PENALTY_CONSECUTIVE_DOSEN

            if cost < best_cost:
                best_cost = cost
                best_slot = slot_idx

        order[best_slot] = sess_idx
        b_hari, b_sesi = get_slot_info(best_slot)
        b_day_idx = b_hari - 1
        pemb_day_slots[b_day_idx].setdefault(pemb, []).append(b_sesi)
        if is_group:
            group_day_count[b_day_idx] += 1

    # Isi sisa slot kosong dengan indeks dummy (num_sessions .. total_slots - 1)
    dummy_idx = num_sessions
    for slot_idx in range(total_slots):
        if order[slot_idx] is None:
            order[slot_idx] = dummy_idx
            dummy_idx += 1

    return order


# Memperbaiki urutan jadwal jika ada sesi yang menempatkan dosen pembimbing pada slot saat ia berhalangan (unavailable_set).
# Sesi yang bentrok ditukar (swap) ke slot lain yang valid tanpa merusak ketersediaan pembimbing di slot tujuan bila memungkinkan.
def repair_pembimbing_order(order, sessions, unavailable_set):
    repaired = list(order)
    if not unavailable_set:
        return repaired

    total_slots = len(repaired)
    num_sessions = len(sessions)

    for slot_idx in range(total_slots):
        sess_idx = repaired[slot_idx]
        if sess_idx >= num_sessions:
            continue

        hari_ke, sesi_ke = get_slot_info(slot_idx)
        pemb = sessions[sess_idx]["pembimbing"]
        if (pemb, hari_ke, sesi_ke) not in unavailable_set:
            continue

        valid_targets = []
        for target_idx in range(total_slots):
            if target_idx == slot_idx:
                continue
            t_hari, t_sesi = get_slot_info(target_idx)
            if (pemb, t_hari, t_sesi) in unavailable_set:
                continue

            t_sess_idx = repaired[target_idx]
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
            chosen_target = min(valid_targets)
            repaired[slot_idx], repaired[chosen_target] = (
                repaired[chosen_target],
                repaired[slot_idx],
            )

    return repaired


# Memilih 2 dosen penguji untuk setiap sesi aktif secara Greedy (bukan pembimbing sesi tersebut) berdasarkan urutan jadwal yang sudah terbentuk.
# Kandidat dipilih dari skor penalti terendah terkait pemerataan beban menguji, ketersediaan, batas maksimal 2 sesi/hari, dan sesi berturut-turut.
def assign_examiners_greedy(order, sessions, dosen_codes, unavailable_set, total_days):
    num_sessions = len(sessions)
    examiners = [None] * num_sessions
    examiner_counts = {d: 0 for d in dosen_codes}

    # Pre-populasi posisi aktif harian untuk seluruh pembimbing (selaras dengan evaluate_solution)
    daily_dosen_active_pos = [{d: [] for d in dosen_codes} for _ in range(total_days)]
    active_sessions_meta = []

    for day_idx in range(total_days):
        hari_ke = day_idx + 1
        start = day_idx * MAX_SESI_PER_HARI
        end = start + MAX_SESI_PER_HARI
        active_pos_in_day = 0

        for pos_in_day, sess_idx in enumerate(order[start:end]):
            if sess_idx >= num_sessions:
                continue
            active_pos_in_day += 1
            slot_pos_idx = pos_in_day + 1
            pemb = sessions[sess_idx]["pembimbing"]
            daily_dosen_active_pos[day_idx][pemb].append(active_pos_in_day)
            active_sessions_meta.append((day_idx, hari_ke, slot_pos_idx, active_pos_in_day, sess_idx))

    for day_idx, hari_ke, slot_pos_idx, active_pos_in_day, sess_idx in active_sessions_meta:
        pemb = sessions[sess_idx]["pembimbing"]
        candidates = []

        for d in dosen_codes:
            if d == pemb:
                continue

            cost = examiner_counts[d] * PENALTY_EXAMINER_BALANCE
            if (d, hari_ke, slot_pos_idx) in unavailable_set:
                cost += PENALTY_UNAVAILABLE

            d_positions = daily_dosen_active_pos[day_idx][d]
            if len(d_positions) >= 2:
                cost += PENALTY_OVER_DAILY_LIMIT

            for prev_pos in d_positions:
                if abs(prev_pos - active_pos_in_day) == 1:
                    cost += PENALTY_CONSECUTIVE_DOSEN

            # Tie-breaker acak tipis agar distribusi adil saat beberapa dosen memiliki skor identik
            candidates.append((cost, random.random(), d))

        candidates.sort(key=lambda item: (item[0], item[1]))
        p1, p2 = candidates[0][2], candidates[1][2]
        examiners[sess_idx] = (p1, p2)

        examiner_counts[p1] += 1
        examiner_counts[p2] += 1
        daily_dosen_active_pos[day_idx][p1].append(active_pos_in_day)
        daily_dosen_active_pos[day_idx][p2].append(active_pos_in_day)

    return examiners


# Mengonversi urutan jadwal diskrit (order) menjadi vektor bilangan desimal dalam rentang [0, 1] (Random-Key) agar dapat diproses oleh PSO.
# Item di slot lebih awal diberi nilai key lebih kecil sehingga pengurutannya kembali menghasilkan jadwal yang sama.
def _order_to_random_key(order):
    total_slots = len(order)
    key = np.empty(total_slots, dtype=np.float64)
    for slot_idx, item in enumerate(order):
        key[item] = (slot_idx + 0.5) / total_slots
    return key


# Menjalankan orkestrasi utama Hybrid Greedy + PSO mulai dari inisialisasi populasi partikel hingga iterasi evaluasi, pembaruan pBest/gBest, dan update kecepatan/posisi.
# Setelah mencapai penalti 0 atau batas iterasi maksimal, solusi terbaik dikonversi menjadi tabel jadwal final dan rekap beban dosen.
def optimize_schedule_greedy_pso(
    dosen_codes,
    kode_to_nama,
    sessions,
    unique_dates,
    unavailable_set,
    num_particles=40,
    max_iter=150,
    w=0.7,
    c1=1.5,
    c2=1.5,
):
    num_particles = max(1, int(num_particles))
    max_iter = max(1, int(max_iter))
    total_days = len(unique_dates)
    num_sessions = len(sessions)
    total_slots = total_days * MAX_SESI_PER_HARI

    rng = np.random.default_rng()

    # 1. Greedy seeding + inisialisasi populasi partikel Random-Key
    greedy_order = build_greedy_order(sessions, total_days, unavailable_set)
    greedy_key = _order_to_random_key(greedy_order)

    positions = np.empty((num_particles, total_slots), dtype=np.float64)
    positions[0] = greedy_key

    seeded_count = max(1, num_particles // 5)
    for i in range(1, min(seeded_count, num_particles)):
        noise = rng.normal(0.0, 0.08, size=total_slots)
        positions[i] = np.clip(greedy_key + noise, 0.0, 1.0)

    for i in range(min(seeded_count, num_particles), num_particles):
        # Bias ringan agar sesi aktif cenderung di slot awal, namun tetap fleksibel melebar ke Hari 11-15
        positions[i, :num_sessions] = rng.uniform(0.0, 0.8, size=num_sessions)
        positions[i, num_sessions:] = rng.uniform(0.65, 1.0, size=total_slots - num_sessions)

    velocities = rng.uniform(-0.1, 0.1, size=(num_particles, total_slots))

    pbest_positions = positions.copy()
    pbest_penalties = np.full(num_particles, float("inf"), dtype=np.float64)

    gbest_position = positions[0].copy()
    best_sol = None
    best_fitness = -1.0
    best_penalty = float("inf")
    best_hard_violations = 999
    stopped_iter = max_iter

    # 2. Iterasi utama PSO
    for iteration in range(max_iter):
        for i in range(num_particles):
            raw_order = np.argsort(positions[i]).tolist()
            repaired_order = repair_pembimbing_order(raw_order, sessions, unavailable_set)
            examiners = assign_examiners_greedy(
                repaired_order, sessions, dosen_codes, unavailable_set, total_days
            )
            candidate_sol = {"order": repaired_order, "examiners": examiners}

            fit, pen, hard_v = evaluate_solution(
                candidate_sol, sessions, dosen_codes, unavailable_set, total_days
            )

            if pen < pbest_penalties[i]:
                pbest_penalties[i] = pen
                pbest_positions[i] = positions[i].copy()

            if pen < best_penalty:
                best_penalty = pen
                best_fitness = fit
                best_hard_violations = hard_v
                gbest_position = positions[i].copy()
                best_sol = {
                    "order": candidate_sol["order"][:],
                    "examiners": candidate_sol["examiners"][:],
                }

            if best_penalty == 0.0:
                break

        if best_penalty == 0.0:
            stopped_iter = iteration + 1
            break

        # Persamaan standar update kecepatan & posisi PSO
        r1 = rng.random((num_particles, total_slots))
        r2 = rng.random((num_particles, total_slots))
        velocities = (
            float(w) * velocities
            + float(c1) * r1 * (pbest_positions - positions)
            + float(c2) * r2 * (gbest_position - positions)
        )
        velocities = np.clip(velocities, -0.3, 0.3)
        positions = np.clip(positions + velocities, 0.0, 1.0)

    schedule_rows, rekap_rows, max_day_used, total_active_days = build_schedule_and_rekap(
        best_sol, dosen_codes, kode_to_nama, sessions, unique_dates
    )

    return {
        "schedule": schedule_rows,
        "rekap": rekap_rows,
        "fitness": best_fitness,
        "penalty": best_penalty,
        "hard_violations": best_hard_violations,
        "progress_text": f"Selesai pada Iterasi ke-{stopped_iter}",
        "max_day": max_day_used,
        "active_days": total_active_days,
    }
