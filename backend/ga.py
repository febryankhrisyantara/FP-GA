import random
import numpy as np

from backend.common import (
    build_schedule_and_rekap,
    create_initial_solution,
    evaluate_solution,
    get_slot_info,
    pick_valid_examiners,
    repair_solution,
)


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

    repair_solution(individual, sessions, dosen_codes, unavailable_set)


def optimize_schedule_ga(
    dosen_codes,
    kode_to_nama,
    sessions,
    unique_dates,
    unavailable_set,
    pop_size=120,
    generations=500,
):
    total_days = len(unique_dates)
    population = [
        create_initial_solution(sessions, dosen_codes, unavailable_set, total_days)
        for _ in range(pop_size)
    ]

    best_individual = None
    best_fitness = -1.0
    best_penalty = float("inf")
    best_hard_violations = 999
    stopped_gen = generations

    for gen in range(generations):
        evaluated = [
            evaluate_solution(ind, sessions, dosen_codes, unavailable_set, total_days)
            for ind in population
        ]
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
                repair_solution(child, sessions, dosen_codes, unavailable_set)
            else:
                child = {"order": p1["order"][:], "examiners": p1["examiners"][:]}
            mutate(child, sessions, dosen_codes, unavailable_set, 0.25)
            next_population.append(child)

        population = next_population

    schedule_rows, rekap_rows, max_day_used, total_active_days = build_schedule_and_rekap(
        best_individual, dosen_codes, kode_to_nama, sessions, unique_dates
    )

    return {
        "schedule": schedule_rows,
        "rekap": rekap_rows,
        "fitness": best_fitness,
        "penalty": best_penalty,
        "hard_violations": best_hard_violations,
        "progress_text": f"Selesai pada Generasi ke-{stopped_gen}",
        "max_day": max_day_used,
        "active_days": total_active_days,
    }
