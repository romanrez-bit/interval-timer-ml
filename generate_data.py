import numpy as np
import pandas as pd

np.random.seed(42)

n_workouts = 60
circuits_per_workout = 8

duration_presets = [
    (30, 15),
    (40, 20),
    (45, 25),
    (20, 10),
]

rows = []

for workout_id in range(n_workouts):
    work_duration, rest_duration = duration_presets[np.random.randint(len(duration_presets))]

    # Раньше усталость нарастала одинаково у всех — теперь у каждой
    # тренировки СВОЙ темп усталости и своя стартовая форма.
    # Это разрывает жёсткую связь между номером круга и RPE.
    fatigue_rate = np.random.uniform(0.1, 0.7)   # у кого-то усталость растёт быстро, у кого-то медленно
    starting_rpe = np.random.uniform(4, 7)        # кто-то начинает бодрым, кто-то уже уставшим

    previous_rpe = starting_rpe

    for circuit_number in range(1, circuits_per_workout + 1):
        base_rpe = starting_rpe + circuit_number * fatigue_rate
        rpe = np.clip(base_rpe + np.random.normal(0, 0.3), 4, 10)
        rpe = round(rpe * 2) / 2

        if rpe >= 8:
            extra_pause = max(0, np.random.normal(15, 8))
        elif rpe >= 7:
            extra_pause = max(0, np.random.normal(5, 5))
        else:
            extra_pause = max(0, np.random.normal(0, 2))
        extra_pause = round(extra_pause)

        rows.append({
            "workout_id": workout_id,
            "circuit_number": circuit_number,
            "work_duration": work_duration,
            "rest_duration": rest_duration,
            "rpe": rpe,
            "previous_rpe": previous_rpe,
            "extra_pause_duration": extra_pause,
            "actual_rest_needed": rest_duration + extra_pause
        })

        previous_rpe = rpe

df = pd.DataFrame(rows)
df.to_csv("synthetic_workouts.csv", index=False)

print(f"Готово! Сгенерировано {len(df)} записей кругов из {n_workouts} тренировок.")
print("Использованные комбинации work/rest:")
print(df.groupby(["work_duration", "rest_duration"])["workout_id"].nunique())
print()
print(df.head(10))