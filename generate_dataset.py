"""
Generate a synthetic hospital waiting-time dataset for educational use.

Run:
    python generate_dataset.py
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "data", "hospital_waiting_time.csv")
N_RECORDS = 800
RANDOM_SEED = 42

DEPARTMENTS = [
    "General Medicine",
    "Emergency",
    "Cardiology",
    "Orthopedics",
    "Pediatrics",
    "Dermatology",
    "ENT",
    "Gynecology",
]

DEPARTMENT_WEIGHTS = [0.22, 0.16, 0.12, 0.12, 0.12, 0.08, 0.09, 0.09]

# Typical extra minutes by department (operational, not clinical).
DEPARTMENT_BASE = {
    "General Medicine": 12,
    "Emergency": 20,
    "Cardiology": 15,
    "Orthopedics": 17,
    "Pediatrics": 9,
    "Dermatology": 6,
    "ENT": 8,
    "Gynecology": 11,
}

GENDERS = ["Female", "Male", "Other"]
GENDER_WEIGHTS = [0.51, 0.47, 0.02]
APPOINTMENT_TYPES = ["Walk-in", "Scheduled", "Follow-up", "Referral"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _arrival_times(n: int, rng: np.random.Generator) -> list[str]:
    """Sample arrival clock times during typical clinic/ED hours."""
    start = datetime(2024, 1, 1, 7, 0)
    minutes = rng.integers(0, 14 * 60, size=n)
    return [(start + timedelta(minutes=int(m))).strftime("%H:%M") for m in minutes]


def generate_dataframe(n: int = N_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    departments = rng.choice(DEPARTMENTS, size=n, p=DEPARTMENT_WEIGHTS)
    ages = np.clip(rng.normal(42, 18, size=n).astype(int), 1, 95)
    genders = rng.choice(GENDERS, size=n, p=GENDER_WEIGHTS)
    days = rng.choice(DAYS, size=n)

    patients_ahead = rng.poisson(6, size=n)
    patients_ahead = np.clip(patients_ahead, 0, 28)

    doctor_avail = np.clip(rng.normal(7.2, 1.8, size=n), 1, 10)
    staff_avail = np.clip(rng.normal(7.0, 1.7, size=n), 1, 10)

    emergency = rng.choice(["Yes", "No"], size=n, p=[0.22, 0.78])
    appointment = rng.choice(APPOINTMENT_TYPES, size=n, p=[0.38, 0.32, 0.20, 0.10])
    consult = np.clip(rng.normal(18, 7, size=n), 5, 60)

    weekend = np.isin(days, ["Saturday", "Sunday"]).astype(float)
    dept_base = np.array([DEPARTMENT_BASE[d] for d in departments])
    emergency_flag = (emergency == "Yes").astype(float)
    walk_in = (appointment == "Walk-in").astype(float)

    noise = rng.normal(0, 6.5, size=n)

    waiting = (
        8.0
        + patients_ahead * 2.85
        + (10 - doctor_avail) * 1.55
        + (10 - staff_avail) * 1.05
        + consult * 0.22
        + dept_base
        + weekend * 4.5
        + walk_in * 5.0
        + ages * 0.04
        - emergency_flag * 7.0
        + noise
    )
    waiting = np.clip(waiting, 3, 165)

    # A small number of unusually long waits (kept as outliers, not deleted).
    n_outliers = 12
    outlier_idx = rng.choice(n, size=n_outliers, replace=False)
    waiting[outlier_idx] = rng.uniform(175, 240, size=n_outliers)

    df = pd.DataFrame(
        {
            "Patient_ID": [f"P{str(i + 1).zfill(4)}" for i in range(n)],
            "Age": ages,
            "Gender": genders,
            "Department": departments,
            "Arrival_Time": _arrival_times(n, rng),
            "Day_of_Week": days,
            "Number_of_Patients_Ahead": patients_ahead,
            "Doctor_Availability": np.round(doctor_avail, 1),
            "Staff_Availability": np.round(staff_avail, 1),
            "Emergency_Case": emergency,
            "Appointment_Type": appointment,
            "Consultation_Duration": np.round(consult, 1),
            "Waiting_Time": np.round(waiting, 1),
        }
    )

    # Sprinkle a few missing values so preprocessing can be demonstrated.
    miss_rows = rng.choice(n, size=8, replace=False)
    df.loc[miss_rows[:3], "Age"] = np.nan
    df.loc[miss_rows[3:6], "Doctor_Availability"] = np.nan
    df.loc[miss_rows[6:], "Appointment_Type"] = np.nan

    # Two exact duplicate rows (excluding Patient_ID uniqueness after copy).
    dup = df.iloc[[10, 25]].copy()
    dup["Patient_ID"] = [f"P{str(n + 1).zfill(4)}", f"P{str(n + 2).zfill(4)}"]
    df = pd.concat([df, dup], ignore_index=True)

    return df


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = generate_dataframe()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
