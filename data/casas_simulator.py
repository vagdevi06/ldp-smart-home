"""
CASAS Smart Home Dataset Simulator
====================================
Generates a realistic synthetic dataset that mimics the CASAS smart home
activity dataset (Washington State University).

Simulates 30 days of sensor events from a 3-bedroom home including:
  - PIR motion sensors in each room
  - Door/window contact sensors  
  - Temperature and humidity sensors
  - Activity labels (Activities of Daily Living)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

ACTIVITIES = [
    "sleeping", "cooking", "eating", "working_at_desk",
    "watching_tv", "exercising", "bathing", "away_from_home",
]

ACTIVITY_DURATIONS = {
    "sleeping":        (480, 60),
    "cooking":         (30,  10),
    "eating":          (20,  8),
    "working_at_desk": (60,  30),
    "watching_tv":     (90,  40),
    "exercising":      (40,  15),
    "bathing":         (15,  5),
    "away_from_home":  (120, 60),
}

ACTIVITY_TIME_WEIGHTS = {
    "sleeping":        [5,5,5,5,5,5,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,4],
    "cooking":         [0,0,0,0,0,0,1,2,1,0,0,1,2,1,0,0,1,3,2,1,0,0,0,0],
    "eating":          [0,0,0,0,0,0,0,1,2,0,0,0,2,2,0,0,0,2,3,1,0,0,0,0],
    "working_at_desk": [0,0,0,0,0,0,0,1,2,3,3,2,1,2,3,3,2,1,0,0,0,0,0,0],
    "watching_tv":     [0,0,0,0,0,0,0,0,0,0,1,1,0,0,1,1,2,2,3,3,2,2,1,0],
    "exercising":      [0,0,0,0,0,0,1,2,1,1,0,0,0,0,0,1,1,1,0,0,0,0,0,0],
    "bathing":         [0,0,0,0,0,0,1,3,1,0,0,0,0,0,0,0,0,0,1,2,1,1,0,0],
    "away_from_home":  [0,0,0,0,0,0,0,0,1,2,2,2,1,2,2,2,1,1,0,0,0,0,0,0],
}

ACTIVITY_SENSOR_MAP = {
    "sleeping":        ["motion_bedroom", "door_bedroom", "temp_bedroom"],
    "cooking":         ["motion_kitchen", "temp_living", "humidity_living"],
    "eating":          ["motion_kitchen", "motion_living"],
    "working_at_desk": ["motion_living",  "temp_living"],
    "watching_tv":     ["motion_living",  "temp_living"],
    "exercising":      ["motion_living",  "motion_hallway"],
    "bathing":         ["motion_bathroom","humidity_living"],
    "away_from_home":  ["door_front"],
}

SENSOR_TYPES = {
    "motion_bedroom":  "binary",
    "motion_kitchen":  "binary",
    "motion_living":   "binary",
    "motion_bathroom": "binary",
    "motion_hallway":  "binary",
    "door_front":      "binary",
    "door_bedroom":    "binary",
    "temp_living":     "continuous",
    "temp_bedroom":    "continuous",
    "humidity_living": "continuous",
}

SENSOR_PARAMS = {
    "temp_living":     (21.0, 1.5, 15.0, 30.0),
    "temp_bedroom":    (19.5, 1.5, 14.0, 28.0),
    "humidity_living": (45.0, 8.0, 20.0, 80.0),
}


class CASASSimulator:

    def __init__(self, n_days=30, seed=42):
        self.n_days = n_days
        self.rng = np.random.default_rng(seed)
        self.start = datetime(2024, 1, 1)

    def _sample_activity(self, hour):
        weights = np.array([ACTIVITY_TIME_WEIGHTS[a][hour] for a in ACTIVITIES], dtype=float)
        weights /= weights.sum()
        return self.rng.choice(ACTIVITIES, p=weights)

    def _generate_timeline(self):
        records = []
        t = self.start
        end = self.start + timedelta(days=self.n_days)
        while t < end:
            activity = self._sample_activity(t.hour)
            mean_d, std_d = ACTIVITY_DURATIONS[activity]
            duration = max(5, int(self.rng.normal(mean_d, std_d)))
            end_t = min(t + timedelta(minutes=duration), end)
            records.append({"start_time": t, "end_time": end_t, "activity": activity})
            t = end_t
        return pd.DataFrame(records)

    def _binary_events(self, activity, start, end):
        events = []
        sensors = [s for s in ACTIVITY_SENSOR_MAP.get(activity, [])
                   if SENSOR_TYPES.get(s) == "binary"]
        for sensor in sensors:
            t = start
            while t < end:
                events.append({"timestamp": t, "sensor": sensor,
                                "value": 1, "type": "binary", "activity": activity})
                t += timedelta(seconds=int(self.rng.integers(30, 120)))
        return events

    def _continuous_readings(self, activity, start, end):
        events = []
        sensors = [s for s in ACTIVITY_SENSOR_MAP.get(activity, [])
                   if SENSOR_TYPES.get(s) == "continuous"]
        t = start
        while t < end:
            for sensor in sensors:
                if sensor in SENSOR_PARAMS:
                    mean, std, vmin, vmax = SENSOR_PARAMS[sensor]
                    val = float(np.clip(self.rng.normal(mean, std), vmin, vmax))
                    events.append({"timestamp": t, "sensor": sensor,
                                   "value": round(val, 2), "type": "continuous",
                                   "activity": activity})
            t += timedelta(minutes=5)
        return events

    def generate(self):
        print(f"Simulating {self.n_days} days of smart home activity...")
        timeline = self._generate_timeline()
        all_events = []
        for _, row in timeline.iterrows():
            all_events.extend(self._binary_events(row["activity"], row["start_time"], row["end_time"]))
            all_events.extend(self._continuous_readings(row["activity"], row["start_time"], row["end_time"]))

        events = pd.DataFrame(all_events).sort_values("timestamp").reset_index(drop=True)
        binary = events[events["type"] == "binary"].reset_index(drop=True)
        continuous = events[events["type"] == "continuous"].reset_index(drop=True)

        print(f"  Total events        : {len(events):,}")
        print(f"  Binary events       : {len(binary):,}")
        print(f"  Continuous readings : {len(continuous):,}")
        print(f"  Activity segments   : {len(timeline):,}")

        return {"events": events, "binary": binary,
                "continuous": continuous, "timeline": timeline}
