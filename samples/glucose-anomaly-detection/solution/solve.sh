#!/usr/bin/env bash
set -euo pipefail

pip install pandas numpy --quiet

python3 - <<'EOF'
import json
import os
import pandas as pd
import numpy as np

DATA_PATH = "/data/glucose.csv"
OUTPUT_PATH = "/output/events.json"
INTERVAL_MIN = 5
HYPO_THRESHOLD = 70
HYPER_THRESHOLD = 180
HYPO_MIN_MIN = 15
HYPER_MIN_MIN = 30
RATE_WINDOW_MIN = 15
RATE_THRESHOLD = 3.0


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def find_sustained_events(df, mask, min_minutes, event_type):
    min_readings = min_minutes // INTERVAL_MIN
    events = []
    n = len(df)
    i = 0
    while i < n:
        if mask.iloc[i]:
            j = i
            while j < n and mask.iloc[j]:
                j += 1
            if (j - i) >= min_readings:
                seg = df.iloc[i:j]
                duration = (j - i - 1) * INTERVAL_MIN
                event = {
                    "type": event_type,
                    "start": seg["timestamp"].iloc[0].strftime("%Y-%m-%dT%H:%M:%S"),
                    "end": seg["timestamp"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%S"),
                    "duration_minutes": duration,
                }
                if event_type == "hypoglycemia":
                    event["min_glucose"] = round(float(seg["glucose_mgdl"].min()), 1)
                else:
                    event["max_glucose"] = round(float(seg["glucose_mgdl"].max()), 1)
                events.append(event)
            i = j
        else:
            i += 1
    return events


def find_rate_events(df, smoothed, event_type):
    n = len(df)
    window = RATE_WINDOW_MIN // INTERVAL_MIN
    events = []
    i = 0
    while i <= n - window - 1:
        rate = (smoothed[i + window] - smoothed[i]) / RATE_WINDOW_MIN
        if event_type == "rapid_fall" and rate < -RATE_THRESHOLD:
            events.append({
                "type": "rapid_fall",
                "start": df["timestamp"].iloc[i].strftime("%Y-%m-%dT%H:%M:%S"),
                "end": df["timestamp"].iloc[i + window].strftime("%Y-%m-%dT%H:%M:%S"),
                "rate_mgdl_per_min": round(rate, 3),
            })
            i += window
        elif event_type == "rapid_rise" and rate > RATE_THRESHOLD:
            events.append({
                "type": "rapid_rise",
                "start": df["timestamp"].iloc[i].strftime("%Y-%m-%dT%H:%M:%S"),
                "end": df["timestamp"].iloc[i + window].strftime("%Y-%m-%dT%H:%M:%S"),
                "rate_mgdl_per_min": round(rate, 3),
            })
            i += window
        else:
            i += 1
    return events


df = load_data()
g = df["glucose_mgdl"]
smoothed = g.rolling(3, center=True, min_periods=1).mean().values

hypo_events  = find_sustained_events(df, g < HYPO_THRESHOLD, HYPO_MIN_MIN, "hypoglycemia")
hyper_events = find_sustained_events(df, g > HYPER_THRESHOLD, HYPER_MIN_MIN, "hyperglycemia")
fall_events  = find_rate_events(df, smoothed, "rapid_fall")
rise_events  = find_rate_events(df, smoothed, "rapid_rise")

all_events = sorted(hypo_events + hyper_events + fall_events + rise_events, key=lambda e: e["start"])

result = {
    "events": all_events,
    "summary": {
        "total_hypoglycemia_minutes": sum(e["duration_minutes"] for e in hypo_events),
        "total_hyperglycemia_minutes": sum(e["duration_minutes"] for e in hyper_events),
        "rapid_fall_events": len(fall_events),
        "rapid_rise_events": len(rise_events),
        "time_in_range_percent": round(float(((g >= 70) & (g <= 180)).mean() * 100), 1),
    },
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"Wrote {OUTPUT_PATH}")
EOF

# Compute M-value
python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd

df = pd.read_csv("/data/glucose.csv")
g = df["glucose_mgdl"].to_numpy()
valid = g[g > 0]

# M-value (Service 1970): mean(|10 * log10(G/120)|^3)
m_value = float(np.mean(np.abs(10 * np.log10(valid / 120.0))**3))

result = {"m_value": round(m_value, 4)}
with open("/output/glucose_advanced.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"M-value: {m_value:.4f}")
PYEOF
