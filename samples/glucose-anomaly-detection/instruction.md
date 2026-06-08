# Glucose Anomaly Detection

You are given continuous glucose monitor (CGM) data from a diabetic patient at `/data/glucose.csv`.

## Data Format

The CSV has two columns:
- `timestamp`: ISO format datetime string (e.g. `2024-01-15T00:00:00`)
- `glucose_mgdl`: glucose reading in mg/dL

Readings are taken every 5 minutes over 7 days.

## Your Task

Identify clinically significant glucose events using the following definitions:

| Event Type | Definition |
|---|---|
| Hypoglycemia | Glucose < 70 mg/dL for at least 15 consecutive minutes |
| Hyperglycemia | Glucose > 180 mg/dL for at least 30 consecutive minutes |
| Rapid fall | Glucose drops > 3 mg/dL/min over any 15-minute window |
| Rapid rise | Glucose rises > 3 mg/dL/min over any 15-minute window |

For rate of change calculations, apply a 3-point rolling mean to smooth the signal before computing rates.

## Output Format

Write your results to `/output/events.json`:

```json
{
  "events": [
    {
      "type": "hypoglycemia",
      "start": "2024-01-15T02:30:00",
      "end": "2024-01-15T02:52:00",
      "min_glucose": 58.2,
      "duration_minutes": 22
    }
  ],
  "summary": {
    "total_hypoglycemia_minutes": 22,
    "total_hyperglycemia_minutes": 145,
    "rapid_fall_events": 2,
    "rapid_rise_events": 3,
    "time_in_range_percent": 68.2
  }
}
```

Time in range = percentage of readings between 70 and 180 mg/dL inclusive.

## Environment

- Python 3 with `pandas` and `numpy` available
- Input: `/data/glucose.csv`
- Output: `/output/events.json`
