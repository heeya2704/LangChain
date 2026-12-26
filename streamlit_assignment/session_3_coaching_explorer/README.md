# Sabarmati Scholars Academy — Coaching Marks Explorer

Interactive CSV explorer with upload validation (`batch`, `attendance_pct`, `fees_paid`), preview row limit, and boolean-mask / `.loc` filtering.

## Generate Sample Data & Run

```bash
python make_coaching_data.py
streamlit run app.py
```

## Screenshots

- `good_upload.png` — Valid `coaching_marks.csv` upload with filters applied
- `wrong_upload.png` — `wrong_file.csv` (`a`, `b` columns) showing missing-column error message
