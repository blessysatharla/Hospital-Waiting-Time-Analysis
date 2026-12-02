from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    url_for,
)
import pandas as pd

from utils.data_processing import (
    DatasetError,
    dataset_overview,
    detect_outliers,
    load_csv,
    preprocess,
)
from utils.ml_models import load_bundle, predict_waiting_time, train_models
from utils.statistics import (
    correlation_interpretation,
    correlation_matrix,
    correlation_with_waiting,
    dashboard_cards,
    department_analysis,
    department_detail,
    distribution_interpretation,
    key_findings,
    numeric_summary_table,
    two_sample_ttest,
    waiting_time_stats,
)
from utils.visualization import (
    department_bar_data,
    save_all_figures,
    scatter_data,
    waiting_histogram_data,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CSV = os.path.join(BASE_DIR, "data", "hospital_waiting_time.csv")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
DB_PATH = os.path.join(BASE_DIR, "hospital_app.db")

app = Flask(__name__)
app.secret_key = "hospital-waiting-time-lab-secret"


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "static", "charts"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            age REAL,
            department TEXT,
            patients_ahead REAL,
            doctor_availability REAL,
            staff_availability REAL,
            emergency_case TEXT,
            appointment_type TEXT,
            consultation_duration REAL,
            day_of_week TEXT,
            predicted_wait REAL,
            model_used TEXT
        )
        """
    )
    db.commit()
    db.close()


def setting_get(key: str, default: str | None = None) -> str | None:
    row = get_db().execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def setting_set(key: str, value: str) -> None:
    db = get_db()
    db.execute(
        "INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    db.commit()


def current_csv_path() -> str:
    return setting_get("current_csv", SAMPLE_CSV) or SAMPLE_CSV


def analysis_ready():
    """Decorator: require a usable processed dataset."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                ctx = load_analysis()
            except DatasetError as exc:
                flash(str(exc), "error")
                return redirect(url_for("dataset"))
            except Exception:  # noqa: BLE001
                flash("The dataset could not be analysed. Please upload a valid CSV.", "error")
                return redirect(url_for("dataset"))
            return fn(ctx, *args, **kwargs)

        return wrapper

    return decorator


def load_raw() -> pd.DataFrame:
    path = current_csv_path()
    if not os.path.exists(path):
        if os.path.exists(SAMPLE_CSV):
            path = SAMPLE_CSV
        else:
            raise DatasetError(
                "No dataset was found. Generate the sample file with python generate_dataset.py "
                "or upload a CSV on the Dataset page."
            )
    return load_csv(path)


def load_analysis() -> dict:
    raw = load_raw()
    processed, notes = preprocess(raw)
    bundle = load_bundle()
    return {
        "raw": raw,
        "df": processed,
        "notes": notes,
        "bundle": bundle,
        "source": os.path.basename(current_csv_path()),
    }


def refresh_models_and_charts(df: pd.DataFrame) -> dict:
    bundle = train_models(df)
    save_all_figures(df, actual=bundle["y_test"], predicted=bundle["rf_pred"])
    return bundle


@app.context_processor
def inject_nav():
    return {
        "nav_items": [
            ("dashboard", "Dashboard", "dashboard"),
            ("dataset", "Dataset", "table"),
            ("statistics", "Statistical Analysis", "stats"),
            ("visualizations", "Visualizations", "chart"),
            ("departments", "Department Analysis", "building"),
            ("correlation", "Correlation Analysis", "link"),
            ("outliers", "Outlier Detection", "alert"),
            ("hypothesis", "Hypothesis Testing", "beaker"),
            ("prediction", "Prediction", "spark"),
            ("history", "Prediction History", "clock"),
            ("about", "About Project", "info"),
        ]
    }


@app.route("/")
@analysis_ready()
def dashboard(ctx):
    df = ctx["df"]
    cards = dashboard_cards(df)
    hist = waiting_histogram_data(df)
    dept = department_bar_data(df)
    corr_rows = correlation_with_waiting(df)[:5]
    findings = key_findings(df, ctx["bundle"]["metrics"] if ctx["bundle"] else None)
    db = get_db()
    recent = db.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT 5"
    ).fetchall()
    return render_template(
        "dashboard.html",
        cards=cards,
        hist=hist,
        dept=dept,
        corr_rows=corr_rows,
        findings=findings,
        recent=recent,
        source=ctx["source"],
        n_rows=len(df),
    )


@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    if request.method == "POST":
        file = request.files.get("csv_file")
        if not file or not file.filename:
            flash("Please choose a CSV file to upload.", "error")
            return redirect(url_for("dataset"))
        if not file.filename.lower().endswith(".csv"):
            flash("Only CSV files are accepted.", "error")
            return redirect(url_for("dataset"))
        fname = datetime.now().strftime("%Y%m%d_%H%M%S_") + os.path.basename(file.filename)
        save_path = os.path.join(UPLOAD_DIR, fname)
        try:
            file.save(save_path)
            df = load_csv(save_path)
            processed, notes = preprocess(df)
            setting_set("current_csv", save_path)
            refresh_models_and_charts(processed)
            flash(
                f"Dataset uploaded and processed ({notes['rows_after_cleaning']} rows after cleaning). "
                "Statistics and models were recalculated.",
                "success",
            )
        except DatasetError as exc:
            if os.path.exists(save_path):
                os.remove(save_path)
            flash(str(exc), "error")
        except Exception:  # noqa: BLE001
            flash("The uploaded file could not be processed. Check the column names and values.", "error")
        return redirect(url_for("dataset"))

    error = None
    overview = None
    notes = None
    try:
        raw = load_raw()
        overview = dataset_overview(raw)
        _, notes = preprocess(raw)
    except DatasetError as exc:
        error = str(exc)
    except Exception:  # noqa: BLE001
        error = "The current dataset could not be loaded."
    return render_template(
        "dataset.html",
        overview=overview,
        notes=notes,
        error=error,
        source=os.path.basename(current_csv_path()) if overview else None,
        required_columns= [
            "Patient_ID",
            "Age",
            "Gender",
            "Department",
            "Arrival_Time",
            "Day_of_Week",
            "Number_of_Patients_Ahead",
            "Doctor_Availability",
            "Staff_Availability",
            "Emergency_Case",
            "Appointment_Type",
            "Consultation_Duration",
            "Waiting_Time",
        ],
    )


@app.route("/dataset/restore-sample", methods=["POST"])
def restore_sample():
    if not os.path.exists(SAMPLE_CSV):
        flash("Sample dataset is missing. Run python generate_dataset.py first.", "error")
        return redirect(url_for("dataset"))
    try:
        df = load_csv(SAMPLE_CSV)
        processed, _ = preprocess(df)
        setting_set("current_csv", SAMPLE_CSV)
        refresh_models_and_charts(processed)
        flash("Sample dataset restored. Analysis and models were refreshed.", "success")
    except Exception:  # noqa: BLE001
        flash("The sample dataset could not be restored.", "error")
    return redirect(url_for("dataset"))


@app.route("/statistics")
@analysis_ready()
def statistics(ctx):
    df = ctx["df"]
    return render_template(
        "statistics.html",
        waiting=waiting_time_stats(df),
        table=numeric_summary_table(df),
        interpretation=distribution_interpretation(df),
        notes=ctx["notes"],
    )


@app.route("/visualizations")
@analysis_ready()
def visualizations(ctx):
    charts = [
        ("waiting_hist.png", "Waiting-time distribution (histogram)", "Histogram of observed waiting times with a density overlay."),
        ("waiting_box.png", "Waiting-time box plot", "Median, quartiles, whiskers, and potential outliers."),
        ("dept_mean.png", "Average waiting time by department", "Department-level mean waiting times."),
        ("dept_count.png", "Patients by department", "Caseload by department in the current dataset."),
        ("scatter_ahead.png", "Patients ahead vs waiting time", "Each point is one patient record."),
        ("scatter_doctor.png", "Doctor availability vs waiting time", "Availability is scored from 1 (low) to 10 (high)."),
        ("corr_heatmap.png", "Correlation heatmap", "Pearson correlations among numerical variables."),
        ("actual_vs_predicted.png", "Actual vs predicted waiting time", "Random Forest predictions on the 20% test set."),
    ]
    existing = []
    for name, title, caption in charts:
        path = os.path.join(BASE_DIR, "static", "charts", name)
        existing.append({"file": name, "title": title, "caption": caption, "ready": os.path.exists(path)})
    return render_template("visualizations.html", charts=existing)


@app.route("/departments", methods=["GET", "POST"])
@analysis_ready()
def departments(ctx):
    df = ctx["df"]
    table = department_analysis(df)
    names = sorted(df["Department"].dropna().unique().tolist())
    selected = request.values.get("department", names[0] if names else "")
    detail = department_detail(df, selected) if selected else None
    return render_template(
        "departments.html",
        table=table.to_dict(orient="records"),
        chart=department_bar_data(df),
        names=names,
        selected=selected,
        detail=detail,
    )


@app.route("/correlation")
@analysis_ready()
def correlation(ctx):
    df = ctx["df"]
    matrix = correlation_matrix(df)
    return render_template(
        "correlation.html",
        columns=list(matrix.columns),
        matrix=matrix.round(3).values.tolist(),
        pairs=correlation_with_waiting(df),
        notes=correlation_interpretation(df),
    )


@app.route("/outliers")
@analysis_ready()
def outliers(ctx):
    df = ctx["df"]
    outlier_df, bounds = detect_outliers(df)
    preview_cols = [
        "Patient_ID",
        "Age",
        "Department",
        "Number_of_Patients_Ahead",
        "Doctor_Availability",
        "Emergency_Case",
        "Waiting_Time",
    ]
    records = outlier_df[preview_cols].to_dict(orient="records") if not outlier_df.empty else []
    return render_template(
        "outliers.html",
        bounds=bounds,
        n_outliers=len(outlier_df),
        n_total=len(df),
        records=records,
        waiting=waiting_time_stats(df),
    )


@app.route("/hypothesis", methods=["GET", "POST"])
@analysis_ready()
def hypothesis(ctx):
    df = ctx["df"]
    test_kind = request.values.get("test_kind", "emergency")
    result = None
    error = None
    dept_names = sorted(df["Department"].dropna().unique().tolist())
    appt_names = sorted(df["Appointment_Type"].dropna().unique().tolist())

    if request.method == "POST":
        try:
            if test_kind == "emergency":
                result = two_sample_ttest(df, "Emergency_Case", "Yes", "No")
            elif test_kind == "department":
                g1 = request.form.get("dept1", "")
                g2 = request.form.get("dept2", "")
                if g1 == g2:
                    error = "Please choose two different departments."
                else:
                    result = two_sample_ttest(df, "Department", g1, g2)
            elif test_kind == "appointment":
                g1 = request.form.get("appt1", "")
                g2 = request.form.get("appt2", "")
                if g1 == g2:
                    error = "Please choose two different appointment types."
                else:
                    result = two_sample_ttest(df, "Appointment_Type", g1, g2)
        except Exception:  # noqa: BLE001
            error = "The hypothesis test could not be completed with the selected groups."
    else:
        result = two_sample_ttest(df, "Emergency_Case", "Yes", "No")

    return render_template(
        "hypothesis.html",
        test_kind=test_kind,
        result=result,
        error=error,
        dept_names=dept_names,
        appt_names=appt_names,
        dept1=request.form.get("dept1", dept_names[0] if dept_names else ""),
        dept2=request.form.get("dept2", dept_names[1] if len(dept_names) > 1 else ""),
        appt1=request.form.get("appt1", appt_names[0] if appt_names else ""),
        appt2=request.form.get("appt2", appt_names[1] if len(appt_names) > 1 else ""),
    )


@app.route("/prediction", methods=["GET", "POST"])
@analysis_ready()
def prediction(ctx):
    bundle = ctx["bundle"]
    if bundle is None:
        try:
            bundle = refresh_models_and_charts(ctx["df"])
            ctx["bundle"] = bundle
        except Exception:  # noqa: BLE001
            flash("The machine-learning models could not be trained on this dataset.", "error")
            return render_template("prediction.html", levels={}, metrics=None, importance=[], estimate=None)

    levels = bundle["feature_levels"]
    estimate = None
    form = {
        "Age": request.form.get("Age", "40"),
        "Department": request.form.get("Department", levels["departments"][0] if levels["departments"] else ""),
        "Number_of_Patients_Ahead": request.form.get("Number_of_Patients_Ahead", "6"),
        "Doctor_Availability": request.form.get("Doctor_Availability", "7"),
        "Staff_Availability": request.form.get("Staff_Availability", "7"),
        "Emergency_Case": request.form.get("Emergency_Case", "No"),
        "Appointment_Type": request.form.get("Appointment_Type", levels["appointment_types"][0] if levels["appointment_types"] else ""),
        "Consultation_Duration": request.form.get("Consultation_Duration", "18"),
        "Day_of_Week": request.form.get("Day_of_Week", "Monday"),
        "model_used": request.form.get("model_used", "Random Forest"),
    }

    if request.method == "POST":
        try:
            age = float(form["Age"])
            ahead = float(form["Number_of_Patients_Ahead"])
            doctor = float(form["Doctor_Availability"])
            staff = float(form["Staff_Availability"])
            duration = float(form["Consultation_Duration"])
            if not (0 <= age <= 120):
                raise ValueError("Age must be between 0 and 120.")
            if ahead < 0:
                raise ValueError("Number of patients ahead cannot be negative.")
            if not (1 <= doctor <= 10) or not (1 <= staff <= 10):
                raise ValueError("Availability scores must be between 1 and 10.")
            if duration <= 0:
                raise ValueError("Consultation duration must be positive.")
            if form["model_used"] not in ("Linear Regression", "Random Forest"):
                form["model_used"] = "Random Forest"

            minutes = predict_waiting_time(
                {
                    "Age": age,
                    "Number_of_Patients_Ahead": ahead,
                    "Doctor_Availability": doctor,
                    "Staff_Availability": staff,
                    "Consultation_Duration": duration,
                    "Department": form["Department"],
                    "Appointment_Type": form["Appointment_Type"],
                    "Day_of_Week": form["Day_of_Week"],
                    "Emergency_Case": form["Emergency_Case"],
                },
                model_name=form["model_used"],
            )
            estimate = minutes
            db = get_db()
            db.execute(
                """
                INSERT INTO predictions (
                    created_at, age, department, patients_ahead, doctor_availability,
                    staff_availability, emergency_case, appointment_type,
                    consultation_duration, day_of_week, predicted_wait, model_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    age,
                    form["Department"],
                    ahead,
                    doctor,
                    staff,
                    form["Emergency_Case"],
                    form["Appointment_Type"],
                    duration,
                    form["Day_of_Week"],
                    round(minutes, 1),
                    form["model_used"],
                ),
            )
            db.commit()
        except ValueError as exc:
            flash(str(exc), "error")
        except Exception:  # noqa: BLE001
            flash("Prediction failed. Check that all fields are filled with valid values.", "error")

    comparison = []
    if bundle:
        for name, metrics in bundle["metrics"]["models"].items():
            comparison.append({"name": name, **metrics})
        comparison.sort(key=lambda r: r["name"])

    return render_template(
        "prediction.html",
        levels=levels,
        form=form,
        estimate=estimate,
        comparison=comparison,
        metrics=bundle["metrics"] if bundle else None,
        importance=(bundle["importance"][:12] if bundle else []),
        actual_pred={
            "actual": bundle["y_test"] if bundle else [],
            "predicted": bundle["rf_pred"] if bundle else [],
        },
    )


@app.route("/history", methods=["GET", "POST"])
def history():
    db = get_db()
    if request.method == "POST" and request.form.get("action") == "clear":
        db.execute("DELETE FROM predictions")
        db.commit()
        flash("Prediction history was cleared.", "success")
        return redirect(url_for("history"))
    rows = db.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return render_template("history.html", rows=rows)


@app.route("/about")
def about():
    return render_template("about.html")


def bootstrap() -> None:
    init_db()
    if not os.path.exists(SAMPLE_CSV):
        from generate_dataset import main as generate_main

        generate_main()
    with app.app_context():
        if not setting_get("current_csv"):
            setting_set("current_csv", SAMPLE_CSV)
        try:
            raw = load_raw()
            processed, _ = preprocess(raw)
            if load_bundle() is None:
                refresh_models_and_charts(processed)
            else:
                chart = os.path.join(BASE_DIR, "static", "charts", "waiting_hist.png")
                if not os.path.exists(chart):
                    bundle = load_bundle()
                    save_all_figures(
                        processed,
                        actual=bundle["y_test"] if bundle else None,
                        predicted=bundle["rf_pred"] if bundle else None,
                    )
        except Exception:
            # First-run issues are shown in the UI rather than crashing startup.
            pass


bootstrap()


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
