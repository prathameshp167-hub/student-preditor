import math
import re
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, session, url_for

from model import FEATURES, LABELS, MODEL_PATH, train

BASE = Path(__file__).resolve().parent
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train()
app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
PER_PAGE = 5
# key: (label, maximum, target, advice)
FIELDS = {
    "attendance": ("Attendance %", 100, 75, "Attend every class you can and check your attendance weekly."),
    "internal": ("Internal marks", 100, 60, "Revise after each class and practise past papers."),
    "assignment": ("Assignment completion %", 100, 80, "List due dates, start early and split large tasks."),
    "study_hours": ("Study hours per day", 12, 3, "Fix a daily slot and study in 25 to 50 minute blocks."),
    "previous": ("Previous semester marks", 100, 60, "Rebuild weak basics from last semester.")}


def db(sql, values=()):
    """Run a parameterized query and return the rows."""
    with closing(sqlite3.connect(BASE / "db.sqlite")) as con, con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, values).fetchall()]


db("""CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT, roll TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
    attendance REAL, internal REAL, assignment REAL, study_hours REAL,
    previous REAL, prediction TEXT)""")


@app.before_request
def csrf_protect():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400)


def read_form():
    """Validate the input and add the prediction."""
    data = {"roll": request.form.get("roll", "").strip().upper(),
            "name": request.form.get("name", "").strip()}
    if not re.fullmatch(r"[A-Z0-9\-/]{1,20}", data["roll"]):
        raise ValueError("Roll number: up to 20 letters, digits, - or /.")
    if not 1 <= len(data["name"]) <= 60:
        raise ValueError("Name must have 1 to 60 characters.")
    for key, (label, high, *_) in FIELDS.items():
        try:
            value = float(request.form.get(key, ""))
        except ValueError:
            raise ValueError(f"{label} must be a number.")
        if not (math.isfinite(value) and 0 <= value <= high):
            raise ValueError(f"{label} must be between 0 and {high}.")
        data[key] = value
    row = pd.DataFrame([[data[k] for k in FEATURES]], columns=FEATURES)
    data["prediction"] = str(model.predict(row)[0])
    return data


@app.route("/")
def index():
    q = request.args.get("q", "").strip()
    category = request.args.get("category", "")
    where, values = "WHERE (name LIKE ? OR roll LIKE ?)", [f"%{q}%", f"%{q}%"]
    if category in LABELS:
        where += " AND prediction = ?"
        values.append(category)
    total = db(f"SELECT COUNT(*) AS n FROM students {where}", values)[0]["n"]
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    students = db(f"SELECT * FROM students {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                  values + [PER_PAGE, (page - 1) * PER_PAGE])
    return render_template("index.html", students=students, q=q, category=category,
                           categories=LABELS, page=page, pages=pages)


@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:sid>", methods=["GET", "POST"])
def form(sid=None):
    student, error = {}, None
    if sid is not None:
        rows = db("SELECT * FROM students WHERE id = ?", (sid,))
        if not rows:
            abort(404)
        student = rows[0]
    if request.method == "POST":
        student = request.form
        try:
            d = read_form()
            if sid is not None:
                sets = ", ".join(f"{c} = ?" for c in d)  # column names are fixed
                db(f"UPDATE students SET {sets} WHERE id = ?", [*d.values(), sid])
            else:
                marks = ", ".join("?" * len(d))
                db(f"INSERT INTO students ({', '.join(d)}) VALUES ({marks})",
                   list(d.values()))
            return redirect(url_for("index", q=d["roll"]))
        except ValueError as e:
            error = str(e)
        except sqlite3.IntegrityError:
            error = "That roll number already exists."
    return render_template("form.html", s=student, error=error, fields=FIELDS, sid=sid)


@app.post("/delete/<int:sid>")
def delete(sid):
    db("DELETE FROM students WHERE id = ?", (sid,))
    return redirect(url_for("index"))


@app.route("/dashboard")
def dashboard():
    counts = {c: 0 for c in LABELS}
    for r in db("SELECT prediction, COUNT(*) AS n FROM students GROUP BY prediction"):
        counts[r["prediction"]] = r["n"]
    return render_template("dashboard.html", counts=counts, total=sum(counts.values()))


def answer(question, roll):
    """Rule-based chatbot."""
    q = question.lower()
    if "why" in q:
        rows = db("SELECT * FROM students WHERE roll = ?", (roll.strip().upper(),))
        if not rows:
            return "Enter a valid roll number so I can check that student."
        s = rows[0]
        weak = [f"{label}: {s[k]:g} (target {target}). {tip}"
                for k, (label, _, target, tip) in FIELDS.items() if s[k] < target]
        details = ("Areas below target:\n" + "\n".join(weak) if weak
                   else "No input is below its target.")
        return f"{s['name']} is predicted: {s['prediction']}.\n{details}"
    words = {"attendance": "attend", "internal": "internal", "assignment": "assignment",
             "study_hours": "study", "previous": "previous"}
    tips = [FIELDS[k][3] for k, word in words.items() if word in q]
    return "\n".join(tips) or ("Ask about attendance, internal marks, assignments, study "
                               "hours, previous marks, or why a student got a prediction.")


@app.route("/chat", methods=["GET", "POST"])
def chat():
    question = request.form.get("question", "")[:200]
    roll = request.form.get("roll", request.args.get("roll", ""))
    reply = answer(question, roll) if request.method == "POST" else None
    return render_template("chat.html", question=question, roll=roll, reply=reply)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run()