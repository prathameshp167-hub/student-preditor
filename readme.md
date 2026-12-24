# Student Performance Prediction System

A Flask web application that predicts whether a student will **Pass**, **Fail** or
**Need Improvement**, based on academic and attendance information.

## Screenshot

![Home page](assets/home.png)

## Features

- Add, view, edit and delete student records
- Automatic prediction when a record is saved
- Search by name or roll number
- Filter by prediction category, with pagination
- Dashboard with counts, percentages and charts
- Rule-based chatbot for study advice and prediction explanations

## Tech Stack

Python, Flask, Bootstrap 5, SQLite, scikit-learn, pandas, NumPy, joblib, Chart.js

## Input Features

| Input | Range |
|---|---|
| Roll number | Unique, up to 20 characters |
| Student name | Up to 60 characters |
| Attendance percentage | 0 to 100 |
| Internal marks | 0 to 100 |
| Assignment completion | 0 to 100 |
| Study hours per day | 0 to 12 |
| Previous semester marks | 0 to 100 |

## Project Structure

```text
project1/
├── assets/
│   └── home.png
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── form.html
│   ├── dashboard.html
│   ├── chat.html
│   └── about.html
├── app.py
├── model.py
├── model.pkl      (generated)
├── db.sqlite      (generated)
└── README.md
```

## Installation and Usage

1. Install the libraries:
   ```bash
   pip install flask pandas numpy scikit-learn joblib
   ```
2. Train the model (optional, as the app trains it if `model.pkl` is missing):
   ```bash
   python model.py
   ```
3. Start the application:
   ```bash
   python app.py
   ```
4. Open http://127.0.0.1:5000 in your browser.

## Machine Learning Model

- Algorithm: Random Forest classifier (200 trees)
- Data: 2,000 synthetic student records
- Split: 80% training, 20% testing
- Evaluation: accuracy, precision, recall, F1-score and confusion matrix

## Chatbot Examples

- "How can I improve my attendance?"
- "Why was this student predicted to fail?" (enter the roll number too)

## Limitations

- The model is trained on synthetic data and is for demonstration only.
- The chatbot compares inputs with fixed targets and does not explain the model's
  internal reasoning.
- An internet connection is needed to load Bootstrap and Chart.js.