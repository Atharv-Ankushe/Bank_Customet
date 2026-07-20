# 🏦 Customer Churn Intelligence Portal

A Random Forest–powered web app that predicts whether a bank customer is likely to churn (leave the bank) based on their profile and account activity. Built with Flask and deployed on Render.

**Live App:** [bank-customer-br4m.onrender.com](https://bank-customer-br4m.onrender.com/)

---

## Overview

This project takes in customer demographic and banking data — credit score, age, country, tenure, balance, products owned, and activity status — and uses a trained `RandomForestClassifier` to predict churn risk along with a probability score.

## Features

- Glassmorphism-styled dashboard UI (Tailwind CSS)
- Real-time churn prediction with confidence/probability score
- Visual risk indicator (High Churn Risk vs. Customer Retained)
- Graceful error handling if the model file fails to load or inputs are invalid

## Tech Stack

| Layer | Tool |
|---|---|
| Backend | Flask (Python) |
| ML Model | scikit-learn `RandomForestClassifier` |
| Model Serialization | Pickle (`Random_Forest_2.pkl`) |
| Frontend | HTML + Tailwind CSS |
| Hosting | Render |

## Project Structure

```
Bank_Customet/
├── app.py                 # Flask app: routes, model loading, prediction logic
├── Random_Forest_2.pkl    # Trained Random Forest classifier
├── requirements.txt       # Python dependencies
└── README.md
```

## Input Features

| Field | Description | Type |
|---|---|---|
| Credit Score | Customer's credit score | Numeric (300–850) |
| Age | Customer's age | Numeric (18–100) |
| Country | France, Germany, or Spain | Encoded category |
| Gender | Male or Female | Encoded category |
| Tenure | Years as a bank customer | Numeric (0–20) |
| Products Owned | Number of bank products held | Numeric (1–4) |
| Account Balance | Current account balance ($) | Numeric |
| Estimated Salary | Estimated annual salary ($) | Numeric |
| Has Credit Card | Whether the customer holds a credit card | Boolean |
| Active Member | Whether the customer is an active member | Boolean |

The model expects features in this exact order:
```
[credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary]
```

> Categorical fields (country, gender) are label-encoded to match the encoding used during model training.

## Running Locally

```bash
# Clone the repo
git clone https://github.com/Atharv-Ankushe/Bank_Customet.git
cd Bank_Customet

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app will be available at `http://localhost:5000`.

## Deployment (Render)

This app is deployed on [Render](https://render.com) using:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`

Make sure `Random_Forest_2.pkl` is committed to the repo (not gitignored) and that `gunicorn` is listed in `requirements.txt` — Render's start command depends on it being installed during the build step.

## API Endpoints

| Route | Method | Description |
|---|---|---|
| `/` | GET | Renders the prediction dashboard |
| `/` | POST | Accepts form data, returns churn prediction + probability |

## Future Improvements

- [ ] Replace manual label encoding with a saved `LabelEncoder`/`ColumnTransformer` pipeline
- [ ] Add feature importance breakdown to explain each prediction
- [ ] Add input validation on categorical fields (currently trusts dropdown values)
- [ ] Add a `/health` endpoint for uptime monitoring
- [ ] Log predictions for model performance monitoring over time

## License

This project is open source and available for personal or educational use.
