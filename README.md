# 💰 Insurance Cost Predictor

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

> A machine learning model that predicts individual medical insurance charges from demographic and health factors, deployed as an interactive Streamlit app.

---

## 📊 Result

A **Linear Regression** model trained on **1,338 insurance records** predicts medical charges with **R-squared 0.758** on the test set.

---

## ✨ Features

- 📈 Predicts medical insurance charges from age, BMI, smoking status, region, and other factors
- 🧠 Linear Regression model trained with Scikit-learn
- 🖥️ Interactive Streamlit app — enter a profile and get a predicted charge instantly
- 📓 Full analysis in a Jupyter notebook, from data exploration to model evaluation

---

## 🧠 How It Works

1. The `insurance.csv` dataset (1,338 records) is loaded and explored with Pandas.
2. Features are prepared for modeling.
3. A **Linear Regression** model is trained with Scikit-learn and evaluated on a held-out test set (**R-squared 0.758**).
4. The trained model (`insurance_model.pkl`) and scaler (`scaler.pkl`) power the Streamlit app for real-time predictions.

---

## 🛠️ Tech Stack

| Technology | Role |
|------------|------|
| Python | Programming Language |
| Scikit-Learn | Linear Regression Model |
| Pandas | Data Loading & Preparation |
| Streamlit | Web App Framework |

---

## 📁 Project Structure

```
├── Images/                      # App screenshots
└── Source Code/
    ├── Insurance Cost Predictor.ipynb  # Analysis & modeling notebook
    ├── app.py                   # Streamlit application
    ├── insurance.csv            # Dataset (1,338 records)
    ├── insurance_model.pkl      # Trained Linear Regression model
    └── scaler.pkl               # Scaler for preprocessing
```

---

## 🚀 Getting Started

### 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/AdityaPatil7900/Insurance-Cost-Predictor-Model.git
cd Insurance-Cost-Predictor-Model

# Install dependencies
pip install scikit-learn pandas streamlit
```

### ▶️ Run the app

```bash
cd "Source Code"
streamlit run app.py
```

Or open `Source Code/Insurance Cost Predictor.ipynb` in Jupyter to walk through the full analysis.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Aditya Patil**
🔗 [LinkedIn](https://www.linkedin.com/in/aditya-patil-aj7900/)
🔗 [GitHub](https://github.com/AdityaPatil7900)

---

> ⭐ Star this repo if you find it useful.
