# 🏥 Health Insurance Charges Prediction API

This project is a **Flask-based Machine Learning API** that predicts **health insurance charges** based on a customer’s demographic and health information.  

It supports training on a dataset, testing the model, and making predictions via REST API endpoints.

---

## 🚀 Features
- 📂 Train a regression model on `Health_insurance.csv`
- 🧪 Evaluate model performance on test dataset
- 🔮 Predict insurance charges for new input data
- 🌐 REST API endpoints for easy integration
- 🖥️ Simple HTML interface with Train, Test, and Predict buttons

---

## 🛠️ Tech Stack
- **Backend:** Flask (Python)
- **Machine Learning:** Scikit-learn (RandomForestRegressor)
- **Frontend:** HTML, CSS (Jinja2 templates)
- **Data:** Health Insurance dataset (`charges` as target)

---

## 📂 Project Structure
│── app.py # Main Flask app
│── model.pkl # Saved ML model (after training)
│── data/
│ └── Health_insurance.csv # Dataset
│── templates/
│ ├── index.html # Home page with buttons
│── static/
│ └── style.css # CSS styling
│── requirements.txt # Project dependencies
│── README.md # Documentation


---

## ⚡ API Endpoints
| Method | Endpoint     | Description |
|--------|-------------|-------------|
| POST   | `/train`    | Train the model on dataset (`charges` as target) |
| POST   | `/test`     | Test model performance on test dataset |
| POST   | `/predict`  | Predict insurance charges for given JSON input |

---

## ▶️ Installation & Setup
1. Clone the repo
   ```bash
   git clone https://github.com/SwaroopSalunke/Health-Insurance
   cd insurance-prediction


Create a virtual environment & install requirements

python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

pip install -r requirements.txt


Run the Flask app

flask run


The app will start at 👉 http://127.0.0.1:5000/


📸 Screenshots

Train and Test: static\train&test.png
Prediction:static\predict.png

📌 GitHub Repo

🔗 https://github.com/SwaroopSalunke/Health-Insurance

✨ Future Improvements

Deploy on Heroku/Render

Add user authentication

Improve model performance with hyperparameter tuning

Interactive data visualizations
