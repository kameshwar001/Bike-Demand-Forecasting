
# 🚲 Bike Demand Forecasting

A Machine Learning project that predicts hourly bike rental demand based on weather conditions, time, and environmental factors.

## 🌟 Project Overview

Bike Demand Forecasting uses historical bike rental data to understand rental patterns and predict the number of bikes required at a particular time.

This project includes an interactive Streamlit dashboard for data visualization and real-time user-input-based predictions.

## 🎯 Objectives

- Analyze historical bike rental data.
- Identify hourly and weekly rental patterns.
- Understand the effect of weather on bike rentals.
- Build a Machine Learning prediction model.
- Visualize insights through an interactive dashboard.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- Git and GitHub

## 📂 Project Structure

```text
Bike-Demand-Forecasting/
│
├── app.py
├── train.py
├── model.joblib
├── feature_config.json
├── requirements.txt
├── README.md
│
└── data/
    ├── hour.csv
    └── notebook.ipynb
```

## 📊 Dataset

This project uses the Bike Sharing Dataset from the UCI Machine Learning Repository.

Dataset:
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

The dataset includes:
- Season
- Year and month
- Hour
- Holiday
- Weekday
- Working day
- Weather situation
- Temperature
- Humidity
- Windspeed
- Bike rental count

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/kameshwar001/Bike-Demand-Forecasting.git
```

### 2. Open the project folder

```bash
cd Bike-Demand-Forecasting
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Dashboard Features

- Interactive dashboard
- Total bike rental statistics
- Average and peak rental demand
- Hourly rental analysis
- Weekly rental analysis
- Weather-wise demand visualization
- Machine Learning-based demand prediction

## 🌐 Live Demo

[Open Bike Demand Forecasting Dashboard](https://bike-demand-forecasting-yxaybbg3tmbawmlwkx6jxr.streamlit.app/)

## 👨‍💻 Project Author

**KAMESHWAR S**

## 📌 Project Status

Developed as a Machine Learning and Data Analytics project.

---

⭐ If you find this project useful, consider giving the repository a star!
