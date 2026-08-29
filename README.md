# 🌱 Crop Recommendation System

A Machine Learning based web application that recommends the most suitable crop based on soil and environmental conditions.

The application uses a **Random Forest Classifier** trained on crop recommendation data and integrates the trained model with a **Flask web application**. Users can enter soil and weather conditions, and the system predicts a suitable crop along with its corresponding crop image.

---

## 📌 Project Overview

Selecting the right crop depends on several soil and environmental conditions such as Nitrogen, Phosphorus, Potassium, temperature, humidity, pH, and rainfall.

This project applies Machine Learning to learn patterns from crop recommendation data and predict the most suitable crop based on the input conditions provided by the user.

The trained Machine Learning model is integrated into a Flask web application with a simple and interactive user interface.

---

## 🎯 Objectives

- Predict a suitable crop using Machine Learning.
- Use soil and weather conditions as input features.
- Train a Random Forest Classification model.
- Integrate the trained model with Flask.
- Provide a simple and user-friendly web interface.
- Display the recommended crop along with its image.

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Joblib
- Flask
- Jinja2
- HTML5
- CSS3
- Git
- GitHub
- VS Code

## 🌾 Input Features

The model uses **7 features**:

| Feature | Description |
|---|---|
| Nitrogen (N) | Nitrogen content in soil |
| Phosphorus (P) | Phosphorus content in soil |
| Potassium (K) | Potassium content in soil |
| Temperature | Temperature in °C |
| Humidity | Humidity percentage |
| pH | Soil pH level |
| Rainfall | Rainfall in mm |

The dataset contains **22 crop categories**.

---

## 🤖 Machine Learning Model

### Random Forest Classifier

The project uses a **Random Forest Classifier**, an ensemble learning algorithm that combines multiple decision trees to perform classification.

Random Forest is suitable for this project because it can handle numerical features and capture non-linear relationships between soil/environmental conditions and crop categories.

