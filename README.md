
# Fraud Detection

A complete end-to-end fraud detection system using Machine Learning, built with Python, scikit-learn, and Streamlit.

This project identifies whether a financial transaction is **fraudulent or legitimate** using a trained ML model and a real-time prediction web app.

## 🚀 Live Demo

Try the deployed application here:

**[Fraud Detection – Live Streamlit App](https://fraud-detection-fxwqrsekz2brz9nzo7ovnz.streamlit.app/)**

## 📂 Repository Structure

- **app.py** – Streamlit web app for real-time fraud prediction.
- **fraud_detection.ipynb** – Notebook containing EDA, preprocessing, and model training.
- **Fraud.csv** – Dataset used for training.
- **fraud_model.pkl**, **pipeline.pkl** – Serialized trained model and preprocessing pipeline.
- **requirements.txt** – Python dependencies.
- **.gitattributes** – LFS rules for large files.

---

## 🚀 Project Overview

This project demonstrates how machine learning can be applied to detect fraudulent transactions by analyzing key features from financial data. It includes:

- Data cleaning and preprocessing
- Feature engineering
- Training ML models
- Saving trained models
- Deploying a real-time prediction interface using Streamlit

---

## 🛠️ Features

- Interactive Streamlit interface for prediction
- Pretrained ML model using scikit-learn
- Automated preprocessing pipeline
- End-to-end workflow from data → model → deployment
- Supports real-time transaction data input
- Clean and user-friendly UI

---

## 🔧 Tech Stack

- **Languages:** Python
- **Libraries:** Pandas, NumPy, scikit-learn, Streamlit
- **Tools:** Git, GitHub, Jupyter Notebook
- **Model Storage:** Pickle (.pkl), Git LFS

---

## 📊 How It Works

1. User enters transaction details (amount, balance, type, etc.).
2. Data is passed through a preprocessing pipeline.
3. Trained ML model predicts whether the transaction is fraudulent.
4. App displays the result instantly.

---

## ▶️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Mohith2801/Fraud-Detection.git
cd Fraud-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

---

## 🌐 Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:**  
https://fraud-detection-fxwqrsekz2brz9nzo7ovnz.streamlit.app/

---

## 👨‍💻 Author

**Narra Mohith Charan**

- GitHub: [Mohith2801](https://github.com/Mohith2801)
- LinkedIn: [Narra Mohith Charan](https://www.linkedin.com/in/narra-mohith-charan-07b89727a)
