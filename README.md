# AI-Based Lung Cancer Detection System

<p align="center">
  <img src="https://skillicons.dev/icons?i=angular,python,tensorflow,sklearn" alt="Angular, Python, TensorFlow, Scikit-learn" />
</p>

<p align="center">
  <b>An AI-powered application that analyzes user-provided health indicators to estimate potential lung cancer risk using machine learning.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Frontend-Angular-red?style=for-the-badge&logo=angular" />
  <img src="https://img.shields.io/badge/Backend-Python-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Prediction-orange?style=for-the-badge" />
</p>

---

## 🚀 Overview

The **AI-Based Lung Cancer Detection System** is a machine learning-powered web application designed to estimate potential lung cancer risk based on user-provided symptoms and lifestyle indicators.

The application uses a Python-based machine learning backend to process input parameters and generate predictions. An Angular frontend provides an interactive interface where users can submit their health-related information and receive prediction results.

The project combines machine learning with web application development to demonstrate how predictive models can be integrated into real-world applications.

## ✨ Key Features

- 🧠 **Machine Learning Prediction** – Uses a trained machine learning model to generate predictions from user inputs.
- 🖥️ **Angular Frontend** – Interactive user interface for collecting health indicators and displaying results.
- ⚙️ **Python Backend** – Handles incoming requests, processes input data, and communicates with the trained model.
- 🔌 **REST API Integration** – Connects the Angular frontend with the machine learning backend.
- 📊 **Multiple Health Indicators** – Considers symptoms and lifestyle-related parameters.
- 📋 **Prediction Results** – Displays the model's output based on submitted information.
- 🌐 **Web-Based Application** – Makes the prediction interface accessible through a browser.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | Angular, TypeScript |
| Backend | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Storage | Pickle (.pkl) |
| API Communication | REST API |
| Deployment | Render |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User] --> B[Angular Frontend]
    B --> C[REST API]
    C --> D[Python Backend]
    D --> E[Input Validation]
    E --> F[Feature Processing]
    F --> G[Trained ML Model]
    G --> H[Prediction Result]
    H --> D
    D --> B
    B --> I[Display Results]
```

### Architecture Components

1. **Angular Frontend:** Collects user inputs through an interactive form.
2. **Python Backend:** Receives API requests and handles prediction operations.
3. **Input Processing:** Validates and prepares the submitted health indicators.
4. **Machine Learning Model:** Loads the trained model and generates predictions.
5. **Prediction Response:** Returns the prediction result to the Angular application.

## 🧬 Prediction Parameters

The application uses the following 13 input parameters:

| Parameter | Description |
|---|---|
| Smoking | Smoking habit indicator |
| Yellow Fingers | Yellow finger indicator |
| Anxiety | Anxiety indicator |
| Peer Pressure | Peer pressure indicator |
| Chronic Disease | Chronic disease indicator |
| Fatigue | Fatigue indicator |
| Allergy | Allergy indicator |
| Wheezing | Wheezing indicator |
| Alcohol Consuming | Alcohol consumption indicator |
| Coughing | Coughing indicator |
| Shortness of Breath | Breathing difficulty indicator |
| Swallowing Difficulty | Difficulty swallowing indicator |
| Chest Pain | Chest pain indicator |

These parameters are supplied to the backend as structured input and processed by the trained machine learning model.

## 🔄 Prediction Workflow

```mermaid
flowchart TD
    A[Open Angular Application] --> B[Enter Health Indicators]
    B --> C[Submit Prediction Request]
    C --> D[Backend API Validation]
    D --> E[Prepare Model Input]
    E --> F[Load Trained Model]
    F --> G[Generate Prediction]
    G --> H[Return API Response]
    H --> I[Display Prediction on UI]
```

## 📁 Project Structure

```text
DetectLungcancer/
│
├── detect-lungcancer/       # Frontend application
│   └── Angular source code
│
├── app.py                   # Python backend entry point
├── lung_model.pkl           # Trained ML model
├── lung_NEW_project.csv     # Dataset
├── project_lung.csv         # Project dataset
├── lung_cancer_sushanta.ipynb # Model development notebook
├── requirements.txt         # Python dependencies
└── render.yaml              # Deployment configuration
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abhijeett55/DetectLungcancer.git

cd DetectLungcancer
```

### 2. Backend Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend using the configured Python application entry point:

```bash
python app.py
```

### 3. Frontend Setup

Navigate to the Angular application directory:

```bash
cd detect-lungcancer
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
ng serve
```

Open the application in your browser:

```text
http://localhost:4200
```

## 🧪 Sample Prediction Input

Example JSON structure for submitting health indicators:

```json
{
  "smoking": 0,
  "yellow_fingers": 0,
  "anxiety": 0,
  "peer_pressure": 0,
  "chronic_disease": 0,
  "fatigue": 0,
  "allergy": 0,
  "wheezing": 0,
  "alcohol_consuming": 0,
  "coughing": 0,
  "shortness_of_breath": 0,
  "swallowing_difficulty": 0,
  "chest_pain": 0
}
```

The backend processes the input and returns the model-generated prediction response.

## 🎯 Project Objectives

- Explore machine learning applications in healthcare-related data analysis.
- Integrate a trained predictive model with a web-based application.
- Develop an Angular frontend communicating with a Python backend.
- Implement structured API-based input and prediction workflows.
- Demonstrate the integration of machine learning and full-stack development.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Its predictions are generated by a machine learning model and should not be considered a medical diagnosis or a substitute for professional medical consultation.

## 👨‍💻 Author

**Abhijeet Biswas**

- GitHub: [@abhijeett55](https://github.com/abhijeett55)
- LinkedIn: [abhijeett55](https://www.linkedin.com/in/abhijeett55/)

---

⭐ If you find this project interesting, consider giving the repository a star!
