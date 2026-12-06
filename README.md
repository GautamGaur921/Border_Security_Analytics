# AI-Based Border Security Analytics Dashboard

## 1. Project Overview

The AI-Based Border Security Analytics Dashboard is a Data Analytics and Machine Learning project designed to analyze simulated border-security incidents and predict threat severity.

The project demonstrates how Artificial Intelligence, data analytics, and surveillance technologies can support border-security monitoring and decision-making.

**Note:** This project uses synthetically generated data for academic purposes. It does not represent actual border incidents or operational security data.

## 2. Project Objectives

- Analyze border-security incident data.
- Perform data cleaning and preprocessing.
- Apply normalization and standardization.
- Perform statistical analysis.
- Generate meaningful data visualizations.
- Train a Random Forest classification model.
- Predict LOW, MEDIUM, and HIGH threat severity.
- Develop an interactive Streamlit dashboard.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## 4. Dataset Description

The project uses a synthetic dataset containing 1,000 records.

Important attributes include:

- Region
- Border Type
- Surveillance Technology
- Drone Detection Events
- AI Detection Accuracy
- Threat Severity
- Response Time
- Infrastructure Availability
- Personnel Training Level
- Incident Status

## 5. Data Analytics Techniques

The following techniques are implemented:

- Data exploration
- Missing-value handling
- Duplicate removal
- Outlier detection using Z-score and IQR
- Data binning
- Min-Max Normalization
- Standardization
- Principal Component Analysis (PCA)
- K-Means clustering
- Stratified sampling
- Correlation analysis
- Chi-square test
- One-way ANOVA

## 6. Machine Learning Model

A Random Forest Classifier is used to predict threat severity.

**Input features:**
- Drone Detection Events
- AI Detection Accuracy
- Response Time
- Infrastructure Availability

**Output classes:**
- LOW
- MEDIUM
- HIGH

**Model Performance:**
- Training records: 800
- Testing records: 200
- Accuracy: 90%

The reported performance is based on the synthetic dataset and should not be interpreted as real-world operational accuracy.

## 7. Dashboard Features

The interactive Streamlit dashboard provides:

- Incident statistics and KPI cards
- Threat severity distribution
- Surveillance technology analysis
- Regional incident analysis
- Interactive filters
- Data visualization
- Machine learning performance metrics
- Threat severity prediction
- CSV data download

## 8. Project Structure

```text
Border_Security_Analytics/
│
├── dataset/
├── code/
├── visualizations/
├── dashboard/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate the dataset

```bash
python dataset/generate_dataset.py
```

### Step 3: Run data preprocessing

```bash
python code/data_preprocess.py
```

### Step 4: Train the machine learning model

```bash
python code/model_training.py
```

### Step 5: Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

## 10. Conclusion

This project demonstrates the application of Data Analytics and Machine Learning in a simulated border-security environment. It combines data preprocessing, statistical analysis, visualization, machine learning, and an interactive dashboard to demonstrate threat severity classification.

The project is developed for academic and educational purposes.