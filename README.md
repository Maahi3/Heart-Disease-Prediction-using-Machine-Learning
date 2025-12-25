# 💓 Heart Disease Detection Dashboard

An advanced Streamlit dashboard for heart disease prediction and analysis using machine learning models.

## 🚀 Features

- **📊 Comprehensive Data Analysis**: Interactive visualizations and statistical analysis
- **🤖 Multiple ML Models**: Logistic Regression, Random Forest, and Gradient Boosting
- **🔮 Real-time Prediction**: Input patient data and get instant heart disease risk assessment
- **📈 Model Performance**: Detailed comparison of model accuracy and performance metrics
- **🎯 Feature Importance**: Understanding which factors contribute most to heart disease risk
- **📱 Responsive Design**: Beautiful, modern UI with custom styling

## 📋 Requirements

- Python 3.8+
- Required packages listed in `requirements.txt`

## 🛠️ Installation

1. **Clone or download the project files**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Running the Dashboard

1. **Make sure you have the dataset file `heart_dis.csv` in the same directory**
2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
3. **Open your browser and navigate to the provided local URL (usually `http://localhost:8501`)**

## 📊 Dataset Information

The dashboard uses the Heart Disease dataset with the following features:

- **Age**: Age in years
- **Gender**: 1 = Male, 0 = Female
- **Chest_Pain_Type**: 0: typical angina, 1: atypical angina, 2: non-anginal pain, 3: asymptomatic
- **Resting_Blood_Pressure**: Resting blood pressure (mm Hg)
- **Cholesterol**: Serum cholesterol (mg/dl)
- **Fasting_Blood_Sugar**: Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
- **Resting_ECG**: 0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy
- **Max_Heart_Rate**: Maximum heart rate achieved
- **Exercise_Induced_Angina**: Exercise induced angina (1 = yes, 0 = no)
- **ST_Depression**: ST depression induced by exercise relative to rest
- **Slope_of_ST_Segment**: 0: upsloping, 1: flat, 2: downsloping
- **Major_Vessels_Colored**: Number of major vessels colored by fluoroscopy
- **Thalassemia**: 0: error, 1: fixed defect, 2: normal, 3: reversable defect
- **Heart_Disease**: Target variable (0 = no disease, 1 = disease)

## 🎯 Dashboard Sections

### 🏠 Overview
- Dataset statistics and information
- Data quality assessment
- Feature descriptions
- Sample data preview

### 📈 Data Analysis
- Target variable distribution
- Age and gender analysis
- Chest pain type analysis
- Correlation matrix
- Box plots for numerical features

### 🤖 ML Models
- Model performance comparison
- Detailed model results
- Confusion matrices
- ROC curves
- Feature importance analysis

### 🔮 Prediction
- Interactive prediction interface
- Real-time risk assessment
- Risk factor analysis
- Personalized recommendations

### 📊 Insights
- Key insights from the data
- Risk factor analysis
- Recommendations for healthcare professionals and patients
- Model deployment considerations

## 🎨 Features

- **Modern UI**: Beautiful gradient designs and responsive layout
- **Interactive Charts**: Plotly-powered visualizations
- **Real-time Predictions**: Instant heart disease risk assessment
- **Multiple Models**: Compare different ML algorithms
- **Comprehensive Analysis**: From data exploration to model deployment
- **Mobile Friendly**: Responsive design works on all devices

## 🔧 Technical Details

- **Framework**: Streamlit
- **ML Library**: Scikit-learn
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Data Processing**: Pandas, NumPy
- **Caching**: Streamlit caching for optimal performance

## 📈 Model Performance

The dashboard includes three machine learning models:

1. **Logistic Regression**: Linear baseline model with good interpretability
2. **Random Forest**: Ensemble method with high accuracy and feature importance
3. **Gradient Boosting**: Sequential boosting for maximum performance

## 🚨 Important Notes

- This dashboard is for educational and research purposes
- Medical decisions should not be based solely on this tool
- Always consult healthcare professionals for medical advice
- The model performance may vary with different datasets

## 🤝 Contributing

Feel free to contribute to this project by:
- Adding new features
- Improving the UI/UX
- Enhancing model performance
- Adding more visualizations

## 📄 License

This project is open source and available under the MIT License.

---

**⚠️ Disclaimer**: This tool is for educational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment.
