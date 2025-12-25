import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib

# Page configuration
st.set_page_config(
    page_title="💓 Heart Disease Detection Dashboard",
    page_icon="💓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #e74c3c;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    .stSelectbox > div > div {
        background-color: #f8f9fa;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .success-box {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the heart disease dataset"""
    try:
        df = pd.read_csv("heart_dis.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Dataset file 'heart_dis.csv' not found!")
        return None

@st.cache_data
def get_data_info():
    """Get basic information about the dataset"""
    df = load_data()
    if df is None:
        return None
    
    info = {
        'total_records': len(df),
        'total_features': len(df.columns) - 1,  # Excluding target
        'missing_values': df.isnull().sum().sum(),
        'duplicate_records': df.duplicated().sum(),
        'heart_disease_rate': (df['Heart_Disease'].sum() / len(df)) * 100,
        'age_range': f"{df['Age'].min()} - {df['Age'].max()}",
        'avg_age': df['Age'].mean()
    }
    return info

@st.cache_data
def preprocess_data(df):
    """Preprocess the data for machine learning"""
    # Remove duplicates
    df_clean = df.drop_duplicates()
    
    # Separate features and target
    X = df_clean.drop("Heart_Disease", axis=1)
    y = df_clean["Heart_Disease"]
    
    return X, y, df_clean

@st.cache_resource
def train_models(X, y):
    """Train multiple ML models and cache the results"""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define categorical and numerical columns
    categorical_cols = ["Gender", "Chest_Pain_Type", "Resting_ECG", 
                       "Exercise_Induced_Angina", "Slope_of_ST_Segment", 
                       "Thalassemia"]
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    
    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )
    
    # Define models
    models = {
        'Logistic Regression': Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ]),
        'Gradient Boosting': Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', GradientBoostingClassifier(n_estimators=100, random_state=42))
        ])
    }
    
    # Train models and get predictions
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'y_test': y_test,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
    
    return results, X_test, y_test

def create_feature_importance_plot(model, feature_names):
    """Create feature importance plot for tree-based models"""
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
        
        # Get feature names after preprocessing
        try:
            # For tree-based models with OneHotEncoder
            cat_features = model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out()
            num_features = model.named_steps['preprocessor'].named_transformers_['num'].get_feature_names_out()
            all_features = list(num_features) + list(cat_features)
        except:
            all_features = feature_names
        
        # Create DataFrame
        feature_imp_df = pd.DataFrame({
            'feature': all_features[:len(importances)],
            'importance': importances
        }).sort_values('importance', ascending=True)
        
        # Create plot
        fig = px.bar(
            feature_imp_df.tail(15), 
            x='importance', 
            y='feature',
            orientation='h',
            title='Top 15 Feature Importances',
            color='importance',
            color_continuous_scale='viridis'
        )
        fig.update_layout(height=500, showlegend=False)
        return fig
    return None

def main():
    # Main header
    st.markdown('<h1 class="main-header">💓 Heart Disease Detection Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "📈 Data Analysis", "🤖 ML Models", "🔮 Prediction", "📊 Insights"]
    )
    
    # Get data info
    data_info = get_data_info()
    
    if page == "🏠 Overview":
        show_overview(df, data_info)
    elif page == "📈 Data Analysis":
        show_data_analysis(df)
    elif page == "🤖 ML Models":
        show_ml_models(df)
    elif page == "🔮 Prediction":
        show_prediction(df)
    elif page == "📊 Insights":
        show_insights(df)

def show_overview(df, data_info):
    """Display dataset overview"""
    st.header("📊 Dataset Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📋 Total Records",
            value=f"{data_info['total_records']:,}",
            delta=None
        )
    
    with col2:
        st.metric(
            label="🔢 Features",
            value=data_info['total_features'],
            delta=None
        )
    
    with col3:
        st.metric(
            label="💔 Heart Disease Rate",
            value=f"{data_info['heart_disease_rate']:.1f}%",
            delta=None
        )
    
    with col4:
        st.metric(
            label="📅 Age Range",
            value=data_info['age_range'],
            delta=None
        )
    
    # Dataset info
    st.subheader("📋 Dataset Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **Dataset Statistics:**
        - Missing Values: {data_info['missing_values']}
        - Duplicate Records: {data_info['duplicate_records']}
        - Average Age: {data_info['avg_age']:.1f} years
        - Data Quality: {'✅ Good' if data_info['missing_values'] == 0 else '⚠️ Has Missing Values'}
        """)
    
    with col2:
        st.info(f"""
        **Target Distribution:**
        - No Heart Disease: {len(df[df['Heart_Disease'] == 0])} ({(len(df[df['Heart_Disease'] == 0])/len(df)*100):.1f}%)
        - Has Heart Disease: {len(df[df['Heart_Disease'] == 1])} ({(len(df[df['Heart_Disease'] == 1])/len(df)*100):.1f}%)
        - Dataset Balance: {'✅ Balanced' if abs(len(df[df['Heart_Disease'] == 0]) - len(df[df['Heart_Disease'] == 1])) < 20 else '⚠️ Imbalanced'}
        """)
    
    # Feature descriptions
    st.subheader("📝 Feature Descriptions")
    
    feature_descriptions = {
        'Age': 'Age in years',
        'Gender': '1 = Male, 0 = Female',
        'Chest_Pain_Type': '0: typical angina, 1: atypical angina, 2: non-anginal pain, 3: asymptomatic',
        'Resting_Blood_Pressure': 'Resting blood pressure (mm Hg)',
        'Cholesterol': 'Serum cholesterol (mg/dl)',
        'Fasting_Blood_Sugar': 'Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)',
        'Resting_ECG': '0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy',
        'Max_Heart_Rate': 'Maximum heart rate achieved',
        'Exercise_Induced_Angina': 'Exercise induced angina (1 = yes, 0 = no)',
        'ST_Depression': 'ST depression induced by exercise relative to rest',
        'Slope_of_ST_Segment': '0: upsloping, 1: flat, 2: downsloping',
        'Major_Vessels_Colored': 'Number of major vessels colored by fluoroscopy',
        'Thalassemia': '0: error, 1: fixed defect, 2: normal, 3: reversable defect',
        'Heart_Disease': 'Target variable (0 = no disease, 1 = disease)'
    }
    
    for feature, description in feature_descriptions.items():
        st.write(f"**{feature}:** {description}")
    
    # Sample data
    st.subheader("🔍 Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

def show_data_analysis(df):
    """Display data analysis and visualizations"""
    st.header("📈 Data Analysis & Visualizations")
    
    # Target distribution
    st.subheader("🎯 Target Variable Distribution")
    
    target_counts = df['Heart_Disease'].value_counts()
    fig_target = px.pie(
        values=target_counts.values,
        names=['No Heart Disease', 'Has Heart Disease'],
        title="Heart Disease Distribution",
        color_discrete_sequence=['#ff9999', '#66b3ff']
    )
    fig_target.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig_target, use_container_width=True)
    
    # Age distribution
    st.subheader("👥 Age Distribution by Heart Disease")
    
    fig_age = px.histogram(
        df, 
        x='Age', 
        color='Heart_Disease',
        nbins=20,
        title="Age Distribution by Heart Disease Status",
        color_discrete_sequence=['#ff9999', '#66b3ff'],
        labels={'Heart_Disease': 'Heart Disease'}
    )
    fig_age.update_layout(barmode='overlay')
    fig_age.update_traces(opacity=0.7)
    st.plotly_chart(fig_age, use_container_width=True)
    
    # Gender analysis
    st.subheader("⚥ Gender Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Create gender analysis data
        gender_data = []
        for gender_val in [0, 1]:
            gender_name = 'Female' if gender_val == 0 else 'Male'
            for disease_val in [0, 1]:
                disease_name = 'No Disease' if disease_val == 0 else 'Has Disease'
                count = len(df[(df['Gender'] == gender_val) & (df['Heart_Disease'] == disease_val)])
                gender_data.append({
                    'Gender': gender_name,
                    'Disease_Status': disease_name,
                    'Count': count
                })
        
        gender_df = pd.DataFrame(gender_data)
        
        fig_gender = px.bar(
            gender_df,
            x='Gender',
            y='Count',
            color='Disease_Status',
            title="Heart Disease by Gender",
            color_discrete_sequence=['#ff9999', '#66b3ff']
        )
        st.plotly_chart(fig_gender, use_container_width=True)
    
    with col2:
        # Heart disease rate by gender
        gender_rate = df.groupby('Gender')['Heart_Disease'].mean() * 100
        gender_rate.index = ['Female', 'Male']
        
        fig_rate = px.bar(
            x=gender_rate.index,
            y=gender_rate.values,
            title="Heart Disease Rate by Gender (%)",
            color=gender_rate.values,
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_rate, use_container_width=True)
    
    # Chest pain analysis
    st.subheader("🫀 Chest Pain Type Analysis")
    
    chest_pain_labels = {
        0: 'Typical Angina',
        1: 'Atypical Angina', 
        2: 'Non-anginal Pain',
        3: 'Asymptomatic'
    }
    
    df_chest = df.copy()
    df_chest['Chest_Pain_Label'] = df_chest['Chest_Pain_Type'].map(chest_pain_labels)
    
    # Create chest pain analysis data
    chest_pain_data = []
    for pain_type in df_chest['Chest_Pain_Label'].unique():
        for disease_val in [0, 1]:
            disease_name = 'No Disease' if disease_val == 0 else 'Has Disease'
            count = len(df_chest[(df_chest['Chest_Pain_Label'] == pain_type) & (df_chest['Heart_Disease'] == disease_val)])
            chest_pain_data.append({
                'Chest_Pain_Type': pain_type,
                'Disease_Status': disease_name,
                'Count': count
            })
    
    chest_pain_df = pd.DataFrame(chest_pain_data)
    
    fig_chest = px.bar(
        chest_pain_df,
        x='Chest_Pain_Type',
        y='Count',
        color='Disease_Status',
        title="Heart Disease by Chest Pain Type",
        color_discrete_sequence=['#ff9999', '#66b3ff']
    )
    fig_chest.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_chest, use_container_width=True)
    
    # Numerical features correlation
    st.subheader("🔗 Correlation Analysis")
    
    numerical_features = ['Age', 'Resting_Blood_Pressure', 'Cholesterol', 
                         'Max_Heart_Rate', 'ST_Depression', 'Major_Vessels_Colored', 'Heart_Disease']
    
    corr_matrix = df[numerical_features].corr()
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Correlation Matrix of Numerical Features",
        color_continuous_scale='RdBu'
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Box plots for numerical features
    st.subheader("📦 Distribution of Numerical Features")
    
    numerical_cols = ['Age', 'Resting_Blood_Pressure', 'Cholesterol', 'Max_Heart_Rate', 'ST_Depression']
    
    for col in numerical_cols:
        fig_box = px.box(
            df,
            x='Heart_Disease',
            y=col,
            title=f"{col} Distribution by Heart Disease",
            color='Heart_Disease',
            color_discrete_sequence=['#ff9999', '#66b3ff']
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

def show_ml_models(df):
    """Display machine learning models and their performance"""
    st.header("🤖 Machine Learning Models")
    
    # Preprocess data
    X, y, df_clean = preprocess_data(df)
    
    # Train models
    with st.spinner("🔄 Training models..."):
        results, X_test, y_test = train_models(X, y)
    
    st.success("✅ Models trained successfully!")
    
    # Model comparison
    st.subheader("📊 Model Performance Comparison")
    
    # Create performance comparison
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    fig_comparison = px.bar(
        x=model_names,
        y=accuracies,
        title="Model Accuracy Comparison",
        color=accuracies,
        color_continuous_scale='viridis',
        text=[f"{acc:.3f}" for acc in accuracies]
    )
    fig_comparison.update_traces(textposition='outside')
    fig_comparison.update_layout(yaxis_title="Accuracy", xaxis_title="Model")
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    # Detailed model results
    st.subheader("📋 Detailed Model Results")
    
    selected_model = st.selectbox("Select a model to view details:", model_names)
    
    if selected_model:
        model_results = results[selected_model]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Accuracy", f"{model_results['accuracy']:.3f}")
            
            # Confusion Matrix
            cm = confusion_matrix(model_results['y_test'], model_results['predictions'])
            
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                title="Confusion Matrix",
                color_continuous_scale='Blues'
            )
            fig_cm.update_layout(
                xaxis_title="Predicted",
                yaxis_title="Actual",
                xaxis=dict(tickmode='array', tickvals=[0, 1], ticktext=['No Disease', 'Has Disease']),
                yaxis=dict(tickmode='array', tickvals=[0, 1], ticktext=['No Disease', 'Has Disease'])
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        
        with col2:
            # Classification Report
            report = model_results['classification_report']
            
            st.write("**Classification Report:**")
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)
            
            # ROC Curve
            fpr, tpr, _ = roc_curve(model_results['y_test'], model_results['probabilities'])
            roc_auc = auc(fpr, tpr)
            
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC Curve (AUC = {roc_auc:.3f})'))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')))
            fig_roc.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate"
            )
            st.plotly_chart(fig_roc, use_container_width=True)
    
    # Feature importance (for tree-based models)
    st.subheader("🎯 Feature Importance")
    
    tree_models = ['Random Forest', 'Gradient Boosting']
    selected_tree_model = st.selectbox("Select a tree-based model:", tree_models)
    
    if selected_tree_model in results:
        feature_imp_fig = create_feature_importance_plot(
            results[selected_tree_model]['model'], 
            X.columns
        )
        if feature_imp_fig:
            st.plotly_chart(feature_imp_fig, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")

def show_prediction(df):
    """Display prediction interface"""
    st.header("🔮 Heart Disease Prediction")
    
    # Preprocess data and train models
    X, y, df_clean = preprocess_data(df)
    results, _, _ = train_models(X, y)
    
    st.subheader("📝 Enter Patient Information")
    
    # Create input form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", min_value=20, max_value=100, value=50)
            gender = st.selectbox("Gender", ["Male", "Female"])
            chest_pain = st.selectbox("Chest Pain Type", 
                                    ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
            resting_bp = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=250, value=120)
            cholesterol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
            fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        
        with col2:
            resting_ecg = st.selectbox("Resting ECG", 
                                     ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
            max_hr = st.slider("Maximum Heart Rate", min_value=60, max_value=220, value=150)
            exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
            st_depression = st.slider("ST Depression", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
            slope = st.selectbox("Slope of ST Segment", ["Upsloping", "Flat", "Downsloping"])
            major_vessels = st.slider("Major Vessels Colored", min_value=0, max_value=4, value=0)
            thalassemia = st.selectbox("Thalassemia", ["Error", "Fixed Defect", "Normal", "Reversible Defect"])
        
        submitted = st.form_submit_button("🔮 Predict Heart Disease", use_container_width=True)
    
    if submitted:
        # Convert inputs to model format
        gender_val = 1 if gender == "Male" else 0
        chest_pain_val = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(chest_pain)
        fasting_bs_val = 1 if fasting_bs == "Yes" else 0
        resting_ecg_val = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
        exercise_angina_val = 1 if exercise_angina == "Yes" else 0
        slope_val = ["Upsloping", "Flat", "Downsloping"].index(slope)
        thalassemia_val = ["Error", "Fixed Defect", "Normal", "Reversible Defect"].index(thalassemia)
        
        # Create input DataFrame with proper column names
        input_data = pd.DataFrame([[
            age, gender_val, chest_pain_val, resting_bp, cholesterol, fasting_bs_val,
            resting_ecg_val, max_hr, exercise_angina_val, st_depression, slope_val,
            major_vessels, thalassemia_val
        ]], columns=X.columns)
        
        # Make predictions with all models
        st.subheader("🎯 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        predictions = {}
        for i, (model_name, model_data) in enumerate(results.items()):
            model = model_data['model']
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            predictions[model_name] = {
                'prediction': prediction,
                'probability': probability
            }
            
            with [col1, col2, col3][i]:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="warning-box">
                        <h3>{model_name}</h3>
                        <h2>⚠️ HIGH RISK</h2>
                        <p>Probability: {probability:.1%}</p>
                        <p>Recommendation: Consult a cardiologist immediately</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="success-box">
                        <h3>{model_name}</h3>
                        <h2>✅ LOW RISK</h2>
                        <p>Probability: {probability:.1%}</p>
                        <p>Recommendation: Continue healthy lifestyle</p>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Overall prediction
        avg_probability = np.mean([pred['probability'] for pred in predictions.values()])
        overall_prediction = 1 if avg_probability > 0.5 else 0
        
        st.subheader("🎯 Overall Assessment")
        
        if overall_prediction == 1:
            st.markdown(f"""
            <div class="warning-box">
                <h2>⚠️ HIGH RISK OF HEART DISEASE</h2>
                <h3>Average Risk Probability: {avg_probability:.1%}</h3>
                <p><strong>Recommendations:</strong></p>
                <ul style="text-align: left;">
                    <li>Schedule an appointment with a cardiologist immediately</li>
                    <li>Consider lifestyle changes (diet, exercise)</li>
                    <li>Monitor blood pressure and cholesterol regularly</li>
                    <li>Follow up with regular health checkups</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="success-box">
                <h2>✅ LOW RISK OF HEART DISEASE</h2>
                <h3>Average Risk Probability: {avg_probability:.1%}</h3>
                <p><strong>Recommendations:</strong></p>
                <ul style="text-align: left;">
                    <li>Maintain current healthy lifestyle</li>
                    <li>Continue regular exercise and balanced diet</li>
                    <li>Schedule annual health checkups</li>
                    <li>Monitor key health indicators</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk factors analysis
        st.subheader("🔍 Risk Factor Analysis")
        
        risk_factors = []
        if age > 65:
            risk_factors.append("Advanced age (>65)")
        if resting_bp > 140:
            risk_factors.append("High blood pressure (>140 mmHg)")
        if cholesterol > 240:
            risk_factors.append("High cholesterol (>240 mg/dl)")
        if max_hr < 100:
            risk_factors.append("Low maximum heart rate (<100 bpm)")
        if st_depression > 2:
            risk_factors.append("High ST depression (>2)")
        if major_vessels > 2:
            risk_factors.append("Multiple major vessels affected")
        if exercise_angina == "Yes":
            risk_factors.append("Exercise-induced angina")
        
        if risk_factors:
            st.warning(f"**Identified Risk Factors:** {', '.join(risk_factors)}")
        else:
            st.success("**No major risk factors identified**")

def show_insights(df):
    """Display insights and recommendations"""
    st.header("📊 Insights & Recommendations")
    
    # Key insights
    st.subheader("🔍 Key Insights from the Data")
    
    # Calculate insights
    heart_disease_rate = (df['Heart_Disease'].sum() / len(df)) * 100
    male_heart_rate = (df[df['Gender'] == 1]['Heart_Disease'].sum() / len(df[df['Gender'] == 1])) * 100
    female_heart_rate = (df[df['Gender'] == 0]['Heart_Disease'].sum() / len(df[df['Gender'] == 0])) * 100
    
    avg_age_disease = df[df['Heart_Disease'] == 1]['Age'].mean()
    avg_age_no_disease = df[df['Heart_Disease'] == 0]['Age'].mean()
    
    # Most common chest pain type for heart disease
    chest_pain_disease = df[df['Heart_Disease'] == 1]['Chest_Pain_Type'].mode()[0]
    chest_pain_labels = {0: 'Typical Angina', 1: 'Atypical Angina', 2: 'Non-anginal Pain', 3: 'Asymptomatic'}
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **📊 Dataset Statistics:**
        - Overall heart disease rate: {heart_disease_rate:.1f}%
        - Male heart disease rate: {male_heart_rate:.1f}%
        - Female heart disease rate: {female_heart_rate:.1f}%
        - Average age with disease: {avg_age_disease:.1f} years
        - Average age without disease: {avg_age_no_disease:.1f} years
        """)
    
    with col2:
        st.info(f"""
        **🎯 Key Findings:**
        - Most common chest pain type in heart disease: {chest_pain_labels[chest_pain_disease]}
        - Gender difference: {'Males' if male_heart_rate > female_heart_rate else 'Females'} have higher risk
        - Age factor: {avg_age_disease - avg_age_no_disease:.1f} years difference between groups
        - Dataset balance: {'Balanced' if abs(heart_disease_rate - 50) < 10 else 'Imbalanced'}
        """)
    
    # Risk factors analysis
    st.subheader("⚠️ Risk Factors Analysis")
    
    # Analyze risk factors
    risk_analysis = {}
    
    # Age groups
    age_groups = pd.cut(df['Age'], bins=[0, 40, 50, 60, 100], labels=['<40', '40-50', '50-60', '>60'])
    age_risk = df.groupby(age_groups)['Heart_Disease'].mean() * 100
    
    # Blood pressure groups
    bp_groups = pd.cut(df['Resting_Blood_Pressure'], bins=[0, 120, 140, 300], labels=['Normal', 'High', 'Very High'])
    bp_risk = df.groupby(bp_groups)['Heart_Disease'].mean() * 100
    
    # Cholesterol groups
    chol_groups = pd.cut(df['Cholesterol'], bins=[0, 200, 240, 600], labels=['Normal', 'High', 'Very High'])
    chol_risk = df.groupby(chol_groups)['Heart_Disease'].mean() * 100
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Age Groups Risk:**")
        for age_group, risk in age_risk.items():
            st.write(f"- {age_group}: {risk:.1f}%")
    
    with col2:
        st.write("**Blood Pressure Risk:**")
        for bp_group, risk in bp_risk.items():
            st.write(f"- {bp_group}: {risk:.1f}%")
    
    with col3:
        st.write("**Cholesterol Risk:**")
        for chol_group, risk in chol_risk.items():
            st.write(f"- {chol_group}: {risk:.1f}%")
    
    # Recommendations
    st.subheader("💡 Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **For Healthcare Professionals:**
        - Use ensemble methods (Random Forest, Gradient Boosting) for better accuracy
        - Focus on chest pain type, age, and exercise-induced angina as key predictors
        - Consider gender differences in risk assessment
        - Implement regular screening for high-risk age groups (>50 years)
        """)
    
    with col2:
        st.success("""
        **For Patients:**
        - Maintain healthy blood pressure (<140 mmHg)
        - Keep cholesterol levels below 240 mg/dl
        - Exercise regularly to improve maximum heart rate
        - Pay attention to chest pain symptoms
        - Regular health checkups, especially after age 50
        """)
    
    # Model recommendations
    st.subheader("🤖 Model Recommendations")
    
    st.info("""
    **Best Performing Models:**
    1. **Random Forest**: Best overall accuracy and interpretability
    2. **Gradient Boosting**: High accuracy with good feature importance
    3. **Logistic Regression**: Good baseline with interpretable coefficients
    
    **Deployment Considerations:**
    - Use ensemble voting for production systems
    - Implement confidence thresholds for predictions
    - Regular model retraining with new data
    - A/B testing for model performance monitoring
    """)

if __name__ == "__main__":
    main()
