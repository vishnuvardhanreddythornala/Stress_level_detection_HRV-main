import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder

class DataContent:
    """Class to store project markdown descriptions."""

    problem_statement = """
    ## 🏥 Problem Statement
    Stress is a significant factor contributing to heart disease. 
    This study aims to predict the type of stress in individuals by analyzing their stress levels in various situations. 
    The dataset includes physiological and psychological stress indicator, such as **heart rate variability**. 
    Using machine learning models, we will classify individuals into different risk categories (no stress, time pressure, interruption) based on their stress responses. This prediction can help in early intervention and personalized recommendations for stress management to reduce heart disease risk.

    ### 🎯 Project Objective  
    This project aims to **leverage machine learning techniques** to develop a **reliable type of stress prediction model**.  
    By utilizing **advanced data preprocessing, feature selection, and classification algorithms**,  
    the study seeks to **enhance diagnostic accuracy**.

    ### 🧠 Machine Learning Model Used  
    The research integrates **machine learning model** to determine the type of stress using:  
    🔹 **1D-CNN**

    ### 📊 Model Evaluation Metrics  
    The model will be evaluated using the following key metrics:  
    ✅ **Precision**

    ✅ **Recall**

    ✅ **F1-score** 
    
    ✅  **Accuracy** 
    
    ### 🌐 Web-Based Implementation  
    By building a **user-friendly web application** using **Streamlit**,  
    this project ensures **accessibility and ease of use** for **medical professionals**,  
    enabling them to make **informed decisions** regarding **stress level management to avoid heart disease risks**.  

    🏆 **Ultimately, this study highlights the potential of machine learning in accurately predicting type of stress using HRV data.**
    """

    project_data_details = """
    ## 🏥 Project Data Description

    ### 🔍 Context
    This dataset comprises of heart rate variability (HRV) indices computed from the multimodal SWELL knowledge work (SWELL-KW) dataset for research on stress. The SWELL was collected by researchers at the Institute for Computing and Information Sciences at Radboud University. 
    It is a result of experiments conducted on 25 subjects doing typical office work (for example writing reports, making presentations, reading e-mail and searching for information). The subject went through typical working stressors such as receiving unexpected emails interruptions and pressure to complete their work on time. 
    The experiment recorded various data including computer logging, facial expression, body postures, ECG signal, and skin conductance. The system classifies stress levels into three categories: No Stress, Time Pressure, and Interruption.
    

    ### 📂 Content
    The dataset consists of different patient records, used to evaluate stress function.  
    The dataset classified results into three categories:  
    - ✅ **Time Pressure**
    - ✅ **Interruption** 
    - ❌ **No Stress**  

    ### 📌 Data Source
    This **SWELL** dataset was collected by researchers at the Institute for Computing and Information Sciences at Radboud University. It is a result of experiments conducted on 25 subjects doing typical office work (for example writing reports, making presentations, reading e-mail and searching for information)  
    and other medical research institutions focused on non-medical fields of science and engineering.

    This dataset provides critical medical insights into stress levels and helps in developing predictive models for early diagnosis and improved patient care.
    """

    Data_preprocessing ="""
    ## 🛠 **1️⃣ What is Data Preprocessing & Why is it Important?**  
    Data preprocessing is a **crucial step** in machine learning that ensures raw data is transformed into a clean and structured format for better model performance. It involves handling **missing values, encoding categorical data, scaling features, and splitting data** to avoid leakage.  

    In stress prediction, proper preprocessing is **especially important** because incorrect handling of missing data or improper scaling can lead to **misleading results** in medical diagnosis.  

    ---

    ## 🏗 **2️⃣ Basic Preprocessing: Data Type Conversion & Exploratory Data Analysis (EDA)**  
    Before applying advanced techniques, it's important to **understand** and **clean** the dataset by performing basic preprocessing steps:  

    ### 🏷 **Checked Data Types & Missing Values**  
    🔹 **Checked Data Types:** Ensured that numerical and categorical columns are correctly formatted.  
    🔹 **Checked Missing Values & Duplicates:** Identified missing entries and ensured no duplicate records exist.  
    🔹 **Computed Summary Statistics:** Used `.describe()` to check data distribution and spot anomalies.  

    ### 📊 **Exploratory Data Analysis (EDA) to Understand Data Patterns**  
    EDA helps visualize relationships between features and the target variable (`Result`), leading to better insights:  

    📌 **1️⃣ Heatmap for Correlation Analysis**  
    - Plotted a **heatmap** to check correlations between numerical features.  
    - Helped identify **highly correlated** features that might impact the model.  

    📌 **2️⃣ Boxplots to Detect Outliers**  
    - Created **boxplots** for each numerical column to identify outliers.  
    - Used these insights to later apply **outlier treatment methods**.      

    ---

    ## 📏 **Feature Scaling Using Standard Scaler**  
    After handling missing values, numerical features were **standardized** using **StandardScaler** to ensure all values have:  
    - **Mean = 0**  
    - **Standard Deviation = 1**  

    💡 **Why Standard Scaling?**  
    - It helps models like **Logistic Regression, SVM, and Neural Networks** perform better.  
    - It ensures that all numerical features contribute equally to the model.  

    ---

    ## 🎯 **Target Variable Encoding for Better Model Performance**  
    The target variable `Result` originally had the following encoding:  
    - **1 → No Stress**
    - **2 → Time Pressure**
    - **3 → Interruption**

    To make it more suitable for binary classification, we **remapped** it to:  
    - **1 → 0 (No Stress)**  
    - **2 → 1 (Time Pressure)**
    - **3 → 2 (Interruption)**  

    🔎 **Why This Encoding?**  
    - Standard binary classification models expect the positive class to be `1` and the negative class to be `0`.  
    - This prevents models from misinterpreting `2` as a stronger positive class than `1`.  

    ---

    This structured approach to **data preprocessing** ensures that the dataset is clean, well-prepared, and optimized for **accurate type of stress and avoiding heart disease**. 🚀 
    """

    ml_models = """ 
        ## 🚀 Deep Learning Model for stress type Prediction

        ### **1D-CNN**
        
        A Deep learning model that captures complex relationships in data. It consists of multiple layers with activation functions to learn patterns effectively.

        🔹 **Default Model Performance:**
        Overfitting due to insufficient hidden layers and training epochs.

        🔹 **Hyperparameter Tuning:**
        - Tuned **hidden_layer_sizes** to (11,9) for best performance.
        - Used **relu** activation for non-linearity.

        **Best Parameters:** `{activation: 'relu', hidden_layer_sizes: (11, 9), max_iter: 500, solver: 'adam'}`

        After evaluating the model, the **'1D - CNN** achieved the best performance. It effectively combines multiple classifiers, leveraging their strengths to **reduce overfitting** and **improve accuracy**.

        ### 📊 **It was used for stress detection because:**
        ✅ **Reduces Overfitting** by combining multiple models.  
        ✅ **Improves Generalization** by leveraging diverse algorithms.  
        ✅ **Balances Bias-Variance Tradeoff**, leading to better results.

        The **1D - CNN** effectively balances performance and generalization, making it the best choice for **predicting type of stess from a subject**. 🚀
        """


class DataTable:
    """Class to handle dataset loading and displaying with AgGrid."""
    
    def __init__(self, df):
        self.df = df

    def display_table(self):
        df_preview = self.df.head(100)

        gb = GridOptionsBuilder.from_dataframe(df_preview)
        gb.configure_default_column(
            groupable=True,
            value=True,
            enableRowGroup=True,
            editable=False
        )

        gb.configure_grid_options(
            rowHeight=40,
            headerHeight=50,
            domLayout="autoHeight",
            suppressHorizontalScroll=True,
            enableSorting=True,
            enableFilter=True,
            rowSelection='multiple',
        )

        grid_options = gb.build()

        custom_css = {
            ".ag-header": {  
                "background-color": "#0047AB",
                "color": "#FFFFFF",
                "font-size": "16px",
                "font-weight": "bold",
                "text-align": "center",
                "border-bottom": "2px solid #CCCCCC",
                "padding": "10px"
            },
            ".ag-header-cell": {
                "background-color": "#0047AB !important",
                "color": "#FFFFFF !important",
                "border": "none",
                "padding": "5px",
                "height": "50px",
                "display": "flex",
                "align-items": "center",
                "justify-content": "center",
            },
            ".ag-row-odd": {
                "background-color": "#F8F9FA",
            },
            ".ag-row-even": {
                "background-color": "#E9ECEF",
            },
            ".ag-body": {
                "border": "2px solid #CCCCCC",
            },
            ".ag-cell": {
                "font-size": "14px",
                "color": "#333333",
            }
        }

        AgGrid(
            df_preview,
            gridOptions=grid_options,
            enable_enterprise_modules=True,
            theme="balham",
            height=600,
            custom_css=custom_css
        )
