import streamlit as st
import pandas as pd
import numpy as np
# from src.preprocessing import DataPreprocessor
from src.visualizations import DataVisualizer
from src.models import ModelPredictor
from src.styles import TITLE_STYLE, SIDEBAR_STYLE
from src.streamlit_utils import DataContent, DataTable
from ydata_profiling import ProfileReport
from streamlit.components.v1 import html
import streamlit.components.v1 as components
import io
import joblib
from sklearn import preprocessing

from pathlib import Path

# Get the base directory (folder where main.py lives)
BASE_DIR = Path(__file__).resolve().parent

# Define data paths dynamically
DATA_DIR = BASE_DIR / "data"
TEST_FILE = BASE_DIR / "test.csv"
TRAIN_FILE = BASE_DIR / "train.csv"

MODEL_PATH = DATA_DIR / "models_pkl" / "Stress_Model_CNN.h5"
SCALER_PATH = DATA_DIR / "preprocess_pkl" / "scaler.pkl"
ENCODER_PATH = DATA_DIR / "preprocess_pkl" / "label_encoder.pkl"
IMAGE_PATH = BASE_DIR / "file-1651501215233-566829326-Know About Risk Of Stress on Heart Disease.png"




st.set_page_config(
    page_title="Heart Condition Detection",
    layout="wide",  # Expands content area
    initial_sidebar_state="expanded",  # Keeps sidebar open
)

def convert_df_to_csv(df):
        output = io.StringIO()
        df.to_csv(output, index=False)
        return output.getvalue()

def main():
    st.markdown(TITLE_STYLE, unsafe_allow_html=True)
    st.markdown(SIDEBAR_STYLE, unsafe_allow_html=True)

    st.markdown('<h1 class="styled-title">Multi-Class Stress Detection Application</h1>', unsafe_allow_html=True)

    st.sidebar.markdown('<div class="sidebar-title">Select Options</div>', unsafe_allow_html=True)
    

    if 'page' not in st.session_state:
        st.session_state['page'] = "Problem Statement"

    if "df" not in st.session_state:
        st.session_state.df = None 
    
    if 'pre_df' not in st.session_state:
        st.session_state.pre_df = None
    
    if 'data' not in st.session_state:
        st.session_state.data = None

    if 'preprocessed' not in st.session_state:
        st.session_state.preprocessed = None

    # Sidebar buttons
    if st.sidebar.button("Problem Statement"):
        st.session_state['page'] = "Problem Statement"

    if st.sidebar.button("Project Data Description"):
        st.session_state['page'] = "Project Data Description"

    if st.sidebar.button("Sample Training Data"):
        st.session_state['page'] = "Sample Training Data"

    if st.sidebar.button("Know About Data"):
        st.session_state['page'] = "Know About Data"

    if st.sidebar.button("Data Preprocessing"):
        st.session_state['page'] = "Data Preprocessing"

    if st.sidebar.button("Exploratory Data Analysis"):
        st.session_state['page'] = "Exploratory Data Analysis"

    if st.sidebar.button("Machine Learning Models Used"):
        st.session_state['page'] = "Machine Learning Models Used"

    if st.sidebar.button("Model Predictions"):
        st.session_state['page'] = "Model Predictions"

################################################################################################################

    if st.session_state['page']== "Problem Statement":
        st.image(str(IMAGE_PATH), width=300)
        st.markdown(DataContent.problem_statement)
    
    elif  st.session_state['page'] == "Project Data Description":
        st.markdown(DataContent.project_data_details)

    elif st.session_state['page'] == "Sample Training Data":
        st.markdown("## 📊 Training Data Preview")
        st.write("🔍 Below is an **interactive table** displaying the first 100 rows:")
        file_path = TEST_FILE
        st.session_state.df = pd.read_csv(file_path)
        data_table = DataTable(df=st.session_state.df)
        data_table.display_table()


    elif  st.session_state['page'] == "Know About Data":
        file_path = TEST_FILE
        st.session_state.df = pd.read_csv(file_path)
        st.header("Data Information")

        if "profile_report_generated" not in st.session_state:
            with st.status("⏳ Generating Overall Data Profile Report...", expanded=True) as status:
                profile = ProfileReport(st.session_state.df, explorative=True)
                profile.to_file("ydata_profiling_report.html")
                st.session_state["profile_report_generated"] = True  # Mark as generated
                status.update(label="✅ Report Generated Successfully!", state="complete")

        try:
            with open("ydata_profiling_report.html", "r", encoding="utf-8") as f:
                report_html = f.read()
            html(report_html, height=1000,width=800, scrolling=True)  

        except FileNotFoundError:
            st.error("Report file not found. Please try again.")
        except Exception as e:
            st.error(f"An error occurred: {e}")


    elif  st.session_state['page'] == "Data Preprocessing":
        st.markdown(DataContent.Data_preprocessing)
        pre_df_file = TEST_FILE
        st.session_state.pre_df = pd.read_csv(pre_df_file)
        st.write("### Preprocessed Data Preview (First 15 Rows)")
        data_table = DataTable(df=st.session_state.pre_df.head(15))
        data_table.display_table()


    elif st.session_state['page'] == "Exploratory Data Analysis":
        file_path = TEST_FILE
        st.session_state.df = pd.read_csv(file_path)
        st.header("Data Visualization")
        visualizer = DataVisualizer()
        
        plot_type = st.selectbox("Select Visualization", 
            ["Correlation Heatmap", "Feature Boxplots"])
        
        if plot_type == "Correlation Heatmap":
            with st.spinner("Generating Correlation Heatmap..."):
                fig = visualizer.plot_correlation_heatmap(st.session_state.df)
                st.plotly_chart(fig, use_container_width=False)
        
        elif plot_type == "Feature Boxplots":
            with st.spinner("Generating Box Plots..."):
                fig = visualizer.plot_boxplots(st.session_state.df)
                st.plotly_chart(fig, use_container_width=False)
           
    elif st.session_state['page'] == "Machine Learning Models Used":
        st.markdown(DataContent.ml_models)
        df_metrics = pd.read_csv(TEST_FILE)
        data_table = DataTable(df=df_metrics)  
        data_table.display_table()
             


    elif st.session_state.get('page') == "Model Predictions":
        uploaded_file = st.file_uploader("Choose a CSV or Excel File", type=['csv', 'xlsx'])
        if uploaded_file is not None:
            predictor = ModelPredictor()
            data = predictor.load_data(uploaded_file)

            if st.button("Load Model & Predict"):
                with st.spinner("Making Predictions..."):
                    predictor.make_predictions(data)
                    


if __name__ == "__main__":
    main()