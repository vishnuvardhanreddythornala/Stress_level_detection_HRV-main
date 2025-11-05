import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf
from tabulate import tabulate
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from sklearn.preprocessing import StandardScaler, LabelEncoder

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

st.set_page_config(
    layout="wide",  # Expands content area
    initial_sidebar_state="expanded",  # Keeps sidebar open
)

# Load Data & Model
df = pd.read_csv("/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/data/dataset/test.csv")
model = tf.keras.models.load_model("stress_model.h5", compile=False)
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Initialize session state for Home page
if "home_selected" not in st.session_state:
    st.session_state.home_selected = True

if "page" not in st.session_state:
    st.session_state.page = "home"

st.markdown(
    """
    <style>
    /* Reduce the width of the sidebar */
    [data-testid="stSidebar"] {
        width: 200px !important;  /* Adjust width as needed */
    }
    </style>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.sidebar.header("Model Menu")

    home_button = st.button("Home", key="home_button")
    dataset_button = st.button("Dataset", key="dataset_button")
    data_preprocessing_button = st.button("Data Preprocessing", key="data_preprocessing_button")
    eda_button = st.button("EDA", key="eda_button")
    model_button = st.button("Model", key="model_button")
    predict_button = st.button("Predict", key="predict_button")

# Handle button clicks
if home_button:
    st.session_state.home_selected = True
    st.session_state.page = "home"
    st.session_state.predict_clicked = False  # Reset prediction flag

if dataset_button:
    st.session_state.home_selected = False
    st.session_state.page = "dataset"
    st.session_state.predict_clicked = False  # Reset prediction flag

if data_preprocessing_button:
    st.session_state.home_selected = False
    st.session_state.page = "data_preprocessing"
    st.session_state.predict_clicked = False  # Reset prediction flag

if eda_button:
    st.session_state.home_selected = False
    st.session_state.page = "eda"
    st.session_state.predict_clicked = False  # Reset prediction flag

if model_button:
    st.session_state.home_selected = False
    st.session_state.page = "model"
    st.session_state.predict_clicked = False  # Reset prediction flag

if predict_button:
    st.session_state.home_selected = False
    st.session_state.page = "predict"


# Landing/Home Page: Description & Image
if st.session_state.home_selected:
    st.header("Multi-Class Stress Detection Application")

    st.image("/home/k8sdev1/Downloads/Heart Disease (1).png", width=400)

    st.write("This dataset comprises of heart rate variability (HRV) indices computed from the multimodal SWELL knowledge work (SWELL-KW) dataset for research on stress. The SWELL was collected by researchers at the Institute for Computing and Information Sciences at Radboud University. It is a result of experiments conducted on 25 subjects doing typical office work (for example writing reports, making presentations, reading e-mail and searching for information). The subject went through typical working stressors such as receiving unexpected emails interruptions and pressure to complete their work on time. The experiment recorded various data including computer logging, facial expression, body postures, ECG signal, and skin conductance. The researchers also recorded the"
             "The system classifies stress levels into three categories: No Stress, Time Pressure, and Interruption.")
    
    st.write("To get started, you can explore the dataset, preprocess the data, or check the model's performance from the sidebar.")

# Sidebar Options (remain same, these will be shown when not in Home)
if st.session_state.page == "dataset":
    st.write("This SWELL dataset was collected by researchers at the Institute for Computing and Information Sciences at Radboud University. It is a result of experiments conducted on 25 subjects doing typical office work (for example writing reports, making presentations, reading e-mail and searching for information)")
    st.write(df.sample(10))

if st.session_state.page == "data_preprocessing":
    st.write("Scaling the numerical columns after dropping categorical column 'condition'")
    X = df.drop(columns=['condition'])
    y = df['condition']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    st.write(X_scaled_df.sample(5))

    label_encoder = LabelEncoder()
    df['condition'] = label_encoder.fit_transform(df['condition'])
    st.write("Label Encoding Categorical Column = 'Condition'")
    st.write(df.sample(10))

if st.session_state.page == "eda":
    st.write("### Statistical Analysis:")
    st.write(df.describe())

    df['condition'] = df['condition'].fillna("Unknown")

    label_encoder = LabelEncoder()
    df['condition'] = label_encoder.fit_transform(df['condition'])

    correlation_matrix = df.corr()

    fig, ax = plt.subplots(figsize=(20, 10))  # Adjust size if needed
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)

    st.write("### Correlation Matrix Heatmap")
    st.pyplot(fig)


if st.session_state.page == "model":
    st.header("Model Architecture & Performance")

    model = tf.keras.models.load_model("stress_model.h5", compile=False)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    layers_data = [[layer.name, str(layer.output.shape), f"{layer.count_params():,}"] for layer in model.layers]

    table_markdown = tabulate(layers_data, headers=["Layer (Type)", "Output Shape", "Param #"], tablefmt="github")

    st.markdown(f"```\n{table_markdown}\n```")

    model_summary = []
    model.summary(print_fn=lambda x: model_summary.append(x))  

    try:
        ddf = pd.read_csv("test.csv")
        df.dropna(inplace=True)

        scaler = joblib.load("scaler.pkl")
        label_encoder = joblib.load("label_encoder.pkl")

        X = df.drop(columns=['condition'])
        y = label_encoder.transform(df['condition'])  

        X_scaled = scaler.transform(X)
        X_reshaped = np.expand_dims(X_scaled, axis=2)

        st.subheader("Model Accuracy on Test Data")
        loss, accuracy = model.evaluate(X_reshaped, y, verbose=0)
        st.write(f"**Test Accuracy:** {accuracy:.4f}")
        st.write(f"**Test Loss:** {loss:.4f}")

    except Exception as e:
        st.error(f"Error loading dataset: {e}")

    st.subheader("Model Performance (Accuracy & Loss)")
    history_path = "history.pkl"
    if os.path.exists(history_path):
        try:
            history = joblib.load(history_path)

            if 'accuracy' in history and 'loss' in history:
                fig, ax = plt.subplots(1, 2, figsize=(12, 5))

                ax[0].plot(history.get('accuracy', []), label='Train Accuracy')
                ax[0].plot(history.get('val_accuracy', []), label='Validation Accuracy')
                ax[0].set_title("Accuracy Over Epochs")
                ax[0].set_xlabel("Epochs")
                ax[0].set_ylabel("Accuracy")
                ax[0].legend()

                ax[1].plot(history.get('loss', []), label='Train Loss')
                ax[1].plot(history.get('val_loss', []), label='Validation Loss')
                ax[1].set_title("Loss Over Epochs")
                ax[1].set_xlabel("Epochs")
                ax[1].set_ylabel("Loss")
                ax[1].legend()

                st.pyplot(fig)
            else:
                st.write("History file is missing required keys.")

        except Exception as e:
            st.error(f"Error loading history: {e}")
    else:
        st.write("Training history not found. Retrain the model to visualize performance.")

if "predict_clicked" not in st.session_state:
    st.session_state.predict_clicked = False

if st.session_state.page == "predict":
    st.session_state.predict_clicked = True 

    # ✅ Keep UI Persistent After Clicking "Predict"
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.uploaded_df = df  # Store in session state

    # Keep Data Persistent after Upload
    if "uploaded_df" in st.session_state and st.session_state.uploaded_df is not None:
        df = st.session_state.uploaded_df

        if df.isnull().values.any():
            st.error("Dataset contains missing values. Please clean your data.")
        else:
            try:
                X_scaled = scaler.transform(df.select_dtypes(include=[np.number]))  
                X_reshaped = np.expand_dims(X_scaled, axis=2)

                predictions = model.predict(X_reshaped)
                predicted_classes = np.argmax(predictions, axis=1)

                # Convert to readable class labels
                df['Predicted_Stress_Level'] = label_encoder.inverse_transform(predicted_classes)

                st.write("### Data with Predictions")
                st.dataframe(df[['Predicted_Stress_Level']])

                #Visualization
                st.write("### Stress Level Distribution")
                fig, ax = plt.subplots()
                sns.countplot(x=df['Predicted_Stress_Level'], palette="coolwarm", ax=ax)
                st.pyplot(fig)

                # History Tracking (optional)
                # if "history" not in st.session_state:
                #     st.session_state.history = []
                # st.session_state.history.append(df[['Predicted_Stress_Level']])

                # if st.session_state.history:
                #     st.write("### Prediction History")
                #     st.dataframe(pd.concat(st.session_state.history))

            except Exception as e:
                st.error(f"Error: {e}")
