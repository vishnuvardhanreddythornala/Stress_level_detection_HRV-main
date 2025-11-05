import os
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder, StandardScaler

class ModelPredictor:
    def __init__(self):
        self.model_file = '/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/src/Stress_Model_CNN.h5'
        self.train_file = '/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/data/dataset/train.csv'
        self.test_file = '/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/data/dataset/test.csv'
        self.model = self.load_model()
        self.scaler = joblib.load("/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/src/scaler.pkl")
        self.le = joblib.load("/home/k8sdev1/Ak/VS_Tasks/St.Anns/HRV Stress/src/label_encoder.pkl")

    def load_model(self):
        try:
            model = load_model(self.model_file)
            st.success("Model Loaded Successfully")
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None

    def load_data(self, uploaded_file):
        try:
            if uploaded_file.name.endswith('.csv'):
                data = pd.read_csv(uploaded_file)
            else:
                data = pd.read_excel(uploaded_file)

            st.write("Uploaded Data Preview")
            st.dataframe(data.head())  # This will confirm it's a DataFrame
            st.success("File Uploaded Successfully")
            return data
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None


    def preprocess_data(self, data):
        try:
            if isinstance(data, pd.DataFrame):
                if 'condition' in data.columns:
                    data['condition'] = self.le.transform(data['condition'])
                
                selected_columns = self.scaler.feature_names_in_
                data_selected = data[selected_columns]
                
                scaled_data = self.scaler.transform(data_selected)
                data_reshaped = scaled_data.reshape(scaled_data.shape[0], scaled_data.shape[1], 1)

                st.success("Data Preprocessed Successfully")
                return data_reshaped, data  # Return both
            else:
                st.error("Invalid data format for preprocessing")
                return None, None
        except Exception as e:
            st.error(f"Error preprocessing data: {e}")
            return None, None


    def make_predictions(self, data):
        try:
            processed_data, original_data = self.preprocess_data(data)

            if processed_data is not None:
                predictions = self.model.predict(processed_data)
                original_data['Predictions'] = predictions.argmax(axis=1)
                original_data['Outcome_Label'] = original_data['Predictions'].map({0: 'No-stress', 1: 'Time Pressure', 2: 'Interruption'})

                st.subheader("Sample Predictions")
                st.dataframe(original_data.head(10))

                csv = original_data.to_csv(index=False)
                st.download_button("Download Predictions", csv, file_name="predictions.csv", mime="text/csv")
            else:
                st.error("Preprocessing failed!")
        except Exception as e:
            st.error(f"Error making predictions: {e}")


