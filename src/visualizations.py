import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from plotly.subplots import make_subplots


class DataVisualizer:
    def __init__(self):
        self.layout = {
            'template': 'plotly_white',
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'black',
            'font': dict(color='white')
        }
    
    def plot_correlation_heatmap(self, data):
        """
        Create a correlation heatmap for numerical features using Plotly
        """
        data["condition"] = data["condition"].map({"time pressure": 1, "no stress": 0, "interruption": 2})
        correlation_matrix = data.corr()

        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmin=-1,
            zmax=1,
            colorbar=dict(title='Correlation'),
            text=correlation_matrix.round(2).astype(str).values, 
            texttemplate="%{text}",  
            hoverinfo="text" 
        ))

        fig.update_layout(
            **self.layout,
            title='Correlation Heatmap',
            title_x=0.4,
            xaxis_title='Features',
            yaxis_title='Features',
            width=1000,
            height=800,
            margin=dict(l=50, r=50, t=50, b=50)
        )
        return fig
    
    def plot_boxplots(self, data):
        """
        Create boxplots for numerical features, arranged in rows of 3.
        """
        numerical_columns = ['MEAN_RR','MEDIAN_RR','SDRR','RMSSD','SDSD','SDRR_RMSSD','HR','pNN25','pNN50','SD1','SD2','KURT','SKEW','MEAN_REL_RR','MEDIAN_REL_RR','SDRR_REL_RR','RMSSD_REL_RR','SDSD_REL_RR','SDRR_RMSSD_REL_RR','KURT_REL_RR','SKEW_REL_RR','VLF','VLF_PCT','LF','LF_PCT','LF_NU','HF','HF_PCT','HF_NU','TP','LF_HF','HF_LF','sampen','higuci']
        
        n_cols = 2  # Change from 3 to 2 per row
        n_rows = (len(numerical_columns) // n_cols) + (1 if len(numerical_columns) % n_cols != 0 else 0)
        
        fig = make_subplots(rows=n_rows, cols=n_cols, 
                            horizontal_spacing=0.03,  # Reduced spacing between columns
                            vertical_spacing=0.01)
        
        for idx, col in enumerate(numerical_columns):
            row = (idx // n_cols) + 1
            col_num = (idx % n_cols) + 1
            fig.add_trace(go.Box(y=data[col], name=col, boxmean=True), row=row, col=col_num)
        
        fig.update_layout(
            **self.layout,
            title='Boxplots of Numerical Features',
            title_x=0.3, 
            showlegend=False,
            width=700 * n_cols,
            height=800 * n_rows,
            margin=dict(t=50, b=50, l=50, r=50)
        )
        return fig