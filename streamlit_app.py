import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .header {
        color: #1f77b4;
        font-size: 2.5em;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.markdown("""
<div class="header">📊 Stock Price Prediction</div>
<p style="font-size: 1.2em; color: #555;">LSTM Neural Networks vs Support Vector Regression</p>
""", unsafe_allow_html=True)

st.divider()

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model parameters
    st.subheader("Data Parameters")
    lookback = st.slider("Lookback Period (days)", 10, 120, 60, help="Number of previous days to use for prediction")
    test_size = st.slider("Test Set Size (%)", 10, 40, 20, help="Percentage of data to use for testing")
    
    st.subheader("LSTM Parameters")
    lstm_layers = st.multiselect(
        "Hidden Layer Sizes",
        [50, 100, 150, 200],
        default=[100, 100, 50, 25],
        help="Number of neurons in each hidden layer"
    )
    lstm_epochs = st.slider("Number of Epochs", 50, 500, 100, step=50)
    
    st.subheader("SVR Parameters")
    svr_kernel = st.selectbox("SVR Kernel", ["rbf", "linear", "poly"], help="Kernel type for SVR")
    svr_c = st.slider("SVR C Parameter", 0.1, 500.0, 100.0, step=10.0, help="Regularization parameter")
    svr_epsilon = st.slider("SVR Epsilon", 0.001, 0.1, 0.01, step=0.001, help="Epsilon for SVR")
    
    st.subheader("Data Source")
    data_source = st.radio("Choose Data Source", ["Synthetic (Demo)", "Real Stock Data (Yahoo Finance)"])
    
    if data_source == "Real Stock Data (Yahoo Finance)":
        stock_ticker = st.text_input("Enter Stock Ticker", "AAPL", help="e.g., AAPL, MSFT, GOOGL, TSLA")
        years_back = st.slider("Years of Historical Data", 1, 5, 2)
    else:
        stock_ticker = "SYNTHETIC"
        years_back = None

# Function to generate synthetic data
@st.cache_data
def generate_synthetic_data(days=500):
    np.random.seed(42)
    t = np.arange(days)
    base_price = 150
    trend = t * 0.15
    seasonality = 25 * np.sin(2 * np.pi * t / 252)
    noise = np.random.normal(0, 4, days)
    prices = base_price + trend + seasonality + noise
    
    dates = pd.date_range(start='2022-01-01', periods=days)
    data = pd.DataFrame({'Close': prices}, index=dates)
    return data

# Function to download real stock data
@st.cache_data
def download_stock_data(ticker, years):
    try:
        import yfinance as yf
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365*years)
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            st.error(f"Could not download data for {ticker}. Using synthetic data instead.")
            return generate_synthetic_data()
        return data[['Close']]
    except ImportError:
        st.warning("yfinance not installed. Using synthetic data instead.")
        return generate_synthetic_data()
    except Exception as e:
        st.error(f"Error downloading data: {e}. Using synthetic data instead.")
        return generate_synthetic_data()

# Function to prepare data
@st.cache_data
def prepare_data(data, lookback):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1, 1))
    
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    
    split_idx = int(len(X) * (1 - test_size/100))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    return X_train, X_test, y_train, y_test, scaler, scaled_data

# Function to train LSTM
@st.cache_data
def train_lstm(X_train, y_train, X_test, y_test, lookback, epochs, layers):
    scaler_nn = MinMaxScaler()
    X_train_scaled = scaler_nn.fit_transform(X_train)
    X_test_scaled = scaler_nn.transform(X_test)
    
    lstm_model = MLPRegressor(
        hidden_layer_sizes=tuple(layers),
        activation='relu',
        solver='adam',
        max_iter=epochs,
        batch_size=32,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=0
    )
    
    lstm_model.fit(X_train_scaled, y_train)
    lstm_predictions = lstm_model.predict(X_test_scaled)
    
    return lstm_model, lstm_predictions, scaler_nn

# Function to train SVR
@st.cache_data
def train_svr(X_train, y_train, X_test, kernel, c, epsilon):
    svr_model = SVR(kernel=kernel, C=c, epsilon=epsilon, gamma='scale')
    svr_model.fit(X_train, y_train)
    svr_predictions = svr_model.predict(X_test)
    
    return svr_model, svr_predictions

# Function to calculate metrics
def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    direction_accuracy = np.mean(np.sign(y_true[1:] - y_true[:-1]) == 
                                 np.sign(y_pred[1:] - y_pred[:-1])) * 100
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape,
        'Direction Accuracy': direction_accuracy
    }

# Main execution
try:
    # Load data
    with st.spinner("Loading data..."):
        if data_source == "Real Stock Data (Yahoo Finance)":
            data = download_stock_data(stock_ticker, years_back)
            data_title = f"{stock_ticker} Stock Data"
        else:
            data = generate_synthetic_data()
            data_title = "Synthetic Stock Data"
    
    # Display data info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Data Points", len(data))
    with col2:
        st.metric("Min Price", f"${data['Close'].min():.2f}")
    with col3:
        st.metric("Max Price", f"${data['Close'].max():.2f}")
    with col4:
        st.metric("Avg Price", f"${data['Close'].mean():.2f}")
    
    st.divider()
    
    # Prepare data
    with st.spinner("Preparing data..."):
        X_train, X_test, y_train, y_test, scaler, scaled_data = prepare_data(data, lookback)
    
    # Train models
    with st.spinner("Training LSTM model..."):
        lstm_model, lstm_predictions, scaler_nn = train_lstm(X_train, y_train, X_test, y_test, lookback, lstm_epochs, lstm_layers)
        y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1))
        lstm_pred_original = scaler.inverse_transform(lstm_predictions.reshape(-1, 1))
        lstm_metrics = calculate_metrics(y_test_original, lstm_pred_original)
    
    with st.spinner("Training SVR model..."):
        svr_model, svr_predictions = train_svr(X_train, y_train, X_test, svr_kernel, svr_c, svr_epsilon)
        svr_pred_original = scaler.inverse_transform(svr_predictions.reshape(-1, 1))
        svr_metrics = calculate_metrics(y_test_original, svr_pred_original)
    
    # Display results tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Predictions", "📈 Metrics", "🎯 Comparison", "📉 Analysis"])
    
    with tab1:
        st.subheader("Price Predictions")
        
        test_dates = data.index[-len(X_test):]
        
        # Create interactive plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=test_dates, y=y_test_original.flatten(),
            mode='lines',
            name='Actual Price',
            line=dict(color='black', width=3)
        ))
        
        fig.add_trace(go.Scatter(
            x=test_dates, y=lstm_pred_original.flatten(),
            mode='lines',
            name='LSTM-like NN',
            line=dict(color='#1f77b4', width=2),
            opacity=0.8
        ))
        
        fig.add_trace(go.Scatter(
            x=test_dates, y=svr_pred_original.flatten(),
            mode='lines',
            name='SVR',
            line=dict(color='#ff7f0e', width=2),
            opacity=0.8
        ))
        
        fig.update_layout(
            title='Stock Price Predictions - All Models',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Individual model plots
        col1, col2 = st.columns(2)
        
        with col1:
            fig_lstm = go.Figure()
            fig_lstm.add_trace(go.Scatter(
                x=test_dates, y=y_test_original.flatten(),
                mode='lines', name='Actual', line=dict(color='black', width=3)
            ))
            fig_lstm.add_trace(go.Scatter(
                x=test_dates, y=lstm_pred_original.flatten(),
                mode='lines', name='LSTM-like NN', line=dict(color='#1f77b4', width=2)
            ))
            fig_lstm.add_trace(go.Scatter(
                x=test_dates, y=lstm_pred_original.flatten(),
                fill='tonexty', fillcolor='rgba(31, 119, 180, 0.2)', name='Error Band'
            ))
            fig_lstm.update_layout(
                title='LSTM-like Neural Network',
                xaxis_title='Date',
                yaxis_title='Price ($)',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_lstm, use_container_width=True)
        
        with col2:
            fig_svr = go.Figure()
            fig_svr.add_trace(go.Scatter(
                x=test_dates, y=y_test_original.flatten(),
                mode='lines', name='Actual', line=dict(color='black', width=3)
            ))
            fig_svr.add_trace(go.Scatter(
                x=test_dates, y=svr_pred_original.flatten(),
                mode='lines', name='SVR', line=dict(color='#ff7f0e', width=2)
            ))
            fig_svr.add_trace(go.Scatter(
                x=test_dates, y=svr_pred_original.flatten(),
                fill='tonexty', fillcolor='rgba(255, 127, 14, 0.2)', name='Error Band'
            ))
            fig_svr.update_layout(
                title='Support Vector Regression',
                xaxis_title='Date',
                yaxis_title='Price ($)',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_svr, use_container_width=True)
    
    with tab2:
        st.subheader("Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("LSTM-like Neural Network")
            metric_cols = st.columns(2)
            with metric_cols[0]:
                st.metric("RMSE", f"${lstm_metrics['RMSE']:.4f}")
                st.metric("MAE", f"${lstm_metrics['MAE']:.4f}")
            with metric_cols[1]:
                st.metric("R² Score", f"{lstm_metrics['R²']:.4f}")
                st.metric("MAPE", f"{lstm_metrics['MAPE']:.2f}%")
            st.metric("Direction Accuracy", f"{lstm_metrics['Direction Accuracy']:.2f}%")
        
        with col2:
            st.subheader("Support Vector Regression")
            metric_cols = st.columns(2)
            with metric_cols[0]:
                st.metric("RMSE", f"${svr_metrics['RMSE']:.4f}")
                st.metric("MAE", f"${svr_metrics['MAE']:.4f}")
            with metric_cols[1]:
                st.metric("R² Score", f"{svr_metrics['R²']:.4f}")
                st.metric("MAPE", f"{svr_metrics['MAPE']:.2f}%")
            st.metric("Direction Accuracy", f"{svr_metrics['Direction Accuracy']:.2f}%")
        
        # Metrics comparison table
        st.subheader("Detailed Metrics Table")
        metrics_df = pd.DataFrame({
            'LSTM-like NN': lstm_metrics,
            'SVR': svr_metrics
        })
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
    
    with tab3:
        st.subheader("Model Comparison")
        
        # Determine winner
        if lstm_metrics['RMSE'] < svr_metrics['RMSE']:
            winner = "LSTM-like Neural Network"
            improvement = ((svr_metrics['RMSE'] - lstm_metrics['RMSE']) / svr_metrics['RMSE']) * 100
        else:
            winner = "Support Vector Regression"
            improvement = ((lstm_metrics['RMSE'] - svr_metrics['RMSE']) / lstm_metrics['RMSE']) * 100
        
        st.success(f"🏆 Best Model: {winner} ({improvement:.2f}% better RMSE)")
        
        st.divider()
        
        # Comparison charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Error metrics comparison
            metrics_to_compare = ['RMSE', 'MAE', 'MAPE']
            lstm_vals = [lstm_metrics[m] for m in metrics_to_compare]
            svr_vals = [svr_metrics[m] for m in metrics_to_compare]
            
            fig_error = go.Figure(data=[
                go.Bar(name='LSTM-like NN', x=metrics_to_compare, y=lstm_vals, marker_color='#1f77b4'),
                go.Bar(name='SVR', x=metrics_to_compare, y=svr_vals, marker_color='#ff7f0e')
            ])
            fig_error.update_layout(
                title='Error Metrics Comparison',
                barmode='group',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_error, use_container_width=True)
        
        with col2:
            # Accuracy metrics comparison
            acc_metrics = ['R²', 'Direction Accuracy']
            lstm_acc = [lstm_metrics['R²'], lstm_metrics['Direction Accuracy']]
            svr_acc = [svr_metrics['R²'], svr_metrics['Direction Accuracy']]
            
            fig_acc = go.Figure(data=[
                go.Bar(name='LSTM-like NN', x=acc_metrics, y=lstm_acc, marker_color='#1f77b4'),
                go.Bar(name='SVR', x=acc_metrics, y=svr_acc, marker_color='#ff7f0e')
            ])
            fig_acc.update_layout(
                title='Accuracy Metrics Comparison',
                barmode='group',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_acc, use_container_width=True)
    
    with tab4:
        st.subheader("Error Analysis")
        
        lstm_residuals = y_test_original - lstm_pred_original
        svr_residuals = y_test_original - svr_pred_original
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_lstm_res = go.Figure()
            fig_lstm_res.add_trace(go.Scatter(
                x=test_dates, y=lstm_residuals.flatten(),
                mode='lines', name='LSTM Residuals',
                line=dict(color='#1f77b4', width=2)
            ))
            fig_lstm_res.add_hline(y=0, line_dash="dash", line_color="red")
            fig_lstm_res.update_layout(
                title='LSTM-like NN Residuals',
                xaxis_title='Date',
                yaxis_title='Residual ($)',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_lstm_res, use_container_width=True)
        
        with col2:
            fig_svr_res = go.Figure()
            fig_svr_res.add_trace(go.Scatter(
                x=test_dates, y=svr_residuals.flatten(),
                mode='lines', name='SVR Residuals',
                line=dict(color='#ff7f0e', width=2)
            ))
            fig_svr_res.add_hline(y=0, line_dash="dash", line_color="red")
            fig_svr_res.update_layout(
                title='SVR Residuals',
                xaxis_title='Date',
                yaxis_title='Residual ($)',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_svr_res, use_container_width=True)
        
        # Residual statistics
        st.subheader("Residual Statistics")
        residuals_df = pd.DataFrame({
            'Metric': ['Mean', 'Std Dev', 'Min', 'Max', 'Median'],
            'LSTM Residuals': [
                lstm_residuals.mean(),
                lstm_residuals.std(),
                lstm_residuals.min(),
                lstm_residuals.max(),
                np.median(lstm_residuals)
            ],
            'SVR Residuals': [
                svr_residuals.mean(),
                svr_residuals.std(),
                svr_residuals.min(),
                svr_residuals.max(),
                np.median(svr_residuals)
            ]
        })
        st.dataframe(residuals_df.style.format("{:.4f}"), use_container_width=True)

except Exception as e:
    st.error(f"An error occurred: {str(e)}")
    st.info("Please check your configuration and try again.")

# Footer
st.divider()
st.markdown("""
    <div style="text-align: center; color: #888; font-size: 0.9em;">
    <p>Stock Price Prediction using LSTM Neural Networks & Support Vector Regression</p>
    <p>⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only. Stock predictions involve significant risk. Always consult financial advisors before making investment decisions.</p>
    </div>
""", unsafe_allow_html=True)
