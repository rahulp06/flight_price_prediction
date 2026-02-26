import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Flight Price Predictor", layout="centered")

st.title("✈️ Flight Price Predictor")
st.write("Upload your dataset, train the models, and predict flight prices.")

# ── Session state ─────────────────────────────────────────────────────────────
if "models_trained" not in st.session_state:
    st.session_state.models_trained = False
if "results" not in st.session_state:
    st.session_state.results = {}
if "trained_models" not in st.session_state:
    st.session_state.trained_models = {}
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = []
if "label_encoders" not in st.session_state:
    st.session_state.label_encoders = {}
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(df):
    df = df.copy()
    df.dropna(inplace=True)

    # Date of Journey
    df['Date_of_Journey'] = pd.to_datetime(df['Date_of_Journey'], format="%d/%m/%Y")
    df['Day']   = df['Date_of_Journey'].dt.day
    df['Month'] = df['Date_of_Journey'].dt.month
    df['Year']  = df['Date_of_Journey'].dt.year
    df.drop('Date_of_Journey', axis=1, inplace=True)

    # Departure time
    df['Dep_hour'] = df['Dep_Time'].str.split(':').str[0].astype(int)
    df['Dep_min']  = df['Dep_Time'].str.split(':').str[1].astype(int)
    df.drop('Dep_Time', axis=1, inplace=True)

    # Arrival time
    df['Arrival_hour'] = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[0].astype(int)
    df['Arrival_min']  = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[1].astype(int)
    df.drop('Arrival_Time', axis=1, inplace=True)

    # Duration
    df['Duration_hour'] = df['Duration'].str.split(' ').str[0]
    df['Duration_min']  = df['Duration'].str.split(' ').str[1]
    df['Duration_hour'] = df['Duration_hour'].astype(str).str.extract(r'(\d+)', expand=False).fillna(0).astype(int)
    df['Duration_min']  = df['Duration_min'].astype(str).str.extract(r'(\d+)', expand=False).fillna(0).astype(int)
    df.drop('Duration', axis=1, inplace=True)

    # Drop Additional_Info
    df.drop('Additional_Info', axis=1, inplace=True, errors='ignore')

    # Total Stops
    df['Total_Stops'] = df['Total_Stops'].replace('non-stop', '0 stop')
    df['Total_Stops'] = df['Total_Stops'].str.split(' ').str[0].astype(int)

    # Route
    for i in range(1, 6):
        df[f'Route_{i}'] = df['Route'].str.split('→').str[i-1].str.strip().fillna('None')
    df.drop('Route', axis=1, inplace=True)

    # One-hot encode Airline
    df = pd.get_dummies(df, columns=['Airline'], drop_first=True)
    df = df.astype({c: 'int64' for c in df.select_dtypes(include=['bool']).columns})

    # Label encode remaining categorical columns
    label_encoders = {}
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    return df, label_encoders

# ── Sidebar: File Upload ───────────────────────────────────────────────────────
st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload Data_Train.xlsx", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.session_state.raw_df = df
    st.sidebar.success(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
else:
    st.session_state.raw_df = None
    st.session_state.models_trained = False

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🏋️ Train Models", "🔮 Predict Price"])

# ── Tab 1: Train ──────────────────────────────────────────────────────────────
with tab1:
    st.header("Train Models")

    if st.session_state.raw_df is None:
        st.info("Please upload the dataset from the sidebar to get started.")
    else:
        st.write(f"Dataset shape: **{st.session_state.raw_df.shape[0]} rows × {st.session_state.raw_df.shape[1]} columns**")

        if st.button("Train All Models"):
            with st.spinner("Preprocessing data..."):
                processed, label_encoders = preprocess(st.session_state.raw_df)
                st.session_state.label_encoders = label_encoders

            X = processed.drop('Price', axis=1)
            y = processed['Price']
            st.session_state.feature_cols = X.columns.tolist()

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            models = {
                "Linear Regression":       LinearRegression(),
                "Decision Tree":           DecisionTreeRegressor(),
                "KNN":                     KNeighborsRegressor(n_neighbors=3),
                "Random Forest":           RandomForestRegressor(n_estimators=100, random_state=42),
                "SVR":                     SVR(kernel='linear', C=10, gamma='scale'),
            }

            results = {}
            trained = {}
            progress = st.progress(0)

            for i, (name, model) in enumerate(models.items()):
                with st.spinner(f"Training {name}..."):
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    results[name] = {
                        "R² Score": round(r2_score(y_test, y_pred), 4),
                        "MAE (₹)":  round(mean_absolute_error(y_test, y_pred), 2),
                        "MSE":      round(mean_squared_error(y_test, y_pred), 2),
                    }
                    trained[name] = model
                progress.progress((i + 1) / len(models))

            st.session_state.results = results
            st.session_state.trained_models = trained
            st.session_state.models_trained = True
            st.success("All models trained successfully!")

        if st.session_state.models_trained:
            st.subheader("Model Results")

            results_df = pd.DataFrame(st.session_state.results).T.reset_index()
            results_df.columns = ["Model", "R² Score", "MAE (₹)", "MSE"]
            results_df = results_df.sort_values("R² Score", ascending=False).reset_index(drop=True)

            # Highlight best model
            best_model_name = results_df.iloc[0]["Model"]
            st.write(f"🏆 **Best model:** {best_model_name} (R² = {results_df.iloc[0]['R² Score']})")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

# ── Tab 2: Predict ────────────────────────────────────────────────────────────
with tab2:
    st.header("Predict Flight Price")

    if not st.session_state.models_trained:
        st.info("Please train the models first from the Train Models tab.")
    else:
        raw = st.session_state.raw_df

        best_name = max(
            st.session_state.results,
            key=lambda x: st.session_state.results[x]["R² Score"]
        )
        st.write(f"Using best model: **{best_name}**")
        st.divider()

        # Input fields
        col1, col2 = st.columns(2)

        with col1:
            airline = st.selectbox("Airline", sorted(raw['Airline'].dropna().unique()))
            source  = st.selectbox("Source City", sorted(raw['Source'].dropna().unique()))
            destination = st.selectbox("Destination", sorted(raw['Destination'].dropna().unique()))
            total_stops = st.selectbox("Total Stops", ['non-stop', '1 stop', '2 stops', '3 stops', '4 stops'])

        with col2:
            journey_day   = st.number_input("Journey Day",   min_value=1,  max_value=31, value=9)
            journey_month = st.number_input("Journey Month", min_value=1,  max_value=12, value=3)
            journey_year  = st.number_input("Journey Year",  min_value=2019, max_value=2030, value=2019)
            dep_hour  = st.number_input("Departure Hour", min_value=0, max_value=23, value=6)
            dep_min   = st.number_input("Departure Minute", min_value=0, max_value=59, value=0)

        col3, col4 = st.columns(2)
        with col3:
            arr_hour = st.number_input("Arrival Hour", min_value=0, max_value=23, value=9)
            arr_min  = st.number_input("Arrival Minute", min_value=0, max_value=59, value=0)
        with col4:
            dur_hour = st.number_input("Duration (hours)", min_value=0, max_value=48, value=2)
            dur_min  = st.number_input("Duration (minutes)", min_value=0, max_value=59, value=30)

        if st.button("Predict Price"):
            stops_int = 0 if total_stops == 'non-stop' else int(total_stops.split(' ')[0])

            input_dict = {
                'Source':        source,
                'Destination':   destination,
                'Total_Stops':   stops_int,
                'Route_1':       source,
                'Route_2':       destination,
                'Route_3':       'None',
                'Route_4':       'None',
                'Route_5':       'None',
                'Day':           journey_day,
                'Month':         journey_month,
                'Year':          journey_year,
                'Dep_hour':      dep_hour,
                'Dep_min':       dep_min,
                'Arrival_hour':  arr_hour,
                'Arrival_min':   arr_min,
                'Duration_hour': dur_hour,
                'Duration_min':  dur_min,
            }

            # Add one-hot airline columns
            processed_ref = st.session_state.feature_cols
            airline_cols = [c for c in processed_ref if c.startswith('Airline_')]
            for ac in airline_cols:
                input_dict[ac] = 1 if ac == f'Airline_{airline}' else 0

            input_df = pd.DataFrame([input_dict])

            # Label encode categorical columns
            for col in ['Source', 'Destination', 'Route_1', 'Route_2', 'Route_3', 'Route_4', 'Route_5']:
                le = st.session_state.label_encoders.get(col)
                if le:
                    val = input_df[col].iloc[0]
                    input_df[col] = le.transform([val])[0] if val in le.classes_ else 0

            input_df = input_df.reindex(columns=st.session_state.feature_cols, fill_value=0)

            model = st.session_state.trained_models[best_name]
            prediction = model.predict(input_df)[0]

            st.success(f"💰 Predicted Flight Price: **₹{int(prediction):,}**")