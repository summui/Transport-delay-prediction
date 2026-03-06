import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Transport Delay Predictor",
    page_icon="🚌",
    layout="wide"
)

# ── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f172a; }
    .stApp { background-color: #0f172a; color: #e2e8f0; }
    .metric-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #334155;
    }
    .delay-low    { color: #4ade80; font-size: 3rem; font-weight: bold; }
    .delay-medium { color: #fb923c; font-size: 3rem; font-weight: bold; }
    .delay-high   { color: #f87171; font-size: 3rem; font-weight: bold; }
    .section-title { color: #38bdf8; font-size: 1.1rem; font-weight: 600; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Train model on app load (cached) ───────────────────────────
@st.cache_resource
def train_model():
    np.random.seed(42)
    N = 15_000
    dates = pd.date_range('2023-01-01', periods=N, freq='1h')
    df = pd.DataFrame({'scheduled_datetime': dates})
    df['hour']        = df['scheduled_datetime'].dt.hour
    df['day_of_week'] = df['scheduled_datetime'].dt.dayofweek
    df['month']       = df['scheduled_datetime'].dt.month
    df['is_weekend']  = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_rush_hour']= df['hour'].isin([7, 8, 9, 16, 17, 18]).astype(int)
    df['route_id']    = np.random.choice(['R1','R2','R3','R4','R5'], N, p=[0.3,0.25,0.2,0.15,0.1])
    df['stop_sequence'] = np.random.randint(1, 20, N)
    df['vehicle_type']  = np.random.choice(['bus','tram','subway'], N, p=[0.5,0.3,0.2])
    season_temp = {1:-3,2:-1,3:6,4:13,5:18,6:23,7:25,8:24,9:18,10:12,11:5,12:-1}
    df['temperature']      = df['month'].map(season_temp) + np.random.normal(0, 4, N)
    df['precipitation_mm'] = np.random.exponential(1.5, N).clip(0, 80)
    df['wind_speed_kmh']   = np.abs(np.random.normal(18, 10, N))
    df['visibility_km']    = (10 - df['precipitation_mm'] * 0.1).clip(1, 10) + np.random.normal(0, 1, N)
    df['weather_condition']= pd.cut(df['precipitation_mm'], bins=[-1,0.1,5,20,80],
                                     labels=['clear','light_rain','heavy_rain','storm'])
    df['is_snow']           = ((df['temperature'] < 2) & (df['precipitation_mm'] > 1)).astype(int)
    df['major_event']       = np.random.choice([0,1], N, p=[0.92,0.08])
    df['event_size']        = df['major_event'] * np.random.randint(500, 50000, N)
    df['construction_nearby'] = np.random.choice([0,1], N, p=[0.85,0.15])
    df['road_incident']     = np.random.choice([0,1], N, p=[0.93,0.07])

    delay = (2.0 + df['is_rush_hour']*4.5 + df['is_weekend']*(-1.2)
             + df['precipitation_mm']*0.25 + df['wind_speed_kmh']*0.08
             + (df['temperature']<0)*3.5 + df['is_snow']*6.0
             + (10-df['visibility_km'])*0.4 + df['major_event']*7.0
             + df['event_size']/8000 + df['construction_nearby']*4.0
             + df['road_incident']*9.0 + df['stop_sequence']*0.15
             + np.random.normal(0,3,N)).clip(0,60)
    df['delay_minutes'] = np.round(delay, 1)

    # Feature engineering
    df['hour_sin']  = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos']  = np.cos(2*np.pi*df['hour']/24)
    df['dow_sin']   = np.sin(2*np.pi*df['day_of_week']/7)
    df['dow_cos']   = np.cos(2*np.pi*df['day_of_week']/7)
    df['month_sin'] = np.sin(2*np.pi*df['month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['month']/12)
    df['weather_risk'] = (df['precipitation_mm']*0.4 + df['wind_speed_kmh']*0.2
                          + (10-df['visibility_km'])*0.3 + df['is_snow']*5.0
                          + (df['temperature']<0).astype(int)*3.0)
    df['event_pressure'] = (df['major_event']*7 + df['event_size']/5000
                            + df['construction_nearby']*4 + df['road_incident']*9)
    df['rain_x_rush']  = df['precipitation_mm'] * df['is_rush_hour']
    df['snow_x_cold']  = df['is_snow'] * (df['temperature']<0).astype(int)
    df['event_x_rush'] = df['major_event'] * df['is_rush_hour']

    le_route   = LabelEncoder()
    le_vehicle = LabelEncoder()
    le_weather = LabelEncoder()
    df['route_enc']   = le_route.fit_transform(df['route_id'])
    df['vehicle_enc'] = le_vehicle.fit_transform(df['vehicle_type'])
    df['weather_enc'] = le_weather.fit_transform(df['weather_condition'].astype(str))

    FEATURES = [
        'hour_sin','hour_cos','dow_sin','dow_cos','month_sin','month_cos',
        'is_weekend','is_rush_hour',
        'temperature','precipitation_mm','wind_speed_kmh','visibility_km',
        'is_snow','weather_enc','weather_risk',
        'major_event','event_size','construction_nearby','road_incident','event_pressure',
        'rain_x_rush','snow_x_cold','event_x_rush',
        'route_enc','vehicle_enc','stop_sequence',
    ]

    X = df[FEATURES]
    y = df['delay_minutes']
    model = RandomForestRegressor(n_estimators=150, max_depth=10,
                                   min_samples_leaf=5, n_jobs=-1, random_state=42)
    model.fit(X, y)
    return model, le_route, le_vehicle, le_weather, FEATURES


def make_prediction(model, le_route, le_vehicle, le_weather, FEATURES, inputs):
    hour        = inputs['hour']
    dow         = inputs['dow']
    month       = inputs['month']
    is_weekend  = int(dow in [5, 6])
    is_rush     = int(hour in [7, 8, 9, 16, 17, 18])
    precip      = inputs['precipitation_mm']
    temp        = inputs['temperature']
    wind        = inputs['wind_speed_kmh']
    vis         = inputs['visibility_km']
    is_snow     = int(temp < 2 and precip > 1)
    major_event = inputs['major_event']
    event_size  = inputs['event_size']
    construction= inputs['construction_nearby']
    incident    = inputs['road_incident']

    if precip <= 0.1:   wc = 'clear'
    elif precip <= 5:   wc = 'light_rain'
    elif precip <= 20:  wc = 'heavy_rain'
    else:               wc = 'storm'

    try:
        weather_enc = le_weather.transform([wc])[0]
    except:
        weather_enc = 0

    try:
        route_enc = le_route.transform([inputs['route_id']])[0]
    except:
        route_enc = 0

    try:
        vehicle_enc = le_vehicle.transform([inputs['vehicle_type']])[0]
    except:
        vehicle_enc = 0

    weather_risk   = precip*0.4 + wind*0.2 + (10-vis)*0.3 + is_snow*5.0 + (temp<0)*3.0
    event_pressure = major_event*7 + event_size/5000 + construction*4 + incident*9
    rain_x_rush    = precip * is_rush
    snow_x_cold    = is_snow * int(temp < 0)
    event_x_rush   = major_event * is_rush

    row = pd.DataFrame([{
        'hour_sin': np.sin(2*np.pi*hour/24),
        'hour_cos': np.cos(2*np.pi*hour/24),
        'dow_sin':  np.sin(2*np.pi*dow/7),
        'dow_cos':  np.cos(2*np.pi*dow/7),
        'month_sin':np.sin(2*np.pi*month/12),
        'month_cos':np.cos(2*np.pi*month/12),
        'is_weekend': is_weekend,
        'is_rush_hour': is_rush,
        'temperature': temp,
        'precipitation_mm': precip,
        'wind_speed_kmh': wind,
        'visibility_km': vis,
        'is_snow': is_snow,
        'weather_enc': weather_enc,
        'weather_risk': weather_risk,
        'major_event': major_event,
        'event_size': event_size,
        'construction_nearby': construction,
        'road_incident': incident,
        'event_pressure': event_pressure,
        'rain_x_rush': rain_x_rush,
        'snow_x_cold': snow_x_cold,
        'event_x_rush': event_x_rush,
        'route_enc': route_enc,
        'vehicle_enc': vehicle_enc,
        'stop_sequence': inputs['stop_sequence'],
    }])
    pred = model.predict(row[FEATURES])[0]
    return round(float(np.clip(pred, 0, 60)), 1)


# ── Load model ─────────────────────────────────────────────────
with st.spinner("🚌 Loading model..."):
    model, le_route, le_vehicle, le_weather, FEATURES = train_model()

# ── Header ─────────────────────────────────────────────────────
st.title("🚌 Public Transport Delay Predictor")
st.markdown("Predict how late your bus, tram, or subway will be based on current conditions.")
st.divider()

# ── Layout: inputs left, result right ──────────────────────────
left, right = st.columns([1.2, 1], gap="large")

with left:
    st.markdown('<div class="section-title">🕐 Time & Route</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        hour = st.slider("Hour of day", 0, 23, 8)
        month = st.selectbox("Month", list(range(1, 13)),
                              format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun',
                                                      'Jul','Aug','Sep','Oct','Nov','Dec'][x-1])
    with c2:
        dow = st.selectbox("Day of week", list(range(7)),
                            format_func=lambda x: ['Monday','Tuesday','Wednesday',
                                                    'Thursday','Friday','Saturday','Sunday'][x])
        route = st.selectbox("Route", ['R1','R2','R3','R4','R5'])

    c3, c4 = st.columns(2)
    with c3:
        vehicle = st.selectbox("Vehicle type", ['bus','tram','subway'])
    with c4:
        stop_seq = st.slider("Stop number", 1, 20, 5)

    st.divider()
    st.markdown('<div class="section-title">🌤️ Weather Conditions</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5:
        temp = st.slider("Temperature (°C)", -20, 40, 15)
        wind = st.slider("Wind speed (km/h)", 0, 80, 18)
    with c6:
        precip = st.slider("Precipitation (mm)", 0.0, 80.0, 0.0, step=0.5)
        vis = st.slider("Visibility (km)", 1.0, 10.0, 9.0, step=0.5)

    st.divider()
    st.markdown('<div class="section-title">🎪 City Events & Disruptions</div>', unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7:
        major_event = st.toggle("Major city event", value=False)
        construction = st.toggle("Construction nearby", value=False)
    with c8:
        event_size = st.slider("Event attendance", 0, 50000, 0, step=500,
                                disabled=not major_event)
        road_incident = st.toggle("Road incident", value=False)

# ── Prediction ─────────────────────────────────────────────────
inputs = {
    'hour': hour, 'dow': dow, 'month': month,
    'route_id': route, 'vehicle_type': vehicle, 'stop_sequence': stop_seq,
    'temperature': temp, 'precipitation_mm': precip,
    'wind_speed_kmh': wind, 'visibility_km': vis,
    'major_event': int(major_event), 'event_size': event_size if major_event else 0,
    'construction_nearby': int(construction), 'road_incident': int(road_incident),
}

predicted_delay = make_prediction(model, le_route, le_vehicle, le_weather, FEATURES, inputs)

with right:
    st.markdown("### 📊 Prediction Result")

    if predicted_delay < 5:
        level = "🟢 On Time"
        css_class = "delay-low"
        msg = "Conditions look great — minimal delay expected."
    elif predicted_delay < 12:
        level = "🟡 Minor Delay"
        css_class = "delay-medium"
        msg = "Some delay expected. Allow a little extra time."
    else:
        level = "🔴 Significant Delay"
        css_class = "delay-high"
        msg = "Significant delay likely. Consider leaving early."

    st.markdown(f"""
    <div class="metric-card">
        <div style="color:#94a3b8; font-size:1rem; margin-bottom:8px">Predicted Delay</div>
        <div class="{css_class}">{predicted_delay} min</div>
        <div style="font-size:1.3rem; margin-top:8px">{level}</div>
        <div style="color:#94a3b8; margin-top:8px; font-size:0.9rem">{msg}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔍 What's driving this prediction?")

    factors = []
    if hour in [7,8,9,16,17,18]:
        factors.append(("🚦 Rush hour", "+4.5 min", "#fb923c"))
    if precip > 5:
        factors.append(("🌧️ Heavy rain", f"+{precip*0.25:.1f} min", "#38bdf8"))
    if temp < 0:
        factors.append(("🥶 Freezing temp", "+3.5 min", "#a78bfa"))
    if int(temp < 2 and precip > 1):
        factors.append(("❄️ Snow conditions", "+6.0 min", "#e2e8f0"))
    if major_event:
        factors.append(("🎪 City event", "+7.0 min", "#f472b6"))
    if road_incident:
        factors.append(("⚠️ Road incident", "+9.0 min", "#f87171"))
    if construction:
        factors.append(("🚧 Construction", "+4.0 min", "#fb923c"))

    if factors:
        for label, impact, color in factors:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; padding:8px 12px;
                        background:#1e293b; border-radius:8px; margin-bottom:6px;
                        border-left:3px solid {color}">
                <span>{label}</span>
                <span style="color:{color}; font-weight:bold">{impact}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="padding:12px; background:#1e293b; border-radius:8px; color:#4ade80">
            ✅ No major delay factors detected
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📈 Condition Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Temperature", f"{temp}°C", delta=None)
    m2.metric("Precipitation", f"{precip}mm", delta=None)
    m3.metric("Visibility", f"{vis}km", delta=None)
