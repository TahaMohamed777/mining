import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Stroke Risk Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #141428 50%, #0f0c29 100%);
}

[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}

.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, rgba(255,100,100,0.12), rgba(120,80,255,0.12));
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 2rem;
}
.hero-header h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 3rem;
    background: linear-gradient(90deg, #ff6b6b, #c084fc, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -1px;
}
.hero-header p {
    color: rgba(255,255,255,0.55);
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 300;
}

.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-4px); }
.metric-val {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ff6b6b, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
}
.metric-label {
    color: rgba(255,255,255,0.5);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.4rem;
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: white;
    padding: 0.6rem 0 0.4rem;
    border-bottom: 2px solid rgba(192,132,252,0.4);
    margin-bottom: 1rem;
}

.fact-card {
    background: linear-gradient(135deg, rgba(255,107,107,0.15), rgba(192,132,252,0.15));
    border: 1px solid rgba(192,132,252,0.25);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
}
.fact-emoji { font-size: 1.8rem; }
.fact-text {
    color: rgba(255,255,255,0.85);
    font-size: 0.9rem;
    margin-top: 0.3rem;
    line-height: 1.5;
}
.fact-highlight {
    color: #c084fc;
    font-weight: 600;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
    margin: 2rem 0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: rgba(255,255,255,0.5);
    font-family: 'DM Sans', sans-serif;
}
.stTabs [aria-selected="true"] {
    background: rgba(192,132,252,0.2) !important;
    color: white !important;
}

.risk-high {
    background: linear-gradient(135deg, rgba(255,107,107,0.2), rgba(192,132,252,0.2));
    border: 2px solid #ff6b6b;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}
.risk-low {
    background: linear-gradient(135deg, rgba(96,165,250,0.2), rgba(45,212,191,0.2));
    border: 2px solid #60a5fa;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}
.risk-med {
    background: linear-gradient(135deg, rgba(251,191,36,0.2), rgba(244,114,182,0.2));
    border: 2px solid #fbbf24;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}

/* Responsive KPI */
@media (max-width: 768px) {
    .metric-val { font-size: 1.5rem !important; }
    .metric-label { font-size: 0.65rem !important; }
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────
STROKE_COLOR   = "#ff6b6b"
NO_STROKE_COLOR = "#60a5fa"
ACCENT_PURPLE  = "#c084fc"
ACCENT_TEAL    = "#2dd4bf"
ACCENT_YELLOW  = "#fbbf24"

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(family="DM Sans", color="rgba(255,255,255,0.75)"),
    title_font=dict(family="Syne", size=15, color="white"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    margin=dict(t=50, b=40, l=40, r=20),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.1)"),
)

PALETTE_RICH = [
    "#ff6b6b","#c084fc","#60a5fa","#2dd4bf",
    "#fbbf24","#f472b6","#4ade80","#fb923c"
]

def apply_theme(fig, title=None):
    fig.update_layout(**PLOTLY_THEME)
    if title:
        fig.update_layout(title_text=title)
    return fig

# ─────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data.csv")
    df[['systolic','diastolic']] = df['Blood Pressure Levels'].str.split('/', expand=True).astype(int)
    df['HDL'] = df['Cholesterol Levels'].str.extract(r'HDL: (\d+)').astype(int)
    df['LDL'] = df['Cholesterol Levels'].str.extract(r'LDL: (\d+)').astype(int)
    df.drop(columns=['Blood Pressure Levels','Cholesterol Levels','Symptoms'], inplace=True)
    df['pulse_pressure'] = df['systolic'] - df['diastolic']
    df['ldl_hdl_ratio']  = df['LDL'] / (df['HDL'] + 1)
    df['risk_score']     = (df['Hypertension'] + df['Heart Disease']
                            + df['Stroke History'] + df['high_risk'])
    df['Stroke Flag'] = (df['Diagnosis'] == 'Stroke').astype(int)
    # Derive glucose_risk if not present
    if 'glucose_risk' not in df.columns:
        df['glucose_risk'] = pd.cut(df['Average Glucose Level'], 
                                      bins=[0, 100, 126, 300], 
                                      labels=['Normal', 'Prediabetes', 'Diabetes'])
    return df

df = load_data()

# ─────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────
@st.cache_resource
def train_stroke_model():
    """Train Random Forest stroke prediction model"""
    X = df.drop(['Diagnosis', 'Stroke Flag'], axis=1).copy()
    y = df['Stroke Flag'].copy()

    categorical_cols = X.select_dtypes(include='object').columns
    le_dict = {}
    X_encoded = X.copy()
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        le_dict[col] = le

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_scaled, y)

    # Calculate model performance
    y_proba = model.predict_proba(X_scaled)[:, 1]
    auc = roc_auc_score(y, y_proba)

    return model, scaler, X_encoded.columns, le_dict, auc

model, scaler, feature_names, label_encoders, model_auc = train_stroke_model()

# ─────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    gender_sel = st.multiselect("Gender", df['Gender'].unique(), default=list(df['Gender'].unique()))
    age_sel    = st.multiselect("Age Group", df['age_group'].unique(), default=list(df['age_group'].unique()))
    bmi_sel    = st.multiselect("BMI Category", df['bmi_category'].unique(), default=list(df['bmi_category'].unique()))
    diag_sel   = st.multiselect("Diagnosis", df['Diagnosis'].unique(), default=list(df['Diagnosis'].unique()))

    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown(f"""
    <div style='color:rgba(255,255,255,0.5);font-size:0.82rem;line-height:1.7'>
    Dataset: {len(df):,} patients<br>
    Features: {len(feature_names)} clinical variables<br>
    Task: Stroke prediction<br>
    <b>Model AUC: {model_auc:.3f}</b>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# CACHED FILTERED DATA
# ─────────────────────────────────────────
@st.cache_data
def get_filtered_df(df, gender_sel, age_sel, bmi_sel, diag_sel):
    return df[
        df['Gender'].isin(gender_sel) &
        df['age_group'].isin(age_sel) &
        df['bmi_category'].isin(bmi_sel) &
        df['Diagnosis'].isin(diag_sel)
    ].copy()

filt = get_filtered_df(df, gender_sel, age_sel, bmi_sel, diag_sel)

# Handle empty filters
if len(filt) == 0:
    st.warning("⚠️ No data matches your filters. Please adjust your selection.")
    st.stop()

# ─────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <h1>🧠 Stroke Risk Dashboard</h1>
  <p>Exploratory Data Analysis · 15,000 Patients · Clinical Feature Deep-Dive</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# KPI STRIP
# ─────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
kpis = [
    (f"{len(filt):,}", "Total Patients"),
    (f"{filt['Stroke Flag'].mean()*100:.1f}%", "Stroke Rate"),
    (f"{filt['Age'].mean():.1f}", "Avg Age (yrs)"),
    (f"{filt['Average Glucose Level'].mean():.1f}", "Avg Glucose"),
    (f"{filt['Body Mass Index (BMI)'].mean():.1f}", "Avg BMI"),
    (f"{filt['Stress Levels'].mean():.1f}", "Avg Stress /10"),
]
for col, (val, lbl) in zip([k1,k2,k3,k4,k5,k6], kpis):
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{val}</div>
          <div class="metric-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "🧬 Demographics",
    "💊 Clinical Stats",
    "🔗 Correlations",
    "💡 Fun Facts",
    "🔮 Prediction"
])

# ══════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Diagnosis Distribution</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])

    with c1:
        diag_counts = filt['Diagnosis'].value_counts().reset_index()
        fig = px.pie(diag_counts, values='count', names='Diagnosis',
                     hole=0.55, color='Diagnosis',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_traces(textposition='outside', textinfo='percent+label',
                          marker=dict(line=dict(color='#0f0c29', width=3)))
        apply_theme(fig, "Stroke vs No Stroke")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        age_diag = filt.groupby(['age_group','Diagnosis']).size().reset_index(name='count')
        order = ['Child','Young','Adult','Mid-age','Senior']
        fig = px.bar(age_diag, x='age_group', y='count', color='Diagnosis',
                     barmode='group', category_orders={'age_group': order},
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_title="Age Group", yaxis_title="Count", showlegend=True)
        apply_theme(fig, "Stroke by Age Group")
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        fig = px.histogram(filt, x='risk_score', color='Diagnosis', barmode='overlay',
                           nbins=5, opacity=0.8,
                           color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_title="Risk Score (0–4)", yaxis_title="Count")
        apply_theme(fig, "Cumulative Risk Score Distribution")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Lifestyle Factors</div>', unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)

    with c4:
        smk = filt.groupby(['Smoking Status','Diagnosis']).size().reset_index(name='count')
        fig = px.bar(smk, x='Smoking Status', y='count', color='Diagnosis',
                     barmode='stack', color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_tickangle=-20)
        apply_theme(fig, "Smoking Status")
        st.plotly_chart(fig, use_container_width=True)

    with c5:
        alc = filt['Alcohol Intake'].value_counts().reset_index()
        fig = px.pie(alc, values='count', names='Alcohol Intake',
                     hole=0.4, color_discrete_sequence=PALETTE_RICH)
        fig.update_traces(textposition='outside', textinfo='percent+label',
                          marker=dict(line=dict(color='#0f0c29', width=2)))
        apply_theme(fig, "Alcohol Intake")
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        phys = filt['Physical Activity'].value_counts().reset_index()
        fig = px.bar(phys, x='Physical Activity', y='count',
                     color='Physical Activity',
                     color_discrete_sequence=[STROKE_COLOR, ACCENT_PURPLE, NO_STROKE_COLOR])
        apply_theme(fig, "Physical Activity Level")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════
# TAB 2 — DEMOGRAPHICS
# ══════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Age & Gender Breakdown</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(filt, x='Age', color='Diagnosis', nbins=30,
                           opacity=0.75, barmode='overlay',
                           color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_title="Age", yaxis_title="Count")
        apply_theme(fig, "Age Distribution by Diagnosis")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        gender_diag = filt.groupby(['Gender','Diagnosis']).size().reset_index(name='count')
        fig = px.bar(gender_diag, x='Gender', y='count', color='Diagnosis',
                     barmode='group',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        apply_theme(fig, "Gender vs Diagnosis")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        marital = filt.groupby(['Marital Status','Diagnosis']).size().reset_index(name='count')
        fig = px.bar(marital, x='Marital Status', y='count', color='Diagnosis',
                     barmode='group',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        apply_theme(fig, "Marital Status vs Diagnosis")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        work = filt['Work Type'].value_counts().reset_index()
        fig = px.pie(work, values='count', names='Work Type',
                     hole=0.4, color_discrete_sequence=PALETTE_RICH)
        fig.update_traces(textposition='outside', textinfo='percent+label',
                          marker=dict(line=dict(color='#0f0c29', width=2)))
        apply_theme(fig, "Work Type Distribution")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Residence & Diet</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)

    with c5:
        res_diag = filt.groupby(['Residence Type','Diagnosis']).size().reset_index(name='count')
        fig = px.bar(res_diag, x='Residence Type', y='count', color='Diagnosis',
                     barmode='group',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        apply_theme(fig, "Urban vs Rural — Stroke Comparison")
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        diet = filt['Dietary Habits'].value_counts().reset_index()
        fig = px.bar(diet, x='Dietary Habits', y='count', color='Dietary Habits',
                     color_discrete_sequence=PALETTE_RICH)
        fig.update_layout(xaxis_tickangle=-30, showlegend=False)
        apply_theme(fig, "Dietary Habits Breakdown")
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════
# TAB 3 — CLINICAL STATS
# ══════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Key Clinical Distributions</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        fig = px.box(filt, x='Diagnosis', y='Average Glucose Level', color='Diagnosis',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR},
                     points='outliers')
        apply_theme(fig, "Glucose Levels by Diagnosis")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.box(filt, x='Diagnosis', y='Body Mass Index (BMI)', color='Diagnosis',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR},
                     points='outliers')
        apply_theme(fig, "BMI by Diagnosis")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        fig = px.box(filt, x='Diagnosis', y='Stress Levels', color='Diagnosis',
                     color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR},
                     points='outliers')
        apply_theme(fig, "Stress Levels by Diagnosis")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Blood Pressure & Cholesterol</div>', unsafe_allow_html=True)
    c4, c5 = st.columns(2)

    with c4:
        fig = px.scatter(filt.sample(min(2000, len(filt))),
                         x='systolic', y='diastolic',
                         color='Diagnosis', opacity=0.5, size_max=6,
                         color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_title="Systolic BP", yaxis_title="Diastolic BP")
        apply_theme(fig, "Blood Pressure Scatter")
        st.plotly_chart(fig, use_container_width=True)

    with c5:
        fig = px.scatter(filt.sample(min(2000, len(filt))),
                         x='LDL', y='HDL',
                         color='Diagnosis', opacity=0.5, size_max=6,
                         color_discrete_map={"Stroke": STROKE_COLOR, "No Stroke": NO_STROKE_COLOR})
        fig.update_layout(xaxis_title="LDL Cholesterol", yaxis_title="HDL Cholesterol")
        apply_theme(fig, "LDL vs HDL Cholesterol")
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════
# TAB 4 — CORRELATIONS
# ══════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Numeric Feature Correlation Heatmap</div>', unsafe_allow_html=True)

    num_features = [
        'Age','Average Glucose Level','Body Mass Index (BMI)','Stress Levels',
        'systolic','diastolic','pulse_pressure','HDL','LDL','ldl_hdl_ratio',
        'risk_score','Hypertension','Heart Disease','Stroke History','high_risk','Stroke Flag'
    ]
    corr = filt[num_features].corr().round(2)

    fig = px.imshow(corr, text_auto=True, aspect='auto',
                    color_continuous_scale=['#60a5fa','#0f0c29','#ff6b6b'],
                    zmin=-1, zmax=1)
    fig.update_layout(**PLOTLY_THEME, height=600,
                      title_text="Pearson Correlation Matrix")
    fig.update_traces(textfont_size=9)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════
# TAB 5 — FUN FACTS
# ══════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">🔍 Data-Driven Insights</div>', unsafe_allow_html=True)

    pct_senior = (filt['age_group'] == 'Senior').mean() * 100
    pct_obese = (filt['bmi_category'] == 'Obese').mean() * 100
    pct_diabetic = (filt['glucose_risk'] == 'Diabetes').mean() * 100
    pct_hyp = filt['Hypertension'].mean() * 100

    facts = [
        ("🧓", f"<span class='fact-highlight'>{pct_senior:.1f}%</span> are <b>Seniors (60+)</b>"),
        ("🍕", f"<span class='fact-highlight'>{pct_obese:.1f}%</span> are <b>Obese</b>"),
        ("🩸", f"<span class='fact-highlight'>{pct_diabetic:.1f}%</span> have <b>Diabetes</b>"),
        ("💔", f"<span class='fact-highlight'>{pct_hyp:.1f}%</span> have <b>Hypertension</b>"),
    ]

    col_l, col_r = st.columns(2)
    for i, (emoji, text) in enumerate(facts):
        target = col_l if i % 2 == 0 else col_r
        with target:
            st.markdown(f"""
            <div class="fact-card">
              <div class="fact-emoji">{emoji}</div>
              <div class="fact-text">{text}</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════
# TAB 6 — PREDICTION MODEL
# ══════════════════════════════════
with tab6:
    st.markdown('<div class="section-title">🔮 Stroke Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown(f"Enter patient details to predict stroke risk using our **Random Forest** model (AUC: **{model_auc:.3f}**) trained on {len(df):,} patients.")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Initialize session state for form persistence
    for key, default in [
        ('pred_age', 50), ('pred_glucose', 120), ('pred_bmi', 25),
        ('pred_stress', 5), ('pred_systolic', 120), ('pred_diastolic', 80),
        ('pred_hdl', 45), ('pred_ldl', 100)
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        age = st.slider("Age", 0, 100, st.session_state.pred_age, key='pred_age')
        gender = st.selectbox("Gender", df['Gender'].unique())

    with col2:
        st.markdown("**Clinical Vitals**")
        glucose = st.slider("Average Glucose Level", 50, 300, st.session_state.pred_glucose, key='pred_glucose')
        bmi = st.slider("Body Mass Index (BMI)", 10, 60, st.session_state.pred_bmi, key='pred_bmi')

    with col3:
        st.markdown("**Lifestyle**")
        stress = st.slider("Stress Levels (0-10)", 0, 10, st.session_state.pred_stress, key='pred_stress')
        smoking = st.selectbox("Smoking Status", df['Smoking Status'].unique())

    col4, col5, col6 = st.columns(3)

    with col4:
        st.markdown("**Blood Pressure**")
        systolic = st.slider("Systolic BP", 80, 200, st.session_state.pred_systolic, key='pred_systolic')
        diastolic = st.slider("Diastolic BP", 40, 120, st.session_state.pred_diastolic, key='pred_diastolic')

    with col5:
        st.markdown("**Conditions**")
        hypertension = st.checkbox("Hypertension", False)
        heart_disease = st.checkbox("Heart Disease", False)
        stroke_history = st.checkbox("Stroke History", False)
        high_risk = st.checkbox("High Risk Profile", False)

    with col6:
        st.markdown("**Cholesterol**")
        hdl = st.slider("HDL Cholesterol", 20, 100, st.session_state.pred_hdl, key='pred_hdl')
        ldl = st.slider("LDL Cholesterol", 50, 300, st.session_state.pred_ldl, key='pred_ldl')

    # Derived glucose_risk from glucose level
    if glucose < 100:
        glucose_risk = 'Normal'
    elif glucose < 126:
        glucose_risk = 'Prediabetes'
    else:
        glucose_risk = 'Diabetes'

    marital = st.selectbox("Marital Status", df['Marital Status'].unique())
    work_type = st.selectbox("Work Type", df['Work Type'].unique())
    residence = st.selectbox("Residence Type", df['Residence Type'].unique())
    alcohol = st.selectbox("Alcohol Intake", df['Alcohol Intake'].unique())
    activity = st.selectbox("Physical Activity", df['Physical Activity'].unique())
    diet = st.selectbox("Dietary Habits", df['Dietary Habits'].unique())

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Input validation
    if diastolic >= systolic:
        st.error("❌ Diastolic BP must be lower than Systolic BP. Please correct your input.")
        st.stop()

    if st.button("🔮 Predict Stroke Risk", use_container_width=True):
        # Prepare input
        input_data = pd.DataFrame({
            'Age': [age],
            'Gender': [gender],
            'Average Glucose Level': [glucose],
            'Body Mass Index (BMI)': [bmi],
            'Stress Levels': [stress],
            'Smoking Status': [smoking],
            'systolic': [systolic],
            'diastolic': [diastolic],
            'Hypertension': [int(hypertension)],
            'Heart Disease': [int(heart_disease)],
            'Stroke History': [int(stroke_history)],
            'high_risk': [int(high_risk)],
            'glucose_risk': [glucose_risk],
            'HDL': [hdl],
            'LDL': [ldl],
            'Marital Status': [marital],
            'Work Type': [work_type],
            'Residence Type': [residence],
            'Alcohol Intake': [alcohol],
            'Physical Activity': [activity],
            'Dietary Habits': [diet],
        })

        # Add features
        input_data['pulse_pressure'] = input_data['systolic'] - input_data['diastolic']
        input_data['ldl_hdl_ratio'] = input_data['LDL'] / (input_data['HDL'] + 1)
        input_data['risk_score'] = (input_data['Hypertension'] + input_data['Heart Disease'] + 
                                     input_data['Stroke History'] + input_data['high_risk'])

        # Match columns
        for col in feature_names:
            if col not in input_data.columns:
                input_data[col] = df[col].mode()[0]

        # Encode
        input_encoded = input_data[feature_names].copy()
        for col in feature_names:
            if col in label_encoders:
                try:
                    input_encoded[col] = label_encoders[col].transform(input_data[col].astype(str))
                except ValueError:
                    # Handle unseen categories
                    input_encoded[col] = 0

        # Predict
        input_scaled = scaler.transform(input_encoded)
        risk_prob = model.predict_proba(input_scaled)[0][1]

        # Data drift warning
        glucose_mean = df['Average Glucose Level'].mean()
        glucose_std = df['Average Glucose Level'].std()
        if abs(glucose - glucose_mean) > 2 * glucose_std:
            st.warning("⚠️ **Data Drift Alert:** Glucose level is unusual compared to training data. Prediction may be less reliable.")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        if risk_prob < 0.3:
            risk_level = "🟢 LOW RISK"
            risk_class = "risk-low"
            advice = "Your stroke risk is **low**. Maintain healthy lifestyle habits."
        elif risk_prob < 0.6:
            risk_level = "🟡 MODERATE RISK"
            risk_class = "risk-med"
            advice = "Your stroke risk is **moderate**. Consult with a healthcare provider."
        else:
            risk_level = "🔴 HIGH RISK"
            risk_class = "risk-high"
            advice = "Your stroke risk is **high**. Immediate consultation recommended."

        st.markdown(f"""
        <div class="{risk_class}">
            <h2>{risk_level}</h2>
            <h3>Stroke Probability: {risk_prob*100:.1f}%</h3>
            <p>{advice}</p>
        </div>
        """, unsafe_allow_html=True)

        # Feature importance
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Top Risk Factors</div>', unsafe_allow_html=True)

        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(10)

        # FIXED: Use px.bar with orientation='h' instead of px.barh
        fig = px.bar(importance_df, x='Importance', y='Feature',
                     orientation='h',
                     color='Importance',
                     color_continuous_scale=['#2dd4bf', '#c084fc', '#ff6b6b'])
        apply_theme(fig, "Top 10 Risk Factors")
        st.plotly_chart(fig, use_container_width=True)

        # Gauge
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_prob*100,
            title={'text': "Stroke Risk %"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': STROKE_COLOR},
                'steps': [
                    {'range': [0, 30], 'color': "rgba(96, 165, 250, 0.1)"},
                    {'range': [30, 60], 'color': "rgba(251, 191, 36, 0.1)"},
                    {'range': [60, 100], 'color': "rgba(255, 107, 107, 0.1)"}
                ],
            }
        ))
        fig.update_layout(**PLOTLY_THEME, height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Download button for prediction
        result_df = input_data.copy()
        result_df['Predicted_Stroke_Risk'] = f"{risk_prob*100:.1f}%"
        result_df['Risk_Level'] = risk_level
        csv = result_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Prediction Report (CSV)",
            data=csv,
            file_name="stroke_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;color:rgba(255,255,255,0.25);font-size:0.8rem;padding-bottom:2rem'>
  Stroke Risk EDA Dashboard · Built with Streamlit & Plotly · 15,000 patient records
</div>
""", unsafe_allow_html=True)