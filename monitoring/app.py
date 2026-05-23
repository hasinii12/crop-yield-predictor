# ============================================================
# Week 5 — Streamlit Dashboard
# Run: streamlit run monitoring/app.py  (from project root)
# ============================================================

import os, sys, pickle, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests
warnings.filterwarnings("ignore")

# ── Add project root to path FIRST ────────────────────────
PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "saved", "best_model.pkl")
PIPELINE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "feature_pipeline.pkl")
CLEANED_CSV   = os.path.join(PROJECT_ROOT, "data", "processed", "crop_yield_cleaned.csv")
SHAP_PATH     = os.path.join(PROJECT_ROOT, "outputs", "shap_plots", "shap_LightGBM_Best.png")
TEST_CSV      = os.path.join(PROJECT_ROOT, "data", "processed", "test_features_v1.csv")

# ── Page config ───────────────────────────────────────────
st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("<style>footer{visibility:hidden}.block-container{padding-top:1.5rem}</style>",
            unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(PIPELINE_PATH, "rb") as f:
            pipeline = pickle.load(f)
        df = pd.read_csv(CLEANED_CSV)
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()
        return model, pipeline, df, True
    except FileNotFoundError as e:
        st.error(f"File not found: {e}")
        return None, None, None, False

model, pipeline_objects, df_full, loaded = load_artifacts()

# ── Predict helper ────────────────────────────────────────
STATE_RAIN = {
    "Punjab":649,"Haryana":614,"Uttar Pradesh":899,"Madhya Pradesh":1017,
    "Maharashtra":1177,"Karnataka":1248,"Tamil Nadu":998,"Andhra Pradesh":975,
    "Kerala":3055,"West Bengal":1582,"Gujarat":832,"Rajasthan":531,
    "Bihar":1186,"Odisha":1489,"Assam":2818,
}

def predict_yield(state, crop, season, area, year, rainfall=None):
    from features.feature_pipeline import transform_new
    rain = rainfall or STATE_RAIN.get(state, 900)
    row  = pd.DataFrame([{"State_Name":state,"Crop":crop,"Season":season,
                           "Area":area,"Production":0,"Crop_Year":year,"Annual_Rainfall":rain}])
    return float(np.expm1(model.predict(transform_new(row, pipeline_objects))[0]))

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.title("🌾 Crop Yield Predictor")
st.sidebar.caption("India AgriTech | LightGBM")
page = st.sidebar.radio("Navigate", [
    "🔮 Live Predictor","🗺️ India Yield Map","📊 Model Insights","📈 Historical Trends"])

if not loaded:
    st.error("⚠️ Model not loaded. Run `python -m models.train` first.")
    st.stop()

STATES  = sorted(df_full["State_Name"].unique())
CROPS   = sorted(df_full["Crop"].unique())
SEASONS = sorted(df_full["Season"].unique())

# ══════════════════════════════════════════════════════════
# PAGE 1 — Live Predictor
# ══════════════════════════════════════════════════════════
if page == "🔮 Live Predictor":
    st.title("🔮 Live Crop Yield Predictor")
    c1, c2 = st.columns([1,1.6])
    with c1:
        state   = st.selectbox("State",  STATES,  index=STATES.index("Punjab") if "Punjab" in STATES else 0)
        crop    = st.selectbox("Crop",   CROPS,   index=CROPS.index("Wheat")   if "Wheat"  in CROPS  else 0)
        season  = st.selectbox("Season", SEASONS)
        area    = st.number_input("Area (hectares)",1.0,500000.0,1000.0,100.0)
        year    = st.slider("Crop Year",1997,2030,2024)
        use_r   = st.checkbox("Specify rainfall?")
        rain    = st.slider("Rainfall (mm)",200,4000,800) if use_r else None
        btn     = st.button("🌾 Predict Yield",type="primary",use_container_width=True)
    with c2:
        if btn:
            with st.spinner("Predicting..."):
                y = predict_yield(state,crop,season,area,year,rain)
            st.success("Done!")
            m1,m2,m3 = st.columns(3)
            m1.metric("Yield",f"{y:,.0f} kg/ha")
            m2.metric("Est. Production",f"{y*area/1000:,.1f} t")
            m3.metric("vs Nat. Avg",f"{y-df_full['Yield'].median():+,.0f} kg/ha")
            rows = []
            for s in STATES:
                try: rows.append({"State":s,"Yield":predict_yield(s,crop,season,area,year)})
                except: pass
            if rows:
                cdf = pd.DataFrame(rows).sort_values("Yield",ascending=False)
                cdf["color"] = cdf["State"].apply(lambda x:"Selected" if x==state else "Other")
                fig = px.bar(cdf,x="State",y="Yield",color="color",height=380,
                             color_discrete_map={"Selected":"#1D9E75","Other":"#CBD5E1"},
                             title=f"{crop} yield by state ({season} {year})")
                fig.update_layout(showlegend=False,xaxis_tickangle=-40)
                st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Set inputs on the left and click **Predict Yield**.")

# ══════════════════════════════════════════════════════════
# PAGE 2 — India Yield Map
# ══════════════════════════════════════════════════════════
elif page == "🗺️ India Yield Map":
    st.title("🗺️ India Crop Yield Map")
    c1,c2,c3 = st.columns(3)
    mc  = c1.selectbox("Crop",CROPS,index=CROPS.index("Wheat") if "Wheat" in CROPS else 0)
    ms  = c2.selectbox("Season",SEASONS,index=1)
    my  = c3.slider("Year",1997,2030,2024)
    ma  = st.number_input("Area per state (ha)",value=10000.0,step=1000.0)
    mr  = st.slider("Rainfall (mm)",200,4000,900)
    if st.button("🗺️ Generate Map",type="primary"):
        rows=[]; prog=st.progress(0)
        for i,s in enumerate(STATES):
            try: rows.append({"State":s,"Yield":round(predict_yield(s,mc,ms,ma,my,mr),1)})
            except: rows.append({"State":s,"Yield":None})
            prog.progress((i+1)/len(STATES))
        prog.empty()
        mdf = pd.DataFrame(rows).dropna().sort_values("Yield",ascending=False)
        fig = px.bar(mdf,x="State",y="Yield",color="Yield",color_continuous_scale="YlGn",
                     title=f"{mc} yield — {ms} {my}",labels={"Yield":"kg/ha"},height=450)
        fig.update_layout(xaxis_tickangle=-45,coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        try:
            geo = requests.get("https://raw.githubusercontent.com/geohacker/india/master/state/india_telengana.geojson",timeout=8).json()
            fig2= px.choropleth(mdf,geojson=geo,featureidkey="properties.NAME_1",
                                locations="State",color="Yield",color_continuous_scale="YlGn",
                                title=f"{mc} yield map — {ms} {my}",labels={"Yield":"kg/ha"},height=600)
            fig2.update_geos(fitbounds="locations",visible=False)
            fig2.update_layout(margin={"r":0,"t":50,"l":0,"b":0})
            st.plotly_chart(fig2,use_container_width=True)
        except: st.info("Choropleth needs internet. Bar chart shown above.")
        st.dataframe(mdf.rename(columns={"Yield":"Predicted Yield (kg/ha)"}),use_container_width=True,height=280)

# ══════════════════════════════════════════════════════════
# PAGE 3 — Model Insights
# ══════════════════════════════════════════════════════════
elif page == "📊 Model Insights":
    st.title("📊 Model Insights & Health")
    if os.path.exists(TEST_CSV):
        from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
        test = pd.read_csv(TEST_CSV)
        yt   = test.pop("log_yield").values
        yp   = model.predict(test.values)
        r2   = r2_score(yt,yp)
        rmse = np.sqrt(mean_squared_error(yt,yp))
        mae  = mean_absolute_error(yt,yp)
        mape = np.mean(np.abs((np.expm1(yt)-np.expm1(yp))/(np.expm1(yt)+1e-5)))*100
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("R²",f"{r2:.3f}"); m2.metric("RMSE",f"{rmse:.4f}")
        m3.metric("MAE",f"{mae:.4f}"); m4.metric("MAPE",f"{mape:.1f}%")
        sdf = pd.DataFrame({"Actual":yt[:2000],"Predicted":yp[:2000]})
        fig = px.scatter(sdf,x="Actual",y="Predicted",opacity=0.4,
                         color_discrete_sequence=["#1D9E75"],height=400,
                         title="Actual vs Predicted (test set, log scale)")
        lo,hi = sdf["Actual"].min(),sdf["Actual"].max()
        fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="Perfect",
                                 line=dict(color="#EF4444",dash="dash",width=1.5)))
        st.plotly_chart(fig,use_container_width=True)
        fig2=px.histogram(yt-yp,nbins=80,color_discrete_sequence=["#534AB7"],
                          labels={"value":"Residual"},title="Residual distribution",height=300)
        st.plotly_chart(fig2,use_container_width=True)
    else:
        st.info("Run `python -m models.train` to generate test metrics.")
    st.markdown("#### SHAP Feature Importance")
    if os.path.exists(SHAP_PATH):
        st.image(SHAP_PATH,use_container_width=True)
    else:
        st.info("SHAP plot appears here after training.")

# ══════════════════════════════════════════════════════════
# PAGE 4 — Historical Trends
# ══════════════════════════════════════════════════════════
elif page == "📈 Historical Trends":
    st.title("📈 Historical Crop Yield Trends")
    c1,c2 = st.columns(2)
    sel_states = c1.multiselect("States",STATES,default=["Punjab","Maharashtra","Tamil Nadu"][:3])
    sel_crop   = c2.selectbox("Crop",CROPS,index=CROPS.index("Wheat") if "Wheat" in CROPS else 0)
    if sel_states:
        filt  = df_full[(df_full["State_Name"].isin(sel_states))&(df_full["Crop"]==sel_crop)]
        trend = filt.groupby(["Crop_Year","State_Name"])["Yield"].median().reset_index()
        if trend.empty:
            st.warning(f"No data for {sel_crop} in selected states.")
        else:
            fig=px.line(trend,x="Crop_Year",y="Yield",color="State_Name",markers=True,
                        title=f"{sel_crop} yield trend",
                        labels={"Yield":"Median Yield (kg/ha)","Crop_Year":"Year"},height=420)
            st.plotly_chart(fig,use_container_width=True)
        sdf=filt.groupby("Season")["Yield"].median().reset_index().sort_values("Yield",ascending=False)
        fig2=px.bar(sdf,x="Season",y="Yield",color="Yield",color_continuous_scale="Greens",
                    title=f"{sel_crop} — yield by season",height=320)
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2,use_container_width=True)
        with st.expander("Raw data"):
            st.dataframe(filt[["State_Name","Crop","Season","Crop_Year","Area","Production","Yield"]]
                         .sort_values("Crop_Year",ascending=False).reset_index(drop=True),
                         use_container_width=True,height=280)
    else:
        st.info("Select at least one state.")

st.sidebar.markdown("---")
st.sidebar.caption("LightGBM · MLflow · FastAPI · Streamlit")
