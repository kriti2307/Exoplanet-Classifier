"""Exoplanet Classifier - Streamlit app.

Reproduces the preprocessing from Eda.ipynb (NASA Exoplanet Archive data),
trains a Random Forest on the engineered features, and lets you classify a
planet as Rocky / Super-Earth / Neptune-Like / Gas Giant from its orbital,
stellar and mass properties. The planet radius is NOT a model input: it is the
quantity the classes are defined from, so the model has to infer the type
from everything else.

Run with:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "exoplanet.csv"
CLASSES = ["Rocky", "Super-Earth", "Neptune-Like", "Gas Giant"]
CLASS_INFO = {
    "Rocky": ("< 1.5 R⊕", "Small, dense, Earth/Venus/Mars-like worlds.", "#b7791f"),
    "Super-Earth": ("1.5 - 4 R⊕", "Larger than Earth, smaller than Neptune; rocky or with thick atmospheres.", "#2f855a"),
    "Neptune-Like": ("4 - 10 R⊕", "Ice-giant sized planets with deep hydrogen/helium envelopes.", "#2b6cb0"),
    "Gas Giant": ("≥ 10 R⊕", "Jupiter/Saturn-like planets, mostly hydrogen and helium.", "#c05621"),
}
MAIN_METHODS = ["Transit", "Radial Velocity", "Imaging"]
METHOD_CHOICES = MAIN_METHODS + ["Other"]
LOG_COLS = ["pl_orbper", "pl_insol", "pl_orbsmax", "st_rad", "st_teff", "pl_bmasse", "st_mass", "sy_snum"]

# Example planets loaded straight from the dataset (actual class is shown next to the prediction)
EXAMPLE_PLANETS = ["TRAPPIST-1 e", "K2-18 b", "GJ 436 b", "HD 189733 b"]
DEFAULT_PLANET = "TRAPPIST-1 e"
# input key -> (dataset column, min, max, type); bounds match the number_input widgets
INPUT_SPEC = {
    "method": ("discoverymethod", None, None, str),
    "snum": ("sy_snum", 1, 4, int),
    "pnum": ("sy_pnum", 1, 10, int),
    "orbper": ("pl_orbper", 0.1, 1_000_000.0, float),
    "orbsmax": ("pl_orbsmax", 0.001, 1000.0, float),
    "ecc": ("pl_orbeccen", 0.0, 0.99, float),
    "mass": ("pl_bmasse", 0.01, 30000.0, float),
    "insol": ("pl_insol", 0.0001, 100000.0, float),
    "eqt": ("pl_eqt", 10.0, 5000.0, float),
    "teff": ("st_teff", 2000.0, 12000.0, float),
    "srad": ("st_rad", 0.05, 100.0, float),
    "smass": ("st_mass", 0.05, 10.0, float),
    "dist": ("sy_dist", 1.0, 10000.0, float),
}


# --------------------------------------------------------------------------- #
# Data + model
# --------------------------------------------------------------------------- #
def classify_planet(radius: float) -> str:
    """Same radius thresholds as the notebook."""
    if radius < 1.5:
        return "Rocky"
    if radius < 4:
        return "Super-Earth"
    if radius < 10:
        return "Neptune-Like"
    return "Gas Giant"


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw-unit columns into the model's feature matrix (notebook steps 29-45)."""
    X = pd.DataFrame(index=raw.index)
    X["sy_pnum"] = raw["sy_pnum"]
    X["pl_orbeccen"] = raw["pl_orbeccen"]
    X["pl_eqt"] = raw["pl_eqt"]
    X["st_mass"] = raw["st_mass"]
    X["sy_dist"] = raw["sy_dist"]
    for col in LOG_COLS:
        X[col + "_log"] = np.log1p(raw[col])
    method = raw["discoverymethod"].where(raw["discoverymethod"].isin(MAIN_METHODS), "Other")
    for m in sorted(METHOD_CHOICES):  # Imaging, Other, Radial Velocity, Transit
        X[f"discoverymethod_{m}"] = (method == m).astype(int)
    return X


@st.cache_data(show_spinner="Loading and cleaning NASA Exoplanet Archive data...")
def load_data():
    df = pd.read_csv(DATA_PATH, comment="#")
    df = df.drop(columns=[c for c in df.columns if c.endswith(("err1", "err2", "lim"))])
    df = df.dropna(subset=["pl_rade", "st_mass"])
    df = df.dropna(subset=["sy_dist", "pl_bmasse", "st_teff", "st_rad", "pl_insol", "pl_eqt"])
    medians = {c: float(df[c].median()) for c in ["pl_orbper", "pl_orbsmax", "pl_orbeccen"]}
    for c, m in medians.items():
        df[c] = df[c].fillna(m)
    df["planet_type"] = df["pl_rade"].apply(classify_planet)
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Training the Random Forest...")
def train_model():
    df = load_data()
    X, y = build_features(df), df["planet_type"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = dict(
        accuracy=accuracy_score(y_te, pred),
        f1_macro=f1_score(y_te, pred, average="macro"),
        confusion=confusion_matrix(y_te, pred, labels=CLASSES),
        report=pd.DataFrame(classification_report(y_te, pred, labels=CLASSES, output_dict=True)).T,
        n_train=len(X_tr),
        n_test=len(X_te),
        test_planets=set(df.loc[X_te.index, "pl_name"]),
    )
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    return model, metrics, importances


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def apply_planet(name: str):
    """Fill all inputs from a real planet in the dataset."""
    row = load_data().set_index("pl_name").loc[name]
    for key, (col, lo, hi, typ) in INPUT_SPEC.items():
        if typ is str:
            val = row[col] if row[col] in MAIN_METHODS else "Other"
        else:
            val = min(max(typ(row[col]), lo), hi)
            val = typ(val)
        st.session_state[f"in_{key}"] = val
    st.session_state["loaded_planet"] = name
    st.session_state["loaded_snapshot"] = {k: st.session_state[f"in_{k}"] for k in INPUT_SPEC}


def init_inputs():
    if "in_mass" not in st.session_state:
        apply_planet(DEFAULT_PLANET)


def prob_chart(proba: pd.Series) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=proba.values * 100,
            y=proba.index,
            orientation="h",
            marker_color=[CLASS_INFO[c][2] for c in proba.index],
            text=[f"{v * 100:.1f}%" for v in proba.values],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 110], title="Probability (%)"),
        yaxis=dict(autorange="reversed"),
        height=260,
        margin=dict(l=0, r=10, t=10, b=0),
    )
    return fig


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_predict(model, metrics):
    st.subheader("Describe a planet")
    st.caption("Load a real planet from the dataset or enter your own values. "
               "Radius isn't an input - that's what the model infers.")

    cols = st.columns(len(EXAMPLE_PLANETS))
    for col, name in zip(cols, EXAMPLE_PLANETS):
        col.button(name, on_click=apply_planet, args=(name,), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Planet**")
        st.number_input("Planet mass (Earth masses)", 0.01, 30000.0, key="in_mass", format="%.3f",
                        help="Mass or Msin(i), in Earth masses (Jupiter ≈ 318).")
        st.number_input("Equilibrium temperature (K)", 10.0, 5000.0, key="in_eqt")
        st.number_input("Insolation flux (Earth = 1)", 0.0001, 100000.0, key="in_insol", format="%.4f")
        st.number_input("Orbital period (days)", 0.1, 1_000_000.0, key="in_orbper", format="%.3f")
        st.number_input("Semi-major axis (AU)", 0.001, 1000.0, key="in_orbsmax", format="%.4f")
        st.number_input("Eccentricity", 0.0, 0.99, key="in_ecc", format="%.3f", step=0.01)
    with c2:
        st.markdown("**Host star**")
        st.number_input("Stellar temperature (K)", 2000.0, 12000.0, key="in_teff")
        st.number_input("Stellar radius (Solar radii)", 0.05, 100.0, key="in_srad", format="%.3f")
        st.number_input("Stellar mass (Solar masses)", 0.05, 10.0, key="in_smass", format="%.3f")
        st.number_input("Distance from Earth (parsecs)", 1.0, 10000.0, key="in_dist")
    with c3:
        st.markdown("**System & discovery**")
        st.number_input("Number of stars in system", 1, 4, key="in_snum", step=1)
        st.number_input("Number of planets in system", 1, 10, key="in_pnum", step=1)
        st.selectbox("Discovery method", METHOD_CHOICES, key="in_method",
                     help="Anything other than Transit / Radial Velocity / Imaging is grouped as 'Other'.")

    s = st.session_state
    raw = pd.DataFrame([{
        "sy_snum": s.in_snum, "sy_pnum": s.in_pnum, "discoverymethod": s.in_method,
        "pl_orbper": s.in_orbper, "pl_orbsmax": s.in_orbsmax, "pl_orbeccen": s.in_ecc,
        "pl_bmasse": s.in_mass, "pl_insol": s.in_insol, "pl_eqt": s.in_eqt,
        "st_teff": s.in_teff, "st_rad": s.in_srad, "st_mass": s.in_smass, "sy_dist": s.in_dist,
    }])
    X = build_features(raw)[model.feature_names_in_]
    proba = pd.Series(model.predict_proba(X)[0], index=model.classes_).reindex(CLASSES)
    top = proba.idxmax()

    st.divider()
    left, right = st.columns([1, 1.4])
    with left:
        radius_rule, desc, color = CLASS_INFO[top]
        st.markdown(f"### Prediction: {top}")
        st.metric("Confidence", f"{proba[top] * 100:.1f}%")
        st.write(f"**Radius range:** {radius_rule}")
        st.write(desc)
        if proba[top] < 0.6:
            st.warning("Low confidence - this planet sits near a class boundary.")
        loaded = st.session_state.get("loaded_planet")
        unchanged = st.session_state.get("loaded_snapshot") == {k: st.session_state[f"in_{k}"] for k in INPUT_SPEC}
        if loaded and unchanged:
            actual = load_data().set_index("pl_name").loc[loaded, "planet_type"]
            held = loaded in metrics["test_planets"]
            verdict = "✅ matches" if actual == top else "❌ differs from"
            st.caption(f"**{loaded}** - actual class from its measured radius: **{actual}** ({verdict} the prediction). "
                       + ("Held-out planet: the model never saw it in training." if held
                          else "Note: this planet was in the training data."))
    with right:
        st.plotly_chart(prob_chart(proba), width="stretch")


def tab_explore(df):
    st.subheader("The dataset")
    m1, m2, m3 = st.columns(3)
    m1.metric("Planets (after cleaning)", f"{len(df):,}")
    m2.metric("Features used", "17")
    m3.metric("Classes", "4")

    counts = df["planet_type"].value_counts().reindex(CLASSES)
    fig = px.bar(x=counts.index, y=counts.values, color=counts.index,
                 color_discrete_map={k: v[2] for k, v in CLASS_INFO.items()},
                 labels={"x": "", "y": "Planets"}, title="Class distribution")
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Scatter explorer**")
    options = {
        "Planet mass (Earth masses)": "pl_bmasse",
        "Planet radius (Earth radii)": "pl_rade",
        "Orbital period (days)": "pl_orbper",
        "Semi-major axis (AU)": "pl_orbsmax",
        "Insolation flux": "pl_insol",
        "Equilibrium temperature (K)": "pl_eqt",
        "Stellar temperature (K)": "st_teff",
        "Stellar mass (Msun)": "st_mass",
        "Stellar radius (Rsun)": "st_rad",
        "Distance (pc)": "sy_dist",
    }
    a, b, c = st.columns(3)
    xl = a.selectbox("X axis", list(options), index=0)
    yl = b.selectbox("Y axis", list(options), index=1)
    logscale = c.checkbox("Log scales", value=True)
    fig = px.scatter(df, x=options[xl], y=options[yl], color="planet_type",
                     color_discrete_map={k: v[2] for k, v in CLASS_INFO.items()},
                     category_orders={"planet_type": CLASSES}, hover_name="pl_name",
                     labels={options[xl]: xl, options[yl]: yl, "planet_type": "Class"}, opacity=0.7)
    if logscale:
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Browse the cleaned data"):
        st.dataframe(df, width="stretch", hide_index=True)


def tab_model(metrics, importances):
    st.subheader("Model performance")
    st.caption(
        f"Random Forest (300 trees, balanced class weights) · {metrics['n_train']:,} train / "
        f"{metrics['n_test']:,} test planets · stratified 80/20 split."
    )
    a, b = st.columns(2)
    a.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    b.metric("Macro F1", f"{metrics['f1_macro'] * 100:.1f}%")

    l, r = st.columns(2)
    with l:
        cm = metrics["confusion"]
        fig = px.imshow(cm, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual", color="Planets"), title="Confusion matrix")
        fig.update_layout(height=420, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = px.bar(importances, orientation="h", labels={"value": "Importance", "index": ""},
                     title="Feature importance")
        fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Per-class report**")
    rep = metrics["report"].loc[CLASSES + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
    st.dataframe(rep.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}),
                 width="stretch")
    st.info(
        "Classes are defined purely by planet radius (the notebook's thresholds), and radius is excluded from the "
        "features, so there's no label leakage. Mass, insolation and orbit are what the model leans on. "
        "Most mistakes happen between neighbouring classes near a radius boundary."
    )


def main():
    st.set_page_config(page_title="Exoplanet Classifier", page_icon="🪐", layout="wide")
    st.title("🪐 Exoplanet Classifier")
    st.write("Classify exoplanets as **Rocky, Super-Earth, Neptune-Like or Gas Giant** using data from the "
             "NASA Exoplanet Archive.")

    if not DATA_PATH.exists():
        st.error(f"Couldn't find `{DATA_PATH.name}` next to app.py.")
        st.stop()

    init_inputs()
    df = load_data()
    model, metrics, importances = train_model()

    t1, t2, t3 = st.tabs(["🔮 Predict", "📊 Explore data", "🎯 Model"])
    with t1:
        tab_predict(model, metrics)
    with t2:
        tab_explore(df)
    with t3:
        tab_model(metrics, importances)

    st.caption("Data: NASA Exoplanet Archive. Class thresholds: <1.5, 1.5-4, 4-10, ≥10 Earth radii.")


main()