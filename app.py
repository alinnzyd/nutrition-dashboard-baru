"""
Dashboard Food Nutrition Score — Makanan Indonesia
Jalankan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from sklearn.model_selection import (train_test_split, cross_val_score,
                                     KFold, StratifiedKFold, GridSearchCV)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, roc_auc_score)

# ─────────────────────────────────────────────
# 1. KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(page_title="Nutrition Score Makanan Indonesia",
                   page_icon="🍛", layout="wide")

NUTRIENTS = ["calories", "proteins", "fat", "carbohydrate"]
CATEGORY_ORDER = ["Low", "Moderate", "High"]
CATEGORY_COLORS = ["#d9534f", "#f0ad4e", "#5cb85c"]


# ─────────────────────────────────────────────
# 2. LOAD & CLEANING DATA (dari Data Prep 1)
#    @st.cache_data → CSV cuma dibaca sekali, gak tiap klik
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path: str = "nutrition.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df = df.dropna(subset=NUTRIENTS + ["name"])
    df[NUTRIENTS] = df[NUTRIENTS].apply(pd.to_numeric, errors="coerce")
    # typo yang ditemukan di Data Quality Plan: Pilus karbo 647 → 64.7
    df.loc[df["name"].str.strip() == "Pilus", "carbohydrate"] = 64.7
    df["name"] = df["name"].str.strip()
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. SCORING (sesuai Business Understanding)
#    HealthScore = 0.4·ProteinScore + 0.3·FatScore + 0.3·CalorieScore
#    - ProteinScore : makin tinggi protein makin bagus (dibatasi ref)
#    - Fat/Calorie  : (batas referensi − nilai) / batas referensi
# ─────────────────────────────────────────────
def protein_score(p, ref):
    return (p / ref).clip(upper=1) * 100

def limit_score(x, ref):
    return ((ref - x) / ref).clip(lower=0, upper=1) * 100

def categorize(score):
    return pd.cut(score, bins=[-0.01, 40, 70, 100], labels=CATEGORY_ORDER)

def compute_scores(df, p_ref, f_ref, c_ref, w_p, w_f, w_c):
    out = df.copy()
    out["protein_score"] = protein_score(out["proteins"], p_ref)
    out["fat_score"] = limit_score(out["fat"], f_ref)
    out["calorie_score"] = limit_score(out["calories"], c_ref)
    out["health_score"] = (w_p * out["protein_score"]
                           + w_f * out["fat_score"]
                           + w_c * out["calorie_score"]).round(1)
    out["category"] = categorize(out["health_score"])
    return out


# ─────────────────────────────────────────────
# 3b. MODELLING MACHINE LEARNING (materi Week 9, 10, 12)
#     X = calories, proteins, fat, carbohydrate
#     Regresi     → y = health_score  (kontinu)
#     Klasifikasi → y = category      (Low / Moderate / High)
# ─────────────────────────────────────────────
FEATURES = NUTRIENTS
SEED = 42

REG_MODELS = {
    "Linear Regression": (LinearRegression(), {}),
    "K-Nearest Neighbor": (KNeighborsRegressor(),
                           {"model__n_neighbors": [3, 5, 7, 9, 11, 15]}),
    "Support Vector Regression": (SVR(), {"model__C": [1, 10, 100]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                      {"model__max_depth": [3, 5, 7, 10, None]}),
    "Neural Network": (MLPRegressor(max_iter=2000, random_state=SEED),
                       {"model__hidden_layer_sizes": [(16,), (32,), (32, 16)]}),
}
CLF_MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.1, 1, 10]}),
    "K-Nearest Neighbor": (KNeighborsClassifier(),
                           {"model__n_neighbors": [3, 5, 7, 9, 11, 15]}),
    "Support Vector Machine": (SVC(probability=True, random_state=SEED),
                               {"model__C": [1, 10, 100]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"model__max_depth": [3, 5, 7, 10, None]}),
    "Neural Network": (MLPClassifier(max_iter=2000, random_state=SEED),
                       {"model__hidden_layer_sizes": [(16,), (32,), (32, 16)]}),
}


def make_model(task, algo):
    """Pipeline = StandardScaler + model (KNN, SVM, NN sensitif skala)."""
    est, grid = (REG_MODELS if task == "Regresi" else CLF_MODELS)[algo]
    pipe = Pipeline([("scaler", StandardScaler()), ("model", clone(est))])
    return pipe, grid


def get_xy(df, task):
    X = df[FEATURES]
    y = df["health_score"] if task == "Regresi" else df["category"].astype(str)
    return X, y


def reg_metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R²": r2_score(y_true, y_pred)}


def clf_metrics(y_true, y_pred, proba=None, classes=None):
    m = {"Accuracy": accuracy_score(y_true, y_pred),
         "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
         "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
         "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    if proba is not None:
        m["ROC AUC (OvR)"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                            labels=classes)
    return m


@st.cache_data(show_spinner="Melatih model...")
def train_model(df, task, algo, test_size, tune, k):
    X, y = get_xy(df, task)
    strat = y if task == "Klasifikasi" else None
    # Hold-out validation
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=strat)

    model, grid = make_model(task, algo)
    cv = (StratifiedKFold(k, shuffle=True, random_state=SEED)
          if task == "Klasifikasi" else KFold(k, shuffle=True, random_state=SEED))
    scoring = "r2" if task == "Regresi" else "f1_macro"

    best_params = {}
    if tune and grid:                       # Hyperparameter tuning: Grid Search
        gs = GridSearchCV(model, grid, cv=cv, scoring=scoring, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        model = gs.best_estimator_
        best_params = {p.replace("model__", ""): v for p, v in gs.best_params_.items()}
    else:
        model.fit(X_tr, y_tr)

    # K-Fold Cross Validation di data train
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring=scoring)

    pred_tr = np.asarray(model.predict(X_tr)).ravel()
    pred_te = np.asarray(model.predict(X_te)).ravel()
    if task == "Regresi":
        m_tr, m_te = reg_metrics(y_tr, pred_tr), reg_metrics(y_te, pred_te)
    else:
        classes = list(model.classes_)
        m_tr = clf_metrics(y_tr, pred_tr, model.predict_proba(X_tr), classes)
        m_te = clf_metrics(y_te, pred_te, model.predict_proba(X_te), classes)

    importance = None
    if algo == "Decision Tree":
        importance = pd.Series(model.named_steps["model"].feature_importances_,
                               index=FEATURES).sort_values(ascending=False)
    return {"model": model, "train": m_tr, "test": m_te,
            "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
            "scoring": scoring, "best_params": best_params,
            "y_test": pd.Series(y_te).reset_index(drop=True),
            "y_pred": pd.Series(pred_te), "importance": importance,
            "n_train": len(X_tr), "n_test": len(X_te)}


@st.cache_data(show_spinner="Membandingkan semua model...")
def compare_models(df, task, test_size, k):
    rows = []
    for algo in (REG_MODELS if task == "Regresi" else CLF_MODELS):
        r = train_model(df, task, algo, test_size, True, k)
        row = {"Model": algo, f"CV {r['scoring']} (mean)": r["cv_mean"]}
        row.update({f"Test {m}": v for m, v in r["test"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 4. SIDEBAR — parameter referensi & bobot
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Parameter Scoring")
st.sidebar.caption("Nilai per 100 g. Ganti sesuai referensi WHO yang dipakai kelompok.")
p_ref = st.sidebar.number_input("Referensi protein (g)", 1.0, 100.0, 20.0, 0.5)
f_ref = st.sidebar.number_input("Batas lemak (g)", 1.0, 100.0, 17.5, 0.5)
c_ref = st.sidebar.number_input("Batas kalori (kkal)", 50.0, 1000.0, 400.0, 10.0)

with st.sidebar.expander("Bobot (default 0.4 / 0.3 / 0.3)"):
    w_p = st.slider("Bobot protein", 0.0, 1.0, 0.4, 0.05)
    w_f = st.slider("Bobot lemak", 0.0, 1.0, 0.3, 0.05)
    w_c = st.slider("Bobot kalori", 0.0, 1.0, 0.3, 0.05)
    total_w = w_p + w_f + w_c
    if abs(total_w - 1) > 1e-6:
        st.warning(f"Total bobot = {total_w:.2f}, harusnya 1.00")

df = compute_scores(load_data(), p_ref, f_ref, c_ref, w_p, w_f, w_c)


# ─────────────────────────────────────────────
# 5. HEADER + KPI
# ─────────────────────────────────────────────
st.title("🍛 Food Nutrition Score — Makanan Indonesia")
st.caption("Skor 0–100 dari protein, lemak, dan kalori per 100 g · "
           "Low 0–40 · Moderate 41–70 · High 71–100 · Sumber: TKPI via Kaggle")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah makanan", f"{len(df):,}")
k2.metric("Rata-rata skor", f"{df['health_score'].mean():.1f}")
k3.metric("Kategori High", f"{(df['category'] == 'High').mean():.0%}")
k4.metric("Kategori Low", f"{(df['category'] == 'Low').mean():.0%}")

tab1, tab2, tab3, tab_ml, tab_cmp, tab4, tab5 = st.tabs(
    ["📊 Overview", "🔍 Bandingkan", "🏆 Ranking", "🤖 Modelling ML",
     "⚖️ Perbandingan Model", "🧮 Kalkulator", "📄 Data"])

color_scale = alt.Scale(domain=CATEGORY_ORDER, range=CATEGORY_COLORS)

# ── TAB 1: OVERVIEW ──────────────────────────
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi skor")
        hist = alt.Chart(df).mark_bar().encode(
            x=alt.X("health_score:Q", bin=alt.Bin(step=5), title="Health Score"),
            y=alt.Y("count():Q", title="Jumlah makanan"),
            color=alt.Color("category:N", scale=color_scale, title="Kategori"),
        )
        st.altair_chart(hist, use_container_width=True)
    with c2:
        st.subheader("Jumlah per kategori")
        counts = df["category"].value_counts().reindex(CATEGORY_ORDER).reset_index()
        counts.columns = ["category", "jumlah"]
        bar = alt.Chart(counts).mark_bar().encode(
            x=alt.X("category:N", sort=CATEGORY_ORDER, title=None),
            y=alt.Y("jumlah:Q", title="Jumlah makanan"),
            color=alt.Color("category:N", scale=color_scale, legend=None),
        )
        st.altair_chart(bar, use_container_width=True)

    st.subheader("Protein vs kalori")
    scatter = alt.Chart(df).mark_circle(size=40, opacity=0.6).encode(
        x=alt.X("calories:Q", title="Kalori (kkal/100 g)"),
        y=alt.Y("proteins:Q", title="Protein (g/100 g)"),
        color=alt.Color("category:N", scale=color_scale, title="Kategori"),
        tooltip=["name", "calories", "proteins", "fat", "health_score", "category"],
    ).interactive()
    st.altair_chart(scatter, use_container_width=True)

# ── TAB 2: BANDINGKAN ────────────────────────
with tab2:
    st.subheader("Bandingkan beberapa makanan")
    default = [n for n in ["Nasi", "Ayam goreng paha", "Nasi Uduk", "Agar-agar"]
               if n in df["name"].values]
    picked = st.multiselect("Pilih makanan (maks 6)", df["name"].sort_values(),
                            default=default, max_selections=6)
    if picked:
        sel = df[df["name"].isin(picked)]
        st.dataframe(
            sel[["name", "calories", "proteins", "fat", "carbohydrate",
                 "health_score", "category"]].sort_values("health_score", ascending=False),
            hide_index=True, use_container_width=True)

        long = sel.melt(id_vars="name",
                        value_vars=["protein_score", "fat_score", "calorie_score"],
                        var_name="komponen", value_name="skor")
        comp = alt.Chart(long).mark_bar().encode(
            x=alt.X("skor:Q", title="Sub-skor (0–100)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("komponen:N", title=None),
            color=alt.Color("komponen:N", legend=None),
            row=alt.Row("name:N", title=None),
        )
        st.altair_chart(comp, use_container_width=True)
    else:
        st.info("Pilih minimal satu makanan.")

# ── TAB 3: RANKING ───────────────────────────
with tab3:
    n = st.slider("Tampilkan berapa makanan?", 5, 30, 10)
    cat_filter = st.multiselect("Filter kategori", CATEGORY_ORDER, default=CATEGORY_ORDER)
    pool = df[df["category"].isin(cat_filter)]
    cols = ["name", "health_score", "category", "calories", "proteins", "fat"]
    a, b = st.columns(2)
    a.subheader(f"Top {n} skor tertinggi")
    a.dataframe(pool.nlargest(n, "health_score")[cols], hide_index=True,
                use_container_width=True)
    b.subheader(f"{n} skor terendah")
    b.dataframe(pool.nsmallest(n, "health_score")[cols], hide_index=True,
                use_container_width=True)

# ── TAB ML: MODELLING + EVALUASI ─────────────
with tab_ml:
    st.subheader("Supervised Learning: memprediksi skor & kategori nutrisi")
    st.caption("Input (X): calories, proteins, fat, carbohydrate · "
               "Target (y): health_score (regresi) atau category (klasifikasi)")

    s1, s2, s3, s4 = st.columns(4)
    task = s1.radio("Jenis task", ["Klasifikasi", "Regresi"],
                    help="Klasifikasi → Low/Moderate/High · Regresi → skor 0–100")
    algo = s2.selectbox("Algoritma", list((CLF_MODELS if task == "Klasifikasi"
                                            else REG_MODELS).keys()))
    test_pct = s3.slider("Data test (hold-out)", 10, 40, 20, 5, format="%d%%")
    k = s4.slider("K-Fold", 3, 10, 5)
    tune = st.checkbox("Hyperparameter tuning (Grid Search)", value=True)

    ml_res = train_model(df, task, algo, test_pct / 100, tune, k)

    st.markdown(f"**Train:** {ml_res['n_train']} data · **Test:** {ml_res['n_test']} data"
                + (f" · **Parameter terbaik:** `{ml_res['best_params']}`"
                   if ml_res["best_params"] else ""))

    # Metrik test + perbandingan train vs test (cek overfitting / bias-variance)
    cols = st.columns(len(ml_res["test"]))
    for c, (name, val) in zip(cols, ml_res["test"].items()):
        c.metric(f"{name} (test)", f"{val:.3f}",
                 f"train {ml_res['train'][name]:.3f}", delta_color="off")
    st.write(f"**{k}-Fold Cross Validation** ({ml_res['scoring']}): "
             f"{ml_res['cv_mean']:.3f} ± {ml_res['cv_std']:.3f}")

    g1, g2 = st.columns(2)
    if task == "Klasifikasi":
        cm = confusion_matrix(ml_res["y_test"], ml_res["y_pred"], labels=CATEGORY_ORDER)
        cm_df = pd.DataFrame(cm, index=CATEGORY_ORDER, columns=CATEGORY_ORDER) \
            .reset_index().melt(id_vars="index", var_name="Prediksi", value_name="n") \
            .rename(columns={"index": "Aktual"})
        base = alt.Chart(cm_df).encode(
            x=alt.X("Prediksi:N", sort=CATEGORY_ORDER),
            y=alt.Y("Aktual:N", sort=CATEGORY_ORDER))
        heat = base.mark_rect().encode(
            color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None))
        txt = base.mark_text(fontSize=16).encode(text="n:Q")
        g1.markdown("**Confusion Matrix (data test)**")
        g1.altair_chart((heat + txt).properties(height=300), use_container_width=True)
    else:
        avp = pd.DataFrame({"Aktual": ml_res["y_test"], "Prediksi": ml_res["y_pred"]})
        pts = alt.Chart(avp).mark_circle(opacity=0.6).encode(
            x=alt.X("Aktual:Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Prediksi:Q", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Aktual", "Prediksi"])
        line = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})) \
            .mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
        g1.markdown("**Aktual vs Prediksi (data test)** — makin nempel garis makin bagus")
        g1.altair_chart((pts + line).properties(height=300), use_container_width=True)

    if ml_res["importance"] is not None:
        imp = ml_res["importance"].reset_index()
        imp.columns = ["fitur", "importance"]
        g2.markdown("**Feature importance (Decision Tree)**")
        g2.altair_chart(alt.Chart(imp).mark_bar().encode(
            x="importance:Q", y=alt.Y("fitur:N", sort="-x")).properties(height=300),
            use_container_width=True)
    else:
        g2.markdown("**Cara baca**")
        g2.markdown(
            "- Metrik besar = **test**, angka kecil = **train**.\n"
            "- Train jauh lebih bagus dari test → **overfitting** (variance tinggi).\n"
            "- Train & test sama-sama jelek → **underfitting** (bias tinggi).\n"
            "- Klasifikasi: data Moderate jauh lebih banyak, jadi lihat **F1 macro**, "
            "jangan cuma accuracy.\n"
            "- Pilih *Decision Tree* untuk lihat fitur mana yang paling berpengaruh.")

    st.info("Catatan: label (skor & kategori) dibuat dari rumus HealthScore, "
            "jadi model ML di sini belajar meniru pola rumus itu. Wajar kalau "
            "performanya tinggi — ini dibahas sebagai keterbatasan di Evaluation.")

# ── TAB PERBANDINGAN MODEL ───────────────────
with tab_cmp:
    st.subheader("Model selection: bandingkan semua algoritma")
    st.caption(f"Task: **{task}** · hold-out {test_pct}% · {k}-fold CV · "
               "semua model sudah di-tuning dengan Grid Search")
    cmp = compare_models(df, task, test_pct / 100, k)
    main_metric = "Test R²" if task == "Regresi" else "Test F1 (macro)"
    cmp = cmp.sort_values(main_metric, ascending=False).reset_index(drop=True)
    st.dataframe(cmp.round(3), hide_index=True, use_container_width=True)
    st.altair_chart(alt.Chart(cmp).mark_bar().encode(
        x=alt.X(f"{main_metric}:Q"), y=alt.Y("Model:N", sort="-x"),
        tooltip=list(cmp.columns)), use_container_width=True)
    st.success(f"Model terbaik berdasarkan {main_metric}: **{cmp.loc[0, 'Model']}**")

# ── TAB 4: KALKULATOR ────────────────────────
with tab4:
    st.subheader("Hitung skor makananmu sendiri (per 100 g)")
    i1, i2, i3, i4 = st.columns(4)
    cal = i1.number_input("Kalori (kkal)", 0.0, 1000.0, 150.0)
    pro = i2.number_input("Protein (g)", 0.0, 100.0, 10.0)
    fat = i3.number_input("Lemak (g)", 0.0, 100.0, 5.0)
    carb = i4.number_input("Karbohidrat (g)", 0.0, 100.0, 20.0,
                           help="Tidak masuk rumus, tapi dipakai model ML sebagai fitur")
    one = pd.DataFrame({"proteins": [pro], "fat": [fat], "calories": [cal]})
    res = compute_scores(one, p_ref, f_ref, c_ref, w_p, w_f, w_c).iloc[0]
    r1, r2 = st.columns([1, 2])
    r1.metric("Health Score", f"{res['health_score']:.1f}", res["category"])
    r2.write(f"Protein score **{res['protein_score']:.0f}** · "
             f"Fat score **{res['fat_score']:.0f}** · "
             f"Calorie score **{res['calorie_score']:.0f}**")
    pct = (df["health_score"] < res["health_score"]).mean()
    r2.progress(float(pct), text=f"Lebih tinggi dari {pct:.0%} makanan di dataset")

    x_new = pd.DataFrame([[cal, pro, fat, carb]], columns=FEATURES)
    ml_pred = np.asarray(ml_res["model"].predict(x_new)).ravel()[0]
    ml_txt = f"{ml_pred:.1f}" if task == "Regresi" else ml_pred
    st.markdown(f"🤖 **Prediksi model ML** ({algo}, {task.lower()}): **{ml_txt}** "
                f"— bandingkan dengan hasil rumus di atas.")

# ── TAB 5: DATA ──────────────────────────────
with tab5:
    q = st.text_input("Cari nama makanan")
    view = df[df["name"].str.contains(q, case=False)] if q else df
    st.dataframe(view.drop(columns=["image"], errors="ignore"),
                 hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download hasil skoring (CSV)",
                       view.to_csv(index=False).encode("utf-8"),
                       "nutrition_scored.csv", "text/csv")
