"""Спільні дані й моделі сайту «Помічник адміністратора серверів».

Генератори даних і налаштування моделей перенесено з ноутбуків Kaggle
IT PZ1 (регресія), IT PZ2_2 (класифікація MLP), IT PZ3 (кластеризація DBSCAN);
зерно генератора = номер варіанта 3, як у ноутбуках.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

VARIANT = 3
RANDOM_STATE = VARIANT

# --------------------------------------------------------------------------------------------
# ПЗ2: класифікація технічного стану сервера за телеметрією (MLP)
# --------------------------------------------------------------------------------------------
SRV_COLS = ["cpu_%", "ram_%", "swap_%", "disk_latency_ms", "iops", "net_mbps",
            "packet_loss_%", "cpu_temp_C", "log_errors_5min", "response_ms"]
SRV_LABELS = {
    "cpu_%": "Завантаження CPU, %", "ram_%": "Використання RAM, %", "swap_%": "Використання swap, %",
    "disk_latency_ms": "Затримка диска, мс", "iops": "IOPS (операцій/с)", "net_mbps": "Мережевий трафік, Мбіт/с",
    "packet_loss_%": "Втрата пакетів, %", "cpu_temp_C": "Температура CPU, °C",
    "log_errors_5min": "Помилок у журналі за 5 хв", "response_ms": "Час відгуку сервісу, мс",
}
STATES = ["норма", "перевантаження", "передаварійний"]


def generate_server_states():
    """Синтетична телеметрія 1500 серверів (як у IT PZ2_2): 891/450/159 + 4% шуму розмітки."""
    rng = np.random.default_rng(RANDOM_STATE)

    def gen_state(n, state):
        if state == 0:
            cpu, ram = rng.normal(35, 15, n), rng.normal(50, 15, n); swap = rng.exponential(3, n)
            disk, temp, err, resp = rng.gamma(2, 3, n), rng.normal(52, 6, n), rng.poisson(1, n), rng.gamma(4, 30, n)
            loss = rng.exponential(0.1, n)
        elif state == 1:
            cpu, ram = rng.normal(80, 12, n), rng.normal(78, 12, n); swap = rng.exponential(15, n)
            disk, temp, err, resp = rng.gamma(3, 6, n), rng.normal(66, 7, n), rng.poisson(3, n), rng.gamma(5, 70, n)
            loss = rng.exponential(0.4, n)
        else:
            cpu, ram = rng.normal(65, 22, n), rng.normal(85, 10, n); swap = rng.exponential(35, n)
            disk, temp, err, resp = rng.gamma(4, 12, n), rng.normal(74, 8, n), rng.poisson(9, n), rng.gamma(5, 120, n)
            loss = rng.exponential(1.5, n)
        iops = rng.normal(1500, 500, n) + (disk * 20)
        net = rng.normal(300, 120, n) * (1 + 0.3 * (state == 1))
        return np.clip(np.c_[cpu, ram, swap, disk, iops, net, loss, temp, err, resp], 0, None)

    counts = {0: 900, 1: 450, 2: 150}
    X = np.vstack([gen_state(n, s) for s, n in counts.items()])
    y = np.concatenate([[s] * n for s, n in counts.items()])
    noise = rng.random(len(y)) < 0.04
    y[noise] = rng.integers(0, 3, noise.sum())
    df = pd.DataFrame(X, columns=SRV_COLS).round(2)
    df["state"] = y
    return df


@st.cache_resource(show_spinner="Навчання нейромережі (ПЗ2)…")
def server_state_model():
    df = generate_server_states()
    X_tr, X_te, y_tr, y_te = train_test_split(df[SRV_COLS].values, df.state.values, test_size=0.3,
                                              stratify=df.state.values, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(X_tr)
    # найкраща конфігурація з дослідження параметрів у IT PZ2_2
    mlp = MLPClassifier((150, 100, 50), activation="relu", solver="adam", alpha=1e-4, max_iter=3000,
                        early_stopping=True, random_state=1).fit(scaler.transform(X_tr), y_tr)
    p = mlp.predict(scaler.transform(X_te))
    metrics = {
        "train_acc": accuracy_score(y_tr, mlp.predict(scaler.transform(X_tr))),
        "test_acc": accuracy_score(y_te, p),
        "f1_macro": f1_score(y_te, p, average="macro"),
        "f1_per_class": f1_score(y_te, p, average=None),
        "cm": confusion_matrix(y_te, p),
    }
    return df, scaler, mlp, metrics


# --------------------------------------------------------------------------------------------
# ПЗ3: кластеризація добових профілів навантаження CPU (PCA + DBSCAN)
# --------------------------------------------------------------------------------------------
HOURS = [f"{i:02d}h" for i in range(24)]
KIND_UA = {"web": "Веб-сервери (денний пік)", "batch": "Пакетна обробка (нічні задачі)",
           "db": "Бази даних (рівномірно високе)", "idle": "Резерв / простій", "anomaly": "Аномалія"}
PZ3_EPS, PZ3_MIN_SAMPLES = 0.2, 5


def generate_load_profiles():
    """312 синтетичних добових профілів CPU (як у IT PZ3): 4 типи серверів + 12 аномальних."""
    rng = np.random.default_rng(RANDOM_STATE)
    h = np.arange(24)

    def profile(kind, n):
        if kind == "web":   base = 20 + 55 * np.exp(-((h - 14) / 4.0) ** 2)
        if kind == "batch": base = 15 + 70 * ((h >= 1) & (h <= 5))
        if kind == "db":    base = 60 + 8 * np.sin(h / 24 * 2 * np.pi)
        if kind == "idle":  base = 5 + 2 * np.sin(h / 24 * 2 * np.pi)
        return np.clip(base + rng.normal(0, 4, (n, 24)) + rng.normal(0, 4, (n, 1)), 0, 100)

    kinds = {"web": 120, "batch": 70, "db": 60, "idle": 50}
    P = np.vstack([profile(k, n) for k, n in kinds.items()])
    true_kind = np.concatenate([[k] * n for k, n in kinds.items()])
    anom = np.vstack([np.clip(95 + rng.normal(0, 3, (4, 24)), 0, 100),
                      rng.uniform(0, 100, (4, 24)),
                      np.clip(10 + 80 * (rng.random((4, 24)) > 0.7), 0, 100)])
    P = np.vstack([P, anom])
    true_kind = np.concatenate([true_kind, ["anomaly"] * len(anom)])
    servers = pd.DataFrame(P.round(1), columns=HOURS, index=[f"srv-{i:03d}" for i in range(len(P))])
    return servers, true_kind


@st.cache_resource(show_spinner="Кластеризація серверного парку (ПЗ3)…")
def load_profile_model():
    servers, true_kind = generate_load_profiles()
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(servers.values / 100.0)
    Z = pca.transform(servers.values / 100.0)
    db = DBSCAN(eps=PZ3_EPS, min_samples=PZ3_MIN_SAMPLES).fit(Z)
    labels = db.labels_
    # назва кластера = найчастіший справжній тип серверів у ньому
    names = {-1: KIND_UA["anomaly"]}
    for lab in sorted(set(labels) - {-1}):
        kinds, cnt = np.unique(true_kind[labels == lab], return_counts=True)
        names[lab] = KIND_UA[kinds[cnt.argmax()]]
    core_idx = db.core_sample_indices_
    nn = NearestNeighbors(n_neighbors=1).fit(Z[core_idx])
    km = KMeans(4, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)
    metrics = {"ari_dbscan": adjusted_rand_score(true_kind, labels), "ari_kmeans": adjusted_rand_score(true_kind, km),
               "explained": pca.explained_variance_ratio_,
               "anomalies_found": int(((labels == -1) & (true_kind == "anomaly")).sum()),
               "anomalies_total": int((true_kind == "anomaly").sum())}
    return servers, true_kind, pca, Z, labels, names, (nn, labels[core_idx]), metrics


def assign_profiles(profiles: pd.DataFrame):
    """Віднести нові сервери до кластерів еталонного парку: як у DBSCAN, сервер належить кластеру,
    якщо в радіусі eps від нього є ядрова точка цього кластера; інакше — аномалія (−1)."""
    _, _, pca, _, _, names, (nn, core_labels), _ = load_profile_model()
    Z = pca.transform(profiles.values / 100.0)
    dist, idx = nn.kneighbors(Z)
    labels = np.where(dist[:, 0] <= PZ3_EPS, core_labels[idx[:, 0]], -1)
    return Z, labels, dist[:, 0], names


# --------------------------------------------------------------------------------------------
# ПЗ1: регресія — прогноз часу усунення заявки / інциденту
# --------------------------------------------------------------------------------------------
CATEGORIES = ["Мережа", "Обладнання", "ПЗ", "Облікові записи", "Доступ"]
REG_NUM = ["priority", "n_messages", "queue_load", "engineer_exp", "n_attachments", "created_hour", "is_weekend"]


def generate_tickets():
    """100 синтетичних заявок (як у IT PZ1) з часом вирішення resolution_hours."""
    rng = np.random.default_rng(RANDOM_STATE)
    N = 100
    cat_base = {"Мережа": 6.0, "Обладнання": 9.0, "ПЗ": 5.0, "Облікові записи": 1.5, "Доступ": 2.5}
    df = pd.DataFrame({
        "priority": rng.choice([1, 2, 3, 4], N, p=[0.1, 0.25, 0.4, 0.25]),
        "category": rng.choice(np.array(CATEGORIES), N, p=[0.2, 0.2, 0.3, 0.15, 0.15]),
        "n_messages": rng.poisson(4, N) + 1,
        "queue_load": rng.integers(5, 80, N),
        "engineer_exp": np.round(rng.gamma(2.0, 2.0, N), 1),
        "n_attachments": rng.poisson(1.2, N),
        "created_hour": rng.integers(0, 24, N),
        "is_weekend": rng.choice([0, 1], N, p=[0.8, 0.2]),
    })
    off_hours = ((df.created_hour < 8) | (df.created_hour > 18)).astype(int)
    df["resolution_hours"] = (
        df.category.map(cat_base) + 2.2 * (df.priority - 1) + 0.9 * df.n_messages
        + 0.0015 * df.queue_load ** 2 - 3.0 * np.log1p(df.engineer_exp) + 0.6 * df.n_attachments
        + 3.5 * off_hours + 6.0 * df.is_weekend + rng.normal(0, 2.0, N)
    ).clip(lower=0.25).round(2)
    return df


def _prep(poly_degree=1):
    num = make_pipeline(StandardScaler()) if poly_degree == 1 else \
        make_pipeline(PolynomialFeatures(poly_degree, include_bias=False), StandardScaler())
    return ColumnTransformer([("num", num, REG_NUM),
                              ("cat", OneHotEncoder(drop="first"), ["category"])])


@st.cache_resource(show_spinner="Навчання регресійних моделей (ПЗ1)…")
def resolution_models():
    df = generate_tickets()
    X, y = df[REG_NUM + ["category"]], df["resolution_hours"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)
    candidates = {
        "Лінійна регресія": make_pipeline(_prep(), LinearRegression()),
        "Ridge α=1": make_pipeline(_prep(), Ridge(alpha=1)),
        "Lasso α=0.1": make_pipeline(_prep(), Lasso(alpha=0.1)),
        "Поліноміальна (2)": make_pipeline(_prep(2), LinearRegression()),
        "Поліноміальна (2) + ElasticNet": make_pipeline(_prep(2), ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000)),
    }
    rows, fitted = [], {}
    for name, m in candidates.items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        fitted[name] = m
        rows.append({"Модель": name, "R² train": r2_score(y_tr, m.predict(X_tr)), "R² test": r2_score(y_te, p),
                     "RMSE, год": np.sqrt(mean_squared_error(y_te, p)), "MAE, год": mean_absolute_error(y_te, p),
                     "R² CV(5)": cross_val_score(m, X, y, cv=5, scoring="r2").mean()})
    table = pd.DataFrame(rows).set_index("Модель").round(3)
    best = table["R² test"].idxmax()
    return df, fitted, table, best, (X_te, y_te)
