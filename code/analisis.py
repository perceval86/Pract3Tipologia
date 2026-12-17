"""
Práctica 3 - Tipología y ciclo de vida de los datos (UOC, M2.851)
Limpieza y análisis del dataset de los 200 juegos más vendidos de Steam (Práctica 1).

Uso (desde la raíz del repositorio):
    python code/analisis.py

Entrada : data/steam_juegos_original.csv
Salidas : data/steam_juegos_final.csv, figures/*.png, results/resultados.json
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid", font_scale=0.9)

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_ORIG = os.path.join(RAIZ, "data", "steam_juegos_original.csv")
RUTA_FINAL = os.path.join(RAIZ, "data", "steam_juegos_final.csv")
DIR_FIG = os.path.join(RAIZ, "figures")
DIR_RES = os.path.join(RAIZ, "results")
os.makedirs(DIR_FIG, exist_ok=True)
os.makedirs(DIR_RES, exist_ok=True)
R = {}  # resultados que se vuelcan a JSON para la memoria


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, nombre), dpi=130)
    plt.close()


# ---------------------------------------------------------------------------
# 1-2. Descripción, integración y selección
# ---------------------------------------------------------------------------
df0 = pd.read_csv(RUTA_ORIG)
R["original"] = {"filas": int(df0.shape[0]), "columnas": int(df0.shape[1])}
R["tipos_original"] = df0.dtypes.astype(str).value_counts().to_dict()
R["tipo_registro"] = df0["tipo"].value_counts().to_dict()

# Selección: solo juegos (los paquetes son bundles de varios juegos y mezclan
# precio/requisitos de varios productos), sin duplicados y sin columnas inútiles.
df = df0.copy()
df = df[df["tipo"] == "juego"].copy()
dup = df.duplicated(subset=["appid"]).sum()
df = df.drop_duplicates(subset=["appid"])
R["seleccion"] = {"paquetes_eliminados": int((df0["tipo"] != "juego").sum()),
                  "duplicados_appid": int(dup),
                  "filas_tras_seleccion": int(len(df))}

constantes = [c for c in df.columns if df[c].nunique(dropna=False) == 1]
R["seleccion"]["columnas_constantes"] = constantes
df = df.drop(columns=constantes + ["url", "tipo"])

# Resumen de rangos (apartado 2)
num_cols = ["precio_final", "precio_original", "descuento_pct", "porcentaje_positivas",
            "num_resenas", "metacritic", "num_idiomas", "ram_min_gb", "disco_min_gb",
            "posicion_ventas"]
resumen = df[num_cols].describe().T[["count", "min", "50%", "max"]].round(2)
resumen.columns = ["n_validos", "min", "mediana", "max"]
resumen.to_csv(os.path.join(DIR_RES, "resumen_numericas.csv"))
R["resumen_numericas"] = resumen.reset_index().rename(columns={"index": "variable"}).to_dict("records")

# ---------------------------------------------------------------------------
# 3.1 Datos perdidos y ceros
# ---------------------------------------------------------------------------
nulos = df.isna().sum()
nulos = nulos[nulos > 0].sort_values(ascending=False)
R["nulos_antes"] = nulos.to_dict()

plt.figure(figsize=(6.5, 3.2))
(nulos / len(df) * 100).sort_values().plot.barh(color="#3b6ea5")
plt.xlabel("% de valores perdidos")
plt.title("Valores perdidos por variable (antes de limpiar)")
guardar("01_nulos.png")

# Ceros: ¿indican pérdida de datos?
ceros = {c: int((df[c] == 0).sum()) for c in ["precio_final", "descuento_pct", "ram_min_gb", "disco_min_gb",
                                              "num_resenas", "num_idiomas"]}
R["ceros"] = ceros
gratis_ok = int(((df["precio_final"] == 0) == df["gratuito"]).sum())
R["ceros"]["precio0_coincide_con_gratuito"] = gratis_ok
# precio 0 <-> gratuito: legítimo (no hay pérdida). descuento 0 = sin oferta: legítimo.

# Coherencia
R["coherencia"] = {
    "precio_final_mayor_que_original": int((df["precio_final"] > df["precio_original"] + 0.005).sum()),
    "porcentaje_fuera_0_100": int(((df["porcentaje_positivas"] < 0) | (df["porcentaje_positivas"] > 100)).sum()),
}

# Incoherencias entre "gratuito" y el precio (3.4): juegos free-to-play cuyo precio recogido es el de un
# paquete/mejora de pago (p. ej. Counter-Strike 2) y un juego con precio 0 marcado como de pago.
# Se toma como criterio que gratuito <=> precio 0, y se corrige el precio o la marca.
inc_f2p = (df["gratuito"]) & (df["precio_final"] > 0)
inc_pago = (~df["gratuito"]) & (df["precio_final"] == 0)
R["correcciones_gratuito"] = {"f2p_con_precio": df.loc[inc_f2p, "titulo"].tolist(),
                              "precio0_no_gratuito": df.loc[inc_pago, "titulo"].tolist()}
df.loc[inc_f2p, ["precio_final", "precio_original", "descuento_pct"]] = 0
df.loc[inc_pago, "gratuito"] = True

# Fechas (texto en español -> datetime)
meses = {"ENE": 1, "FEB": 2, "MAR": 3, "ABR": 4, "MAY": 5, "JUN": 6,
         "JUL": 7, "AGO": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DIC": 12}


def parse_fecha(s):
    if pd.isna(s):
        return pd.NaT
    p = str(s).replace(".", "").split()
    try:
        if len(p) == 3:
            return pd.Timestamp(int(p[2]), meses[p[1].upper()[:3]], int(p[0]))
        if len(p) == 2:
            return pd.Timestamp(int(p[1]), meses[p[0].upper()[:3]], 1)
    except (KeyError, ValueError):
        pass
    return pd.NaT  # formatos como "2026" o "Próximamente" -> desconocido


df["fecha"] = df["fecha_lanzamiento"].map(parse_fecha)
f_ext = pd.Timestamp(df["fecha_extraccion"].iloc[0]) if "fecha_extraccion" in df else pd.Timestamp("2026-10-28")
R["fechas_no_parseadas"] = int(df["fecha"].isna().sum())
df["anio_lanzamiento"] = df["fecha"].dt.year
df["antiguedad_anios"] = ((f_ext - df["fecha"]).dt.days / 365.25).clip(lower=0)

# Variables derivadas de columnas multivalor (separadas por "|")
df["n_generos"] = df["generos"].fillna("").map(lambda s: len([x for x in s.split("|") if x]))
df["n_etiquetas"] = df["etiquetas"].fillna("").map(lambda s: len([x for x in s.split("|") if x]))
top_gen = ["Acción", "Aventura", "Simuladores", "Indie", "Rol", "Estrategia"]
for g in top_gen:
    df["gen_" + g.lower()] = df["generos"].fillna("").map(lambda s, g=g: int(g in s.split("|")))
df["multijugador"] = df["caracteristicas"].fillna("").str.contains("Multijugador|Cooperativo|JcJ", regex=True).astype(int)
df["franquicia"] = df["franquicia"].fillna("Sin franquicia")      # NaN legítimo: no pertenece a ninguna
df["tiene_metacritic"] = df["metacritic"].notna().astype(int)

# Valores perdidos tras la selección
nulos2 = df[["porcentaje_positivas", "num_resenas", "valoracion", "metacritic", "ram_min_gb",
             "disco_min_gb", "num_idiomas", "generos", "desarrollador", "fecha"]].isna().sum()
R["nulos_tras_seleccion"] = nulos2.to_dict()

# a) Variable objetivo y reseñas: no se imputan (son el resultado que queremos explicar y su
#    ausencia indica juegos recién salidos sin reseñas suficientes). Se separan.
sin_resenas = df["porcentaje_positivas"].isna()
R["sin_resenas"] = {"n": int(sin_resenas.sum()),
                    "titulos": df.loc[sin_resenas, "titulo"].tolist()}
df_ant_imput = df.copy()

# b) metacritic (>65 % perdido): no se imputa, se conserva la bandera "tiene_metacritic".
R["metacritic_pct_nulos"] = round(float(df["metacritic"].isna().mean() * 100), 1)
df = df.drop(columns=["metacritic"])

# c) ram_min_gb y disco_min_gb: imputación multivariante tipo missForest
#    (IterativeImputer con bosques aleatorios).
cols_imp = ["ram_min_gb", "disco_min_gb", "precio_final", "num_idiomas", "antiguedad_anios",
            "n_generos", "gratuito", "mac", "linux", "multijugador"]
base = df[cols_imp].astype(float)
imp = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=2),
                       max_iter=5, random_state=SEED)
imputado = pd.DataFrame(imp.fit_transform(base), columns=cols_imp, index=df.index)
R["imputacion"] = {
    "ram_imputados": int(df["ram_min_gb"].isna().sum()),
    "disco_imputados": int(df["disco_min_gb"].isna().sum()),
    "media_disco_antes": round(float(df["disco_min_gb"].mean()), 2),
    "media_disco_despues": round(float(imputado["disco_min_gb"].mean()), 2),
    "mediana_ram_antes": float(df["ram_min_gb"].median()),
    "mediana_ram_despues": float(imputado["ram_min_gb"].median()),
}
df["ram_imputada"] = df["ram_min_gb"].isna().astype(int)
df["disco_imputado"] = df["disco_min_gb"].isna().astype(int)
for c in ["ram_min_gb", "disco_min_gb"]:
    df[c] = imputado[c].round(2)
# Resto de perdidos mínimos (desarrollador, fecha...) se rellenan con etiqueta/mediana
df["num_idiomas"] = df["num_idiomas"].fillna(df["num_idiomas"].median())
df["antiguedad_anios"] = df["antiguedad_anios"].fillna(df["antiguedad_anios"].median())
df["anio_lanzamiento"] = df["anio_lanzamiento"].fillna(df["anio_lanzamiento"].median())
for c in ["desarrollador", "editor", "generos", "etiquetas"]:
    df[c] = df[c].fillna("Desconocido")

# ---------------------------------------------------------------------------
# 3.2 Tipos de datos
# ---------------------------------------------------------------------------
orden_val = ["Mayormente negativas", "Variadas", "Mayormente positivas", "Positivas",
             "Muy positivas", "Extremadamente positivas"]
df["valoracion"] = pd.Categorical(df["valoracion"], categories=orden_val, ordered=True)
for c in ["gratuito", "mac", "linux", "acceso_anticipado", "contenido_adulto", "usa_ia"]:
    df[c] = df[c].astype(int)
df["appid"] = df["appid"].astype(str)
df["num_idiomas"] = df["num_idiomas"].round().astype(int)
df["posicion_ventas"] = df["posicion_ventas"].astype(int)
R["tipos_final"] = df.dtypes.astype(str).value_counts().to_dict()

# ---------------------------------------------------------------------------
# 3.3 Valores extremos
# ---------------------------------------------------------------------------
vars_out = ["precio_final", "num_resenas", "disco_min_gb", "ram_min_gb", "num_idiomas", "porcentaje_positivas"]
out = {}
for c in vars_out:
    s = df[c].dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = np.abs(stats.zscore(s))
    out[c] = {"iqr_n": int(((s < lo) | (s > hi)).sum()), "z3_n": int((z > 3).sum()),
              "max": float(s.max()), "mediana": float(s.median())}
R["outliers"] = out

fig, ax = plt.subplots(1, 3, figsize=(9, 3))
for a, c in zip(ax, ["num_resenas", "disco_min_gb", "precio_final"]):
    sns.boxplot(y=df[c], ax=a, color="#9ecae1")
    a.set_title(c)
    a.set_ylabel("")
plt.suptitle("Valores extremos (antes del tratamiento)", y=1.02)
guardar("02_boxplots_antes.png")

# Tratamiento: los extremos son legítimos (superéxitos con cientos de miles de reseñas, juegos de
# >100 GB). No se eliminan; se reduce su influencia con log1p (num_resenas) y se conserva el
# valor original. No se hace winsorización para no alterar valores reales.
df["log_resenas"] = np.log1p(df["num_resenas"])
sk_antes = float(stats.skew(df["num_resenas"].dropna()))
sk_desp = float(stats.skew(df["log_resenas"].dropna()))
R["transformacion"] = {"skew_resenas_antes": round(sk_antes, 2), "skew_log_resenas": round(sk_desp, 2)}

fig, ax = plt.subplots(1, 2, figsize=(8, 3))
sns.histplot(df["num_resenas"].dropna(), bins=30, ax=ax[0], color="#fc9272")
ax[0].set_title("num_resenas")
sns.histplot(df["log_resenas"].dropna(), bins=20, ax=ax[1], color="#74c476")
ax[1].set_title("log(1 + num_resenas)")
guardar("03_log_resenas.png")

# ---------------------------------------------------------------------------
# 3.4 Otras limpiezas: ya aplicadas (duplicados, paquetes, constantes, fechas, multivalor).
# Comprobación final
# ---------------------------------------------------------------------------
R["nulos_despues"] = {k: int(v) for k, v in df.drop(columns=["fecha", "valoracion", "porcentaje_positivas",
                                                              "num_resenas", "log_resenas"]).isna().sum().items() if v > 0}

# Dataset para análisis: solo juegos con valoración
dfa = df[df["porcentaje_positivas"].notna()].copy().reset_index(drop=True)
R["n_analisis"] = int(len(dfa))
R["descriptivos_objetivo"] = dfa["porcentaje_positivas"].describe().round(2).to_dict()
R["valoracion_conteo"] = dfa["valoracion"].value_counts().reindex(orden_val).to_dict()

# ---------------------------------------------------------------------------
# 5. Gráficas descriptivas tras la limpieza
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
sns.histplot(dfa["porcentaje_positivas"], bins=20, ax=ax[0], color="#6baed6")
ax[0].set_title("% de reseñas positivas")
sns.countplot(y=dfa["valoracion"], ax=ax[1], color="#6baed6")
ax[1].set_title("Valoración de Steam"); ax[1].set_ylabel("")
sns.histplot(dfa["precio_final"], bins=20, ax=ax[2], color="#6baed6")
ax[2].set_title("Precio final (€)")
guardar("04_distribuciones.png")

fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
gen_counts = df["generos"].str.split("|").explode().value_counts().head(10)
gen_counts.sort_values().plot.barh(ax=ax[0], color="#6baed6")
ax[0].set_title("Géneros más frecuentes")
plat = pd.Series({"Windows": len(df), "Mac": int(df["mac"].sum()), "Linux": int(df["linux"].sum())})
plat.plot.bar(ax=ax[1], color="#6baed6", rot=0)
ax[1].set_title("Plataformas")
guardar("05_generos_plataformas.png")

cols_corr = ["porcentaje_positivas", "precio_final", "descuento_pct", "log_resenas", "num_idiomas",
             "ram_min_gb", "disco_min_gb", "antiguedad_anios", "n_generos", "posicion_ventas"]
corr = dfa[cols_corr].corr(method="spearman")
plt.figure(figsize=(6.4, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, annot_kws={"size": 7}, cbar_kws={"shrink": .7})
plt.title("Correlación de Spearman")
guardar("06_correlaciones.png")
R["corr_objetivo"] = corr["porcentaje_positivas"].drop("porcentaje_positivas").round(2).to_dict()

# ---------------------------------------------------------------------------
# 4.2 Contraste de hipótesis: ¿difiere el % de reseñas positivas entre juegos gratuitos y de pago?
# ---------------------------------------------------------------------------
g1 = dfa.loc[dfa["gratuito"] == 1, "porcentaje_positivas"]
g0 = dfa.loc[dfa["gratuito"] == 0, "porcentaje_positivas"]
sw1, sw0 = stats.shapiro(g1), stats.shapiro(g0)
lev = stats.levene(g1, g0, center="median")
fl = stats.fligner(g1, g0)
mw = stats.mannwhitneyu(g1, g0, alternative="two-sided")
tt = stats.ttest_ind(g1, g0, equal_var=False)
n1, n0 = len(g1), len(g0)
# tamaño del efecto: correlación biserial de rangos
r_rb = 1 - 2 * mw.statistic / (n1 * n0)
pago = dfa[dfa["gratuito"] == 0]
sp = stats.spearmanr(pago["precio_final"], pago["porcentaje_positivas"])  # solo juegos de pago
R["contraste"] = {
    "n_gratuitos": n1, "n_pago": n0,
    "media_gratuitos": round(float(g1.mean()), 2), "media_pago": round(float(g0.mean()), 2),
    "mediana_gratuitos": float(g1.median()), "mediana_pago": float(g0.median()),
    "shapiro_gratuitos_p": float(sw1.pvalue), "shapiro_pago_p": float(sw0.pvalue),
    "levene_p": float(lev.pvalue), "fligner_p": float(fl.pvalue),
    "mannwhitney_U": float(mw.statistic), "mannwhitney_p": float(mw.pvalue),
    "welch_t": float(tt.statistic), "welch_p": float(tt.pvalue),
    "efecto_rango_biserial": round(float(r_rb), 3),
    "spearman_precio_rho": round(float(sp.statistic), 3), "spearman_precio_p": float(sp.pvalue),
}

fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
sns.boxplot(x=dfa["gratuito"].map({0: "De pago", 1: "Gratuito"}), y=dfa["porcentaje_positivas"], ax=ax[0],
            palette=["#6baed6", "#fd8d3c"])
ax[0].set_xlabel(""); ax[0].set_title("% positivas: gratuito vs pago")
stats.probplot(g0, plot=ax[1]); ax[1].set_title("Q-Q juegos de pago")
stats.probplot(g1, plot=ax[2]); ax[2].set_title("Q-Q juegos gratuitos")
guardar("07_contraste.png")

# ---------------------------------------------------------------------------
# 4.1 Modelo supervisado: clasificar juegos "muy bien valorados" (>= mediana)
# ---------------------------------------------------------------------------
umbral = float(dfa["porcentaje_positivas"].median())
dfa["muy_valorado"] = (dfa["porcentaje_positivas"] >= umbral).astype(int)
R["supervisado"] = {"umbral_mediana": umbral, "prop_positivos": round(float(dfa["muy_valorado"].mean()), 3)}

feats = ["precio_final", "gratuito", "descuento_pct", "log_resenas", "num_idiomas", "ram_min_gb",
         "disco_min_gb", "mac", "linux", "acceso_anticipado", "contenido_adulto", "usa_ia",
         "antiguedad_anios", "n_generos", "n_etiquetas", "multijugador", "tiene_metacritic",
         "posicion_ventas"] + ["gen_" + g.lower() for g in top_gen]
X, y = dfa[feats], dfa["muy_valorado"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=1 / 3, stratify=y, random_state=SEED)
R["supervisado"]["train"], R["supervisado"]["test"] = int(len(Xtr)), int(len(Xte))
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)

modelos = {
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
    "Random forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=2),
}
res_m = {}
for nombre, m in modelos.items():
    cv_acc = cross_val_score(m, Xtr, ytr, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(m, Xtr, ytr, cv=cv, scoring="roc_auc")
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    res_m[nombre] = {
        "cv10_acc": round(float(cv_acc.mean()), 3), "cv10_acc_sd": round(float(cv_acc.std()), 3),
        "cv10_auc": round(float(cv_auc.mean()), 3),
        "test_acc": round(float((tp + tn) / len(yte)), 3),
        "sensibilidad": round(float(tp / (tp + fn)), 3), "especificidad": round(float(tn / (tn + fp)), 3),
        "precision": round(float(tp / (tp + fp)), 3) if tp + fp else None,
        "test_auc": round(float(roc_auc_score(yte, p)), 3),
        "matriz": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
    }
R["supervisado"]["modelos"] = res_m

rf = modelos["Random forest"]
imp_rf = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
R["supervisado"]["importancias_top8"] = imp_rf.head(8).round(3).to_dict()
lr = modelos["Regresión logística"]
coef = pd.Series(lr[-1].coef_[0], index=feats).sort_values()
R["supervisado"]["coef_lr_extremos"] = pd.concat([coef.head(3), coef.tail(3)]).round(2).to_dict()

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
cm = confusion_matrix(yte, rf.predict(Xte))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[0],
            xticklabels=["Pred. no", "Pred. sí"], yticklabels=["Real no", "Real sí"])
ax[0].set_title("Matriz de confusión (RF, test)")
for nombre, m in modelos.items():
    fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1])
    ax[1].plot(fpr, tpr, label=f"{nombre} (AUC={res_m[nombre]['test_auc']})")
ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
ax[1].set_xlabel("1 - especificidad"); ax[1].set_ylabel("sensibilidad"); ax[1].legend(fontsize=7)
ax[1].set_title("Curvas ROC")
imp_rf.head(8).sort_values().plot.barh(ax=ax[2], color="#6baed6")
ax[2].set_title("Importancia de variables (RF)")
guardar("08_supervisado.png")

# ---------------------------------------------------------------------------
# 4.1 Modelo no supervisado: k-means sobre variables numéricas estandarizadas
# ---------------------------------------------------------------------------
cl_vars = ["precio_final", "log_resenas", "porcentaje_positivas", "num_idiomas", "ram_min_gb",
           "disco_min_gb", "antiguedad_anios"]
Z = StandardScaler().fit_transform(dfa[cl_vars])
sil = {}
for k in range(2, 8):
    lab = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z)
    sil[k] = round(float(silhouette_score(Z, lab)), 3)
R["no_supervisado"] = {"silhouette": sil}
k_opt = 3  # la silueta es casi idéntica para k=2..5 (~0.22): se fija k=3 por interpretabilidad
km = KMeans(n_clusters=k_opt, n_init=50, random_state=SEED).fit(Z)
dfa["cluster"] = km.labels_ + 1
R["no_supervisado"]["k"] = k_opt
R["no_supervisado"]["silhouette_k"] = sil[k_opt]
perfil = dfa.groupby("cluster")[cl_vars + ["gratuito"]].mean().round(2)
perfil["n"] = dfa["cluster"].value_counts().sort_index()
R["no_supervisado"]["perfil"] = perfil.reset_index().to_dict("records")
R["no_supervisado"]["gratuito_por_cluster"] = dfa.groupby("cluster")["gratuito"].sum().to_dict()

pca = PCA(n_components=2, random_state=SEED).fit(Z)
P = pca.transform(Z)
R["no_supervisado"]["pca_var"] = [round(float(v), 3) for v in pca.explained_variance_ratio_]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(list(sil.keys()), list(sil.values()), "o-")
ax[0].set_xlabel("k"); ax[0].set_ylabel("silueta media"); ax[0].set_title("Elección de k")
sc = ax[1].scatter(P[:, 0], P[:, 1], c=dfa["cluster"], cmap="Set1", s=18)
ax[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
ax[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax[1].set_title("k-means (k=3) sobre componentes principales")
ax[1].legend(*sc.legend_elements(), title="Clúster", fontsize=7)
guardar("09_clustering.png")

# ---------------------------------------------------------------------------
# Salida
# ---------------------------------------------------------------------------
final = df.merge(dfa[["appid", "muy_valorado", "cluster"]], on="appid", how="left")
final["fecha"] = final["fecha"].dt.strftime("%Y-%m-%d")
final.to_csv(RUTA_FINAL, index=False, encoding="utf-8")
R["final"] = {"filas": int(final.shape[0]), "columnas": int(final.shape[1])}

with open(os.path.join(DIR_RES, "resultados.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
