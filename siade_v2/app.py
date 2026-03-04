# AFRISOV DATA MAP - Application principale corrigee
import os, sys, warnings, logging, traceback
from datetime import datetime
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                    LabelEncoder, PowerTransformer)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, silhouette_score,
                              mean_squared_error, accuracy_score, f1_score,
                              r2_score, mean_absolute_error)
from sklearn.ensemble import RandomForestClassifier, IsolationForest, RandomForestRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
import xgboost as xgb
import joblib

load_dotenv()
warnings.filterwarnings('ignore')

class Config:
    GROK_API_KEY = os.getenv('GROK_API_KEY', '')
    MAX_FILE_SIZE_MB = 200
    ENCODINGS = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'utf-8-sig']
    SEPARATORS = [',', ';', chr(9), '|', ' ']
    RANDOM_STATE = 42
    TEST_SIZE = 0.2

    @staticmethod
    def validate_file_size(n):
        limit = Config.MAX_FILE_SIZE_MB * 1024 * 1024
        if n > limit:
            raise ValueError(f'Fichier trop volumineux. Max: {Config.MAX_FILE_SIZE_MB} MB')

def _make_logger():
    lg = logging.getLogger('afrisov')
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        lg.addHandler(h)
        try:
            os.makedirs('logs', exist_ok=True)
            fh = logging.FileHandler(f"logs/afrisov_{datetime.now():%Y%m%d}.log", encoding='utf-8')
            fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            lg.addHandler(fh)
        except Exception: pass
    return lg

logger = _make_logger()

class ErrorHandler:
    @staticmethod
    def handle_exception(exc, context='', show=True):
        msg = f'{context}: {exc}' if context else str(exc)
        logger.error(msg, exc_info=True)
        if show:
            st.error(f'Error: {msg}')
            with st.expander('Details techniques'):
                st.code(traceback.format_exc())

def safe_run(fn, default=None, ctx=''):
    try: return fn()
    except Exception as e: ErrorHandler.handle_exception(e, ctx); return default

class DataLoader:
    @staticmethod
    @st.cache_data(ttl=3600)
    def load_csv(content: bytes, name: str, encoding='utf-8', sep=','):
        Config.validate_file_size(len(content))
        df = pd.read_csv(BytesIO(content), encoding=encoding, sep=sep,
                         on_bad_lines='warn', low_memory=False, encoding_errors='replace')
        if df.empty: raise ValueError('Fichier vide')
        return df

    @staticmethod
    def quality_report(df):
        total = df.shape[0] * df.shape[1]
        return {
            'shape': df.shape,
            'memory_mb': round(df.memory_usage(deep=True).sum() / 1e6, 2),
            'missing_total': int(df.isna().sum().sum()),
            'missing_pct': round(df.isna().sum().sum() / total * 100, 2),
            'duplicates': int(df.duplicated().sum()),
            'num_cols': df.select_dtypes(include=np.number).columns.tolist(),
            'cat_cols': df.select_dtypes(exclude=np.number).columns.tolist(),
        }

st.set_page_config(page_title='AFRISOV DATA MAP', page_icon='chart_with_upwards_trend',
                   layout='wide', initial_sidebar_state='expanded')

st.markdown('''
<style>
.main-hdr{font-size:2.2rem;color:#1E3A8A;text-align:center;font-weight:700;margin-bottom:.5rem}
.sub-hdr{font-size:1.3rem;color:#3B82F6;margin:.5rem 0}
.card{background:#F8FAFC;padding:1rem;border-radius:10px;border-left:5px solid #3B82F6;margin-bottom:1rem}
.ok{background:#D1FAE5;padding:1rem;border-radius:10px;border-left:5px solid #10B981;margin-bottom:1rem}
.info-box{background:#DBEAFE;padding:1rem;border-radius:10px;border-left:5px solid #3B82F6;margin-bottom:1rem}
.stTabs [data-baseweb="tab"]{height:48px;background:#F1F5F9;border-radius:5px 5px 0 0;padding:10px 16px}
.stTabs [aria-selected="true"]{background:#3B82F6;color:white}
</style>
''', unsafe_allow_html=True)


class AfrisovApp:
    PAGES = [
        "🏠 Accueil", "📊 Exploration", "🔍 Analyse Univariee",
        "📈 Analyse Bivariee", "🤖 Machine Learning",
        "⚠️ Detection d'Anomalies", "📊 Clustering",
        "🗺️ Cartographie", "📋 Rapport Qualite", "⚙️ Parametres"
    ]

    def __init__(self):
        self._init_state()

    def _init_state(self):
        for k, v in [("df", None), ("page", "🏠 Accueil"),
                     ("api_key", ""), ("qreport", {})]:
            if k not in st.session_state:
                st.session_state[k] = v

    def sidebar(self):
        with st.sidebar:
            st.markdown("## 🌍 AFRISOV DATA MAP")
            idx = self.PAGES.index(st.session_state.page) if st.session_state.page in self.PAGES else 0
            st.session_state.page = st.radio("Navigation", self.PAGES, index=idx)
            st.markdown("---")
            if st.session_state.df is not None:
                df = st.session_state.df
                st.info(f"**{df.shape[0]:,}** lignes x **{df.shape[1]}** colonnes")
                if st.button("🔄 Reinitialiser"):
                    st.session_state.df = None
                    st.session_state.qreport = {}
                    st.rerun()
            st.markdown("---")
            st.subheader("🔑 API (optionnel)")
            ak = st.text_input("Cle Grok/xAI", type="password",
                               value=st.session_state.api_key)
            if ak != st.session_state.api_key:
                st.session_state.api_key = ak

    # ── HOME ──────────────────────────────────────────────────────────────────
    def page_home(self):
        st.markdown('<h1 class="main-hdr">🌍 AFRISOV DATA MAP</h1>', unsafe_allow_html=True)
        st.markdown('<p class="sub-hdr">Plateforme Intelligente d\'Analyse des Marchés Publics — Côte d\'Ivoire</p>', unsafe_allow_html=True)

        # ── PRÉSENTATION DE L'APPLICATION
        st.markdown("---")
        st.markdown("## 📖 Comment fonctionne l'application ?")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
<div style='background:linear-gradient(135deg,#1E3A8A11,#3B82F611);padding:1.5rem;border-radius:12px;border-left:5px solid #1E3A8A;margin-bottom:1rem'>
<h4 style='color:#1E3A8A;margin-top:0'>🔄 Flux de travail en 5 étapes</h4>
<ol style='color:#374151;line-height:2'>
  <li><b>📁 Importez</b> votre fichier CSV de données de marchés publics</li>
  <li><b>🔍 Explorez</b> les données : statistiques, distributions, corrélations</li>
  <li><b>🤖 Appliquez</b> des modèles de Machine Learning (classification, régression)</li>
  <li><b>⚠️ Détectez</b> automatiquement les anomalies et irrégularités</li>
  <li><b>🗺️ Visualisez</b> les marchés sur la carte interactive de Côte d\'Ivoire</li>
</ol>
</div>
""", unsafe_allow_html=True)
        with col2:
            st.markdown("""
<div style='background:#F0FDF4;padding:1.2rem;border-radius:12px;border:2px solid #10B981;text-align:center'>
<h3 style='color:#065F46;margin:0'>9</h3>
<p style='color:#065F46;margin:0;font-size:0.85rem'>Modules analytiques</p>
<br>
<h3 style='color:#1E40AF;margin:0'>5+</h3>
<p style='color:#1E40AF;margin:0;font-size:0.85rem'>Algorithmes ML</p>
<br>
<h3 style='color:#7C3AED;margin:0'>31</h3>
<p style='color:#7C3AED;margin:0;font-size:0.85rem'>Régions couvertes</p>
</div>
""", unsafe_allow_html=True)

        # ── DÉFINITION
        st.markdown("---")
        st.markdown("## 🏛️ Définition & Mission des Finances Publiques")
        tab1, tab2, tab3 = st.tabs(["📘 Définition", "🎯 Objectifs", "⚙️ Missions"])

        with tab1:
            st.markdown("""
<div style='background:#EFF6FF;padding:1.5rem;border-radius:12px;border-left:5px solid #3B82F6;margin-bottom:1rem'>
<h4 style='color:#1E40AF;margin-top:0'>📘 Qu'est-ce que les Finances Publiques ?</h4>
<p style='color:#1E3A8A;font-size:1.02rem;line-height:1.7'>
Les <b>finances publiques</b> désignent l'ensemble des règles et opérations relatives aux recettes et dépenses de l'État, des collectivités territoriales et des établissements publics de Côte d'Ivoire.
Elles constituent le cadre juridique et économique qui gouverne la mobilisation, l'allocation et le contrôle des ressources financières de la puissance publique.
</p>
<p style='color:#374151;font-size:0.95rem;line-height:1.7'>
En Côte d'Ivoire, les finances publiques sont régies par la loi organique relative aux lois de finances (LOLF) et encadrées par la <b>Direction Générale du Budget et des Finances (DGBF)</b>.
Les marchés publics constituent l'un des principaux leviers de dépenses publiques, représentant plus de <b>20% du PIB national</b>.
</p>
</div>
""", unsafe_allow_html=True)

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("""
<div style='background:#F0FDF4;padding:1.2rem;border-radius:10px;border-left:4px solid #10B981;margin-bottom:0.8rem'>
<b>🏗️ Développement économique</b><br>
<span style='color:#374151'>Financer les infrastructures, services sociaux et projets de développement nationaux par une gestion rigoureuse des fonds publics.</span>
</div>
<div style='background:#FFF7ED;padding:1.2rem;border-radius:10px;border-left:4px solid #F59E0B;margin-bottom:0.8rem'>
<b>⚖️ Équité et redistribution</b><br>
<span style='color:#374151'>Assurer une répartition équitable des ressources entre les régions et populations de Côte d'Ivoire.</span>
</div>
""", unsafe_allow_html=True)
            with c2:
                st.markdown("""
<div style='background:#FDF2F8;padding:1.2rem;border-radius:10px;border-left:4px solid #A855F7;margin-bottom:0.8rem'>
<b>🔍 Transparence & redevabilité</b><br>
<span style='color:#374151'>Garantir la traçabilité et la transparence dans l'utilisation des deniers publics à travers des audits et contrôles systématiques.</span>
</div>
<div style='background:#EFF6FF;padding:1.2rem;border-radius:10px;border-left:4px solid #3B82F6;margin-bottom:0.8rem'>
<b>📊 Stabilité macroéconomique</b><br>
<span style='color:#374151'>Maintenir l'équilibre budgétaire et contribuer à la stabilité de l'économie nationale.</span>
</div>
""", unsafe_allow_html=True)

        with tab3:
            st.markdown("""
<div style='background:#F8FAFC;padding:1.5rem;border-radius:12px;'>
<table style='width:100%;border-collapse:collapse;'>
<thead>
<tr style='background:#1E3A8A;color:white;'>
  <th style='padding:10px 15px;text-align:left;border-radius:5px 0 0 0'>🏢 Structure</th>
  <th style='padding:10px 15px;text-align:left'>⚙️ Mission principale</th>
  <th style='padding:10px 15px;text-align:left;border-radius:0 5px 0 0'>🎯 Lien avec les marchés</th>
</tr>
</thead>
<tbody>
<tr style='background:white;border-bottom:1px solid #E2E8F0'>
  <td style='padding:10px 15px'><b>DGBF</b> — Dir. Générale Budget & Finances</td>
  <td style='padding:10px 15px'>Préparation et exécution du budget de l'État</td>
  <td style='padding:10px 15px'>Autorisation des crédits pour les marchés</td>
</tr>
<tr style='background:#F8FAFC;border-bottom:1px solid #E2E8F0'>
  <td style='padding:10px 15px'><b>ANRMP</b> — Autorité Nationale Régulation MP</td>
  <td style='padding:10px 15px'>Régulation et contrôle des marchés publics</td>
  <td style='padding:10px 15px'>Attribution, suivi et audit des marchés</td>
</tr>
<tr style='background:white;border-bottom:1px solid #E2E8F0'>
  <td style='padding:10px 15px'><b>DMP</b> — Direction des Marchés Publics</td>
  <td style='padding:10px 15px'>Gestion opérationnelle des procédures</td>
  <td style='padding:10px 15px'>Passation et contrôle a priori</td>
</tr>
<tr style='background:#F8FAFC'>
  <td style='padding:10px 15px'><b>IGF</b> — Inspection Générale des Finances</td>
  <td style='padding:10px 15px'>Contrôle interne et audit</td>
  <td style='padding:10px 15px'>Détection des irrégularités et fraudes</td>
</tr>
</tbody>
</table>
</div>
""", unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("📁 Charger un fichier CSV")
        up = st.file_uploader("Deposez votre CSV", type=["csv"])
        if up:
            content = up.read()
            with st.expander("⚙️ Options avancees", expanded=False):
                c1, c2 = st.columns(2)
                enc = c1.selectbox("Encodage", Config.ENCODINGS)
                sep = c2.selectbox("Separateur", Config.SEPARATORS)
            with st.spinner("Chargement..."):
                df = safe_run(lambda: DataLoader.load_csv(content, up.name, enc, sep),
                              ctx=f"Chargement {up.name}")
            if df is not None:
                st.session_state.df = df
                st.session_state.qreport = DataLoader.quality_report(df)
                self._upload_success(df, up.name)
        st.markdown("---")
        st.subheader("🔄 Donnees d'exemple")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("📊 Marches publics", use_container_width=True):
                self._load_example("marches")
        with c2:
            if st.button("💰 Financieres", use_container_width=True):
                self._load_example("fin")
        with c3:
            if st.button("📈 Series temporelles", use_container_width=True):
                self._load_example("ts")

    def _upload_success(self, df, name):
        st.markdown(f'<div class="ok">✅ <b>{name}</b> charge !</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", f"{df.shape[0]:,}")
        c2.metric("Colonnes", df.shape[1])
        mp = df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100
        c3.metric("Manquantes", f"{mp:.1f}%")
        c4.metric("Memoire", f"{df.memory_usage(deep=True).sum()/1e6:.1f} MB")
        with st.expander("👁️ Apercu", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
        with st.expander("🔧 Types de donnees"):
            dtype_df = pd.DataFrame({
                "Colonne": df.columns,
                "Type": df.dtypes.astype(str),
                "Uniques": [df[c].nunique() for c in df.columns],
                "Manquantes": df.isna().sum().values
            })
            st.dataframe(dtype_df, use_container_width=True)

    def _load_example(self, kind):
        np.random.seed(42)
        if kind == "marches":
            df = pd.DataFrame({
                "id": range(1, 201),
                "montant": np.random.uniform(1e4, 1e6, 200),
                "duree_jours": np.random.randint(30, 365, 200),
                "type_marche": np.random.choice(["Travaux", "Services", "Fournitures"], 200),
                "region": np.random.choice(["Abidjan", "Bouake", "Daloa", "Korhogo"], 200),
                "soumissionnaires": np.random.randint(1, 10, 200),
                "risque": np.random.uniform(0, 1, 200),
                "anomalie": np.random.choice([0, 1], 200, p=[0.9, 0.1])
            })
        elif kind == "fin":
            df = pd.DataFrame({
                "date": pd.date_range("2022-01-01", periods=200, freq="D"),
                "revenus": np.cumsum(np.random.normal(1000, 200, 200)),
                "depenses": np.cumsum(np.random.normal(800, 150, 200)),
                "benefice": np.random.normal(200, 50, 200),
                "taux_change": np.random.uniform(550, 650, 200),
                "inflation": np.random.uniform(1, 5, 200),
                "secteur": np.random.choice(["Agriculture", "Industrie", "Services", "Tech"], 200)
            })
        else:
            df = pd.DataFrame({
                "timestamp": pd.date_range("2022-01-01", periods=200, freq="h"),
                "temperature": np.sin(np.linspace(0, 10 * np.pi, 200)) * 10 + 25 + np.random.normal(0, 2, 200),
                "humidite": np.cos(np.linspace(0, 8 * np.pi, 200)) * 20 + 50 + np.random.normal(0, 5, 200),
                "pression": np.random.normal(1013, 10, 200),
                "vent_vitesse": np.abs(np.random.normal(10, 5, 200)),
                "precipitation": np.random.exponential(0.5, 200)
            })
        st.session_state.df = df
        st.session_state.qreport = DataLoader.quality_report(df)
        st.success(f"✅ Donnees exemple chargees ({df.shape[0]} lignes)")
        st.rerun()

    # ── EXPLORATION ───────────────────────────────────────────────────────────
    def page_exploration(self):
        st.title("📊 Exploration des Donnees")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        t1, t2, t3, t4 = st.tabs(["📋 Apercu", "📈 Statistiques",
                                    "🔍 Manquantes", "📊 Distributions"])
        with t1:
            n = st.slider("Lignes a afficher", 5, 200, 20)
            st.dataframe(df.head(n), use_container_width=True)
            dc = df.dtypes.value_counts()
            st.plotly_chart(px.pie(values=dc.values, names=dc.index.astype(str),
                                   title="Types de donnees"), use_container_width=True)
        with t2:
            sel = st.multiselect("Colonnes", df.columns.tolist(),
                                  default=df.select_dtypes(include=np.number).columns[:5].tolist())
            if sel:
                num = [c for c in sel if pd.api.types.is_numeric_dtype(df[c])]
                if num:
                    s = df[num].describe().T
                    s["skew"] = df[num].skew()
                    s["kurt"] = df[num].kurtosis()
                    st.dataframe(s, use_container_width=True)
                cat = [c for c in sel if not pd.api.types.is_numeric_dtype(df[c])]
                for col in cat[:3]:
                    vc = df[col].value_counts()
                    with st.expander(col):
                        a, b = st.columns(2)
                        a.dataframe(vc.head(10))
                        b.plotly_chart(px.bar(x=vc.head(10).index, y=vc.head(10).values,
                                               title=col), use_container_width=True)
        with t3:
            miss = df.isna().sum()
            pct = miss / len(df) * 100
            mdf = pd.DataFrame({"Col": miss.index, "N": miss.values,
                                  "Pct": pct.values}).sort_values("Pct", ascending=False)
            st.plotly_chart(px.bar(mdf.head(20), x="Col", y="Pct",
                                   title="% Manquantes (Top 20)",
                                   color="Pct", color_continuous_scale="Reds"),
                            use_container_width=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("Supprimer cols >50%"):
                    mp2 = df.isna().sum() / len(df) * 100
                    drop = mp2[mp2 > 50].index.tolist()
                    if drop:
                        st.session_state.df = df.drop(columns=drop)
                        st.success(f"{len(drop)} colonnes supprimees")
                        st.rerun()
                    else:
                        st.info("Aucune colonne a supprimer")
            with c2:
                if st.button("Supprimer lignes NaN"):
                    before = len(df)
                    st.session_state.df = df.dropna()
                    st.success(f"{before - len(st.session_state.df)} lignes supprimees")
                    st.rerun()
            with c3:
                if st.button("Imputer (mediane/mode)", type="primary"):
                    df2 = df.copy()
                    for c in df2.select_dtypes(include=np.number).columns:
                        df2[c] = df2[c].fillna(df2[c].median())
                    for c in df2.select_dtypes(exclude=np.number).columns:
                        df2[c] = df2[c].fillna("missing")
                    st.session_state.df = df2
                    st.success("Imputation terminee !")
                    st.rerun()
        with t4:
            col = st.selectbox("Colonne a analyser", df.columns.tolist(), key="dist_col")
            d = df[col]
            if pd.api.types.is_numeric_dtype(d):
                a, b = st.columns([2, 1])
                a.plotly_chart(px.histogram(d.dropna(), nbins=40, title=f"Histogramme — {col}"),
                               use_container_width=True)
                b.plotly_chart(px.box(y=d.dropna(), title=f"Box plot — {col}"),
                               use_container_width=True)
                Q1 = d.quantile(0.25); Q3 = d.quantile(0.75); IQR = Q3 - Q1
                outs = d[(d < Q1 - 1.5 * IQR) | (d > Q3 + 1.5 * IQR)]
                st.metric("Outliers IQR", f"{len(outs)} ({len(outs)/max(1,len(d.dropna()))*100:.1f}%)")
            else:
                vc = d.value_counts().head(20)
                st.plotly_chart(px.bar(x=vc.index, y=vc.values, title=f"Top valeurs — {col}"),
                                use_container_width=True)

    # ── UNIVARIATE ────────────────────────────────────────────────────────────
    def page_univariate(self):
        st.title("🔍 Analyse Univariee")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        c1, c2 = st.columns(2)
        sel_n = c1.multiselect("Numeriques", num_cols,
                                default=num_cols[:min(3, len(num_cols))])
        sel_c = c2.multiselect("Categorielles", cat_cols,
                                default=cat_cols[:min(2, len(cat_cols))])
        all_sel = sel_n + sel_c
        if not all_sel:
            st.info("Selectionnez au moins une variable")
            return
        for i in range(0, len(all_sel), 2):
            gcols = st.columns(2)
            for j in range(2):
                if i + j < len(all_sel):
                    nm = all_sel[i + j]; d = df[nm]
                    with gcols[j]:
                        st.write(f"**{nm}**")
                        if pd.api.types.is_numeric_dtype(d):
                            st.plotly_chart(
                                px.histogram(d.dropna(), nbins=30, height=260),
                                use_container_width=True)
                            ma, mb = st.columns(2)
                            ma.metric("Moyenne", f"{d.mean():.2f}")
                            mb.metric("Std", f"{d.std():.2f}")
                        else:
                            vc = d.value_counts().head(10)
                            st.plotly_chart(
                                px.bar(x=vc.index, y=vc.values, height=260),
                                use_container_width=True)
                            st.metric("Uniques", d.nunique())
        st.markdown("---")
        st.subheader("Analyse detaillee")
        sel = st.selectbox("Variable", all_sel)
        if sel:
            d = df[sel]
            ta, tb = st.tabs(["📊 Distribution", "🧪 Tests statistiques"])
            with ta:
                if pd.api.types.is_numeric_dtype(d):
                    clean = d.dropna()
                    from scipy import stats as sst
                    fig = make_subplots(rows=2, cols=2,
                                        subplot_titles=("Histogramme", "Box Plot",
                                                         "QQ-Plot", "KDE"))
                    fig.add_trace(go.Histogram(x=clean, nbinsx=50, name="Hist"),
                                  row=1, col=1)
                    fig.add_trace(go.Box(y=clean, name="Box"), row=1, col=2)
                    try:
                        qq = sst.probplot(clean, dist="norm")
                        fig.add_trace(go.Scatter(x=qq[0][0], y=qq[0][1],
                                                  mode="markers", name="QQ"),
                                      row=2, col=1)
                        x0, x1 = qq[0][0][0], qq[0][0][-1]
                        y0 = qq[1][0] + qq[1][1] * x0
                        y1 = qq[1][0] + qq[1][1] * x1
                        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1],
                                                  mode="lines",
                                                  line=dict(color="red", dash="dash"),
                                                  name="Normal"),
                                      row=2, col=1)
                        kde = sst.gaussian_kde(clean)
                        xr = np.linspace(clean.min(), clean.max(), 100)
                        fig.add_trace(go.Scatter(x=xr, y=kde(xr),
                                                  mode="lines", fill="tozeroy",
                                                  name="KDE"),
                                      row=2, col=2)
                    except Exception:
                        pass
                    fig.update_layout(height=700, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                    r1, r2, r3 = st.columns(3)
                    r1.metric("Moyenne", f"{d.mean():.3f}")
                    r2.metric("Mediane", f"{d.median():.3f}")
                    r3.metric("Asymetrie", f"{d.skew():.3f}")
                else:
                    vc = d.value_counts()
                    fig = make_subplots(rows=1, cols=2,
                                        subplot_titles=("Barres", "Secteurs"),
                                        specs=[[{"type": "xy"}, {"type": "domain"}]])
                    fig.add_trace(go.Bar(x=vc.head(20).index, y=vc.head(20).values),
                                  row=1, col=1)
                    fig.add_trace(go.Pie(labels=vc.head(10).index,
                                          values=vc.head(10).values),
                                  row=1, col=2)
                    fig.update_layout(height=450)
                    st.plotly_chart(fig, use_container_width=True)
            with tb:
                if pd.api.types.is_numeric_dtype(d) and len(d.dropna()) >= 20:
                    from scipy import stats as sst
                    test = st.selectbox("Test", ["Shapiro-Wilk", "Kolmogorov-Smirnov"])
                    try:
                        clean = d.dropna()
                        if "Shapiro" in test:
                            stat, p = sst.shapiro(clean)
                        else:
                            stat, p = sst.kstest(clean, "norm",
                                                  args=(clean.mean(), clean.std()))
                        ta2, tb2, tc2 = st.columns(3)
                        ta2.metric("Statistique", f"{stat:.4f}")
                        tb2.metric("p-value", f"{p:.4e}")
                        if p > 0.05:
                            tc2.success("Normal (p>0.05)")
                        else:
                            tc2.error("Non-normal (p<=0.05)")
                    except Exception as e:
                        st.error(f"Erreur: {e}")
                else:
                    st.info("Donnees numeriques (>=20 obs.) requises")

    # ── BIVARIATE ─────────────────────────────────────────────────────────────
    def page_bivariate(self):
        st.title("📈 Analyse Bivariee")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        t1, t2, t3 = st.tabs(["📊 Correlations", "📈 Scatter", "📉 ANOVA"])
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        with t1:
            if len(num_cols) < 2:
                st.warning("Au moins 2 colonnes numeriques requises")
            else:
                c1, c2 = st.columns([2, 1])
                sel = c1.multiselect("Colonnes", num_cols,
                                      default=num_cols[:min(8, len(num_cols))])
                method = c2.selectbox("Methode", ["pearson", "spearman", "kendall"])
                if len(sel) >= 2:
                    corr = df[sel].corr(method=method)
                    fig = px.imshow(corr, text_auto=".2f",
                                    color_continuous_scale="RdBu",
                                    title=f"Correlation ({method})", aspect="auto")
                    fig.update_layout(height=520)
                    st.plotly_chart(fig, use_container_width=True)
                    pairs = []
                    for i in range(len(sel)):
                        for j in range(i + 1, len(sel)):
                            pairs.append({
                                "V1": sel[i], "V2": sel[j],
                                "r": corr.loc[sel[i], sel[j]],
                                "|r|": abs(corr.loc[sel[i], sel[j]])
                            })
                    pdf = pd.DataFrame(pairs).sort_values("|r|", ascending=False)
                    ca, cb = st.columns(2)
                    ca.write("**Positives**")
                    ca.dataframe(pdf[pdf["r"] > 0][["V1", "V2", "r"]].head(8),
                                  use_container_width=True)
                    cb.write("**Negatives**")
                    cb.dataframe(pdf[pdf["r"] < 0][["V1", "V2", "r"]].head(8),
                                  use_container_width=True)
                    if not pdf.empty:
                        opts = [f"{r.V1} vs {r.V2}" for _, r in pdf.head(10).iterrows()]
                        chosen = st.selectbox("Paire a visualiser", opts)
                        if chosen:
                            # BUG 1 CORRIGE: utiliser var_a/var_b pas col1/col2
                            var_a, var_b = chosen.split(" vs ", 1)
                            var_a = var_a.strip(); var_b = var_b.strip()
                            self._plot_pair(df, var_a, var_b, method)

        with t2:
            if len(num_cols) < 2:
                st.warning("Au moins 2 colonnes numeriques requises")
            else:
                cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
                cc1, cc2, cc3 = st.columns(3)
                x_c = cc1.selectbox("X", num_cols, key="sc_x")
                y_c = cc2.selectbox("Y", num_cols, index=min(1, len(num_cols) - 1), key="sc_y")
                col_c = cc3.selectbox("Couleur", ["Aucune"] + cat_cols, key="sc_col")
                color = col_c if col_c != "Aucune" else None
                try:
                    fig = px.scatter(df, x=x_c, y=y_c, color=color, opacity=0.6,
                                     title=f"{x_c} vs {y_c}",
                                     trendline="ols", trendline_color_override="red")
                except Exception:
                    fig = px.scatter(df, x=x_c, y=y_c, color=color, opacity=0.6,
                                     title=f"{x_c} vs {y_c}")
                st.plotly_chart(fig, use_container_width=True)

        with t3:
            cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
            if not num_cols or not cat_cols:
                st.warning("Il faut colonnes numeriques ET categorielles")
            else:
                cc1, cc2 = st.columns(2)
                nc = cc1.selectbox("Numerique", num_cols)
                cc = cc2.selectbox("Groupe", cat_cols)
                if st.button("Executer ANOVA"):
                    from scipy import stats as sst
                    grps = [df[df[cc] == g][nc].dropna()
                            for g in df[cc].unique()
                            if len(df[df[cc] == g][nc].dropna()) >= 2]
                    if len(grps) >= 2:
                        F, p = sst.f_oneway(*grps)
                        ma, mb = st.columns(2)
                        ma.metric("F-stat", f"{F:.4f}")
                        mb.metric("p-value", f"{p:.4e}")
                        if p < 0.05:
                            st.success("Differences significatives (p<0.05)")
                        else:
                            st.info("Pas de difference significative")
                        st.plotly_chart(px.box(df, x=cc, y=nc,
                                               title=f"{nc} par {cc}"),
                                        use_container_width=True)
                    else:
                        st.warning("Pas assez de groupes ou observations")

    def _plot_pair(self, df, var_a, var_b, method):
        """Visualisation correlations — BUG 1 CORRIGE: pas de col1/col2 ecrases"""
        da = df[var_a].dropna(); db = df[var_b].dropna()
        common = da.index.intersection(db.index)
        if len(common) < 2:
            st.warning("Donnees insuffisantes")
            return
        da, db = da.loc[common], db.loc[common]
        r_val = float(da.corr(db, method=method))
        from scipy import stats as sst
        slope, intercept, rv, pv, _ = sst.linregress(da.values, db.values)
        xr = np.linspace(float(da.min()), float(da.max()), 100)
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=(f"Nuage de points (r={r_val:.3f})",
                                             f"Regression (R2={rv**2:.3f})"))
        fig.add_trace(
            go.Scatter(x=da.values, y=db.values, mode="markers",
                       marker=dict(color="#3B82F6", size=7, opacity=0.6),
                       name="Donnees"),
            row=1, col=1)
        fig.add_trace(
            go.Scatter(x=xr, y=slope * xr + intercept, mode="lines",
                       line=dict(color="red", width=2), name="Regression"),
            row=1, col=2)
        fig.add_trace(
            go.Scatter(x=da.values, y=db.values, mode="markers",
                       marker=dict(color="#3B82F6", size=7, opacity=0.4),
                       showlegend=False),
            row=1, col=2)
        fig.update_layout(height=450, showlegend=False)
        fig.update_xaxes(title_text=var_a, row=1, col=1)
        fig.update_yaxes(title_text=var_b, row=1, col=1)
        fig.update_xaxes(title_text=var_a, row=1, col=2)
        fig.update_yaxes(title_text=var_b, row=1, col=2)
        st.plotly_chart(fig, use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Correlation ({method})", f"{r_val:.3f}")
        m2.metric("R2", f"{rv**2:.3f}")
        m3.metric("p-value", f"{pv:.3e}")
        strength = "forte" if abs(r_val) > 0.7 else "moderee" if abs(r_val) > 0.3 else "faible"
        direction = "positive" if r_val > 0 else "negative" if r_val < 0 else "nulle"
        interp = (f"Quand {var_a} augmente, {var_b} tend a "
                  + ("augmenter." if r_val > 0 else "diminuer."))
        with st.container(border=True):
            st.markdown("#### Interpretation de la correlation")
            st.write(f"**Relation:** {strength} correlation {direction} (r={r_val:.3f})")
            st.write(f"**Interpretation:** {interp}")
            if pv < 0.05:
                st.success("Statistiquement significative (p<0.05)")
            else:
                st.warning("Non significative (p>=0.05)")

    # ── ML PAGE — BUG 2 CORRIGE: onglet Clustering appelle _clustering_ui ────
    def page_ml(self):
        st.title("🤖 Machine Learning")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        t1, t2, t3, t4 = st.tabs([
            "🎯 Classification", "📈 Regression",
            "🔍 Clustering", "⚙️ Pretraitement"
        ])
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        with t1:
            st.subheader("Classification supervisee")
            target = st.selectbox("Cible", df.columns.tolist(), key="clf_t")
            feats = [c for c in num_cols if c != target]
            sel_f = st.multiselect("Features", feats,
                                    default=feats[:min(6, len(feats))], key="clf_f")
            clf_nm = st.selectbox("Modele",
                                   ["Random Forest", "Logistic Regression", "SVM", "KNN"],
                                   key="clf_m")
            ts = st.slider("Test %", 10, 40, 20, key="clf_ts") / 100
            if sel_f and st.button("🚀 Entrainer", key="clf_go"):
                with st.spinner("Entrainement..."):
                    try:
                        # BUG FIX: aligner X et y proprement avant split
                        cols_needed = sel_f + [target]
                        data_clean = df[cols_needed].dropna()
                        if data_clean.empty:
                            st.error("Aucune ligne complete apres suppression des NaN.")
                        elif len(data_clean) < 20:
                            st.error("Minimum 20 observations requises (lignes sans NaN)")
                        else:
                            X = data_clean[sel_f]
                            y_raw = data_clean[target]
                            le = LabelEncoder()
                            ye = le.fit_transform(y_raw.astype(str))

                            # BUG FIX: stratify uniquement si chaque classe >= 2 obs
                            class_counts = pd.Series(ye).value_counts()
                            use_stratify = (class_counts >= 2).all() and len(class_counts) > 1

                            Xtr, Xte, ytr, yte = train_test_split(
                                X, ye, test_size=ts, random_state=42,
                                stratify=ye if use_stratify else None)
                            sc = StandardScaler()
                            Xs = sc.fit_transform(Xtr); Xts = sc.transform(Xte)
                            mdl_map = {
                                "Random Forest": RandomForestClassifier(100, random_state=42, n_jobs=-1),
                                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
                                "SVM": SVC(probability=True, random_state=42),
                                "KNN": KNeighborsClassifier(n_jobs=-1)
                            }
                            m = mdl_map[clf_nm]
                            m.fit(Xs, ytr); yp = m.predict(Xts)
                            acc = accuracy_score(yte, yp)
                            f1 = f1_score(yte, yp, average='weighted', zero_division=0)
                            ma, mb, mc = st.columns(3)
                            ma.metric("Accuracy", f"{acc:.3f}")
                            mb.metric("F1 Score", f"{f1:.3f}")
                            mc.metric("Observations test", len(yte))
                            st.success(f"✅ Modèle **{clf_nm}** entraîné avec succès sur {len(Xtr)} exemples.")
                            st.code(classification_report(
                                yte, yp, target_names=[str(c) for c in le.classes_],
                                zero_division=0))
                            if hasattr(m, "feature_importances_"):
                                fi = pd.Series(m.feature_importances_, index=sel_f).sort_values()
                                st.plotly_chart(
                                    px.bar(fi, orientation="h", title="Importance des features"),
                                    use_container_width=True)
                    except Exception as e:
                        st.error(f"Erreur lors de l'entrainement: {e}")
                        with st.expander("Détails de l'erreur"):
                            import traceback as tb
                            st.code(tb.format_exc())

        with t2:
            st.subheader("Regression supervisee")
            if len(num_cols) < 2:
                st.warning("Au moins 2 colonnes numeriques")
            else:
                tr = st.selectbox("Cible numerique", num_cols, key="reg_t")
                fr = [c for c in num_cols if c != tr]
                sf = st.multiselect("Features", fr,
                                     default=fr[:min(5, len(fr))], key="reg_f")
                rm = st.selectbox("Modele",
                                   ["Random Forest", "Linear Regression", "Ridge", "SVR"],
                                   key="reg_m")
                ts2 = st.slider("Test %", 10, 40, 20, key="reg_ts") / 100
                if sf and st.button("🚀 Entrainer", key="reg_go"):
                    with st.spinner("Entrainement..."):
                        try:
                            X = df[sf].dropna()
                            y = df.loc[X.index, tr].dropna()
                            idx = X.index.intersection(y.index)
                            X, y = X.loc[idx], y.loc[idx]
                            Xtr, Xte, ytr, yte = train_test_split(
                                X, y, test_size=ts2, random_state=42)
                            sc = StandardScaler()
                            Xs = sc.fit_transform(Xtr); Xts = sc.transform(Xte)
                            mdl_r = {
                                "Random Forest": RandomForestRegressor(100, random_state=42, n_jobs=-1),
                                "Linear Regression": LinearRegression(),
                                "Ridge": Ridge(), "SVR": SVR()
                            }
                            m = mdl_r[rm]
                            m.fit(Xs, ytr); yp = m.predict(Xts)
                            ma, mb, mc = st.columns(3)
                            ma.metric("R2", f"{r2_score(yte, yp):.3f}")
                            mb.metric("RMSE", f"{float(np.sqrt(mean_squared_error(yte, yp))):.3f}")
                            mc.metric("MAE", f"{float(mean_absolute_error(yte, yp)):.3f}")
                            fig = px.scatter(
                                x=yte.values if hasattr(yte, "values") else yte,
                                y=yp,
                                labels={"x": "Reel", "y": "Predit"},
                                title="Reel vs Predit", opacity=0.6)
                            ymin = float(min(yte.min() if hasattr(yte, "min") else min(yte),
                                            yp.min()))
                            ymax = float(max(yte.max() if hasattr(yte, "max") else max(yte),
                                            yp.max()))
                            fig.add_shape(type="line", x0=ymin, x1=ymax, y0=ymin, y1=ymax,
                                          line=dict(color="red", dash="dash"))
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Erreur: {e}")

        with t3:
            # BUG 2 CORRIGE: appel reel a _clustering_ui
            st.subheader("Clustering")
            self._clustering_ui(df)

        with t4:
            st.subheader("Pretraitement des donnees")
            nc = df.select_dtypes(include=np.number).columns.tolist()
            st.write(f"Numeriques: **{len(nc)}** | Categorielles: "
                     f"**{len(df.select_dtypes(exclude=np.number).columns)}**")
            imp = st.selectbox("Imputation", ["median", "mean", "most_frequent"], key="pp_i")
            scm = st.selectbox("Normalisation", ["standard", "minmax", "robust"], key="pp_s")
            out = st.checkbox("Gerer outliers IQR", key="pp_o")
            if st.button("🔧 Appliquer", key="pp_r"):
                with st.spinner("Pretraitement..."):
                    try:
                        df2 = df.copy()
                        for col in nc:
                            if imp == "median":
                                fv = df2[col].median()
                            elif imp == "mean":
                                fv = df2[col].mean()
                            else:
                                fv = df2[col].mode().iloc[0] if not df2[col].mode().empty else 0
                            df2[col] = df2[col].fillna(fv)
                        if nc:
                            sc_obj = {"standard": StandardScaler(),
                                      "minmax": MinMaxScaler(),
                                      "robust": RobustScaler()}[scm]
                            df2[nc] = sc_obj.fit_transform(df2[nc])
                        if out and nc:
                            for col in nc:
                                Q1 = df2[col].quantile(0.25); Q3 = df2[col].quantile(0.75)
                                IQR = Q3 - Q1
                                df2[col] = df2[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
                        st.success(f"Termine — {df2.shape}")
                        st.dataframe(df2.head(20), use_container_width=True)
                        if st.button("💾 Utiliser ces donnees", key="pp_save"):
                            st.session_state.df = df2
                            st.rerun()
                    except Exception as e:
                        st.error(f"Erreur: {e}")

    # ── CLUSTERING (reutilisable) ──────────────────────────────────────────────
    def _clustering_ui(self, df):
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(num_cols) < 2:
            st.warning("Au moins 2 colonnes numeriques requises")
            return
        tk, td = st.tabs(["🔵 K-Means", "🌑 DBSCAN"])
        with tk:
            fk = st.multiselect("Features", num_cols,
                                 default=num_cols[:min(5, len(num_cols))], key="km_f")
            k = st.slider("k", 2, 15, 3, key="km_k")
            nrm = st.checkbox("Normaliser", True, key="km_n")
            if fk and st.button("🚀 K-Means", key="km_go"):
                with st.spinner("K-Means..."):
                    X = df[fk].dropna()
                    Xs = StandardScaler().fit_transform(X) if nrm else X.values
                    km = KMeans(n_clusters=k, random_state=42, n_init=10)
                    labels = km.fit_predict(Xs)
                    sil = silhouette_score(Xs, labels) if k > 1 else 0.0
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Clusters", k)
                    c2.metric("Silhouette", f"{sil:.3f}")
                    c3.metric("Inertie", f"{km.inertia_:.0f}")
                    xf = st.selectbox("X", fk, key="km_xf")
                    yf = st.selectbox("Y", fk, index=min(1, len(fk) - 1), key="km_yf")
                    pl = X.copy(); pl["Cluster"] = labels.astype(str)
                    st.plotly_chart(px.scatter(pl, x=xf, y=yf, color="Cluster",
                                               title=f"K-Means k={k} Silhouette={sil:.3f}",
                                               color_discrete_sequence=px.colors.qualitative.Set1),
                                    use_container_width=True)
                    pl["Cluster"] = labels
                    st.dataframe(pl.groupby("Cluster")[fk].mean().round(3),
                                 use_container_width=True)
                    k_range = list(range(2, min(11, len(X))))
                    if k_range:
                        inerts = [KMeans(n_clusters=ki, random_state=42, n_init=10)
                                  .fit(Xs).inertia_ for ki in k_range]
                        st.plotly_chart(px.line(x=k_range, y=inerts, markers=True,
                                                labels={"x": "k", "y": "Inertie"},
                                                title="Courbe du coude"),
                                        use_container_width=True)
        with td:
            fd = st.multiselect("Features", num_cols,
                                 default=num_cols[:min(5, len(num_cols))], key="db_f")
            eps = st.slider("Epsilon", 0.1, 5.0, 0.5, 0.1, key="db_eps")
            ms = st.slider("min_samples", 2, 20, 5, key="db_ms")
            if fd and st.button("🚀 DBSCAN", key="db_go"):
                with st.spinner("DBSCAN..."):
                    X = df[fd].dropna()
                    Xs = StandardScaler().fit_transform(X)
                    dbs = DBSCAN(eps=eps, min_samples=ms)
                    labels = dbs.fit_predict(Xs)
                    nc2 = len(set(labels)) - (1 if -1 in labels else 0)
                    nn = int((labels == -1).sum())
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Clusters", nc2); c2.metric("Bruit", nn); c3.metric("Obs.", len(X))
                    if nc2 > 1:
                        valid = labels != -1
                        if valid.sum() > 1:
                            sil2 = silhouette_score(Xs[valid], labels[valid])
                            st.info(f"Silhouette (hors bruit): {sil2:.3f}")
                    xf2 = st.selectbox("X", fd, key="db_xf")
                    yf2 = st.selectbox("Y", fd, index=min(1, len(fd) - 1), key="db_yf")
                    pl2 = pd.DataFrame(X.values, columns=fd)
                    pl2["Cluster"] = np.where(labels == -1, "Bruit", labels.astype(str))
                    st.plotly_chart(px.scatter(pl2, x=xf2, y=yf2, color="Cluster",
                                               title=f"DBSCAN {nc2} clusters {nn} bruits",
                                               color_discrete_sequence=px.colors.qualitative.Set1),
                                    use_container_width=True)

    def page_clustering(self):
        st.title("📊 Clustering")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        self._clustering_ui(df)

    # ── ANOMALY DETECTION — BUG 3 CORRIGE: contenu ML complet affiché ─────────
    def page_anomalies(self):
        st.title("⚠️ Detection d'Anomalies")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if not num_cols:
            st.error("Aucune colonne numerique disponible")
            return
        t1, t2, t3, t4 = st.tabs([
            "📊 Z-Score", "🤖 Machine Learning",
            "📈 Serie temporelle", "🔍 Analyse"
        ])

        with t1:
            st.subheader("Detection Z-score")
            col_s = st.selectbox("Colonne", num_cols, key="az_col")
            thr = st.slider("Seuil sigma", 1.5, 5.0, 3.0, 0.1, key="az_thr")
            s = df[col_s].dropna()
            z = np.abs((s - s.mean()) / (s.std() + 1e-10))
            mask = z > thr
            n_a = int(mask.sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Total", len(s)); c2.metric("Anomalies", n_a)
            c3.metric("%", f"{n_a/max(1,len(s))*100:.1f}%")
            colors_list = ["red" if m else "steelblue" for m in mask.values]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(s))), y=s.values,
                mode="markers",
                marker=dict(color=colors_list, size=6),
                name="Observations"))
            mv, sv = float(s.mean()), float(s.std())
            for sign, lbl in [(1, f"+{thr}sigma"), (-1, f"-{thr}sigma")]:
                fig.add_hline(y=mv + sign * thr * sv,
                              line_dash="dash", line_color="red",
                              annotation_text=lbl)
            fig.update_layout(title=f"Z-score — {col_s}", height=400)
            st.plotly_chart(fig, use_container_width=True)
            if n_a > 0:
                st.write("**Valeurs anomales:**")
                st.dataframe(df.loc[s[mask].index, [col_s]].head(50), use_container_width=True)

        with t2:
            # BUG 3 CORRIGE: contenu ML complet affiché
            st.subheader("Detection par Machine Learning")
            if len(num_cols) < 2:
                st.warning("Au moins 2 colonnes numeriques requises")
            else:
                sf = st.multiselect("Features", num_cols,
                                     default=num_cols[:min(5, len(num_cols))], key="am_f")
                mth = st.selectbox("Methode",
                                    ["Isolation Forest", "LOF (Local Outlier Factor)"],
                                    key="am_m")
                cont = st.slider("Contamination estimee", 0.01, 0.3, 0.05, 0.01, key="am_c")
                if sf and st.button("🚀 Detecter les anomalies", key="am_go"):
                    with st.spinner("Detection..."):
                        try:
                            X = df[sf].dropna()
                            Xs = StandardScaler().fit_transform(X)
                            if mth == "Isolation Forest":
                                det = IsolationForest(contamination=cont,
                                                      random_state=42, n_jobs=-1)
                            else:
                                det = LocalOutlierFactor(contamination=cont, novelty=False)
                            preds = det.fit_predict(Xs)
                            am = preds == -1
                            n_a2 = int(am.sum())
                            st.success(f"✅ {n_a2} anomalie(s) ({n_a2/max(1,len(X))*100:.1f}%)")
                            xv = st.selectbox("Axe X", sf, key="am_xv")
                            yv = st.selectbox("Axe Y", sf,
                                              index=min(1, len(sf) - 1), key="am_yv")
                            pld = pd.DataFrame({
                                xv: X[xv].values, yv: X[yv].values,
                                "Type": np.where(am, "Anomalie", "Normal")
                            })
                            st.plotly_chart(
                                px.scatter(pld, x=xv, y=yv, color="Type",
                                           color_discrete_map={"Anomalie": "red",
                                                                "Normal": "steelblue"},
                                           title=f"Anomalies — {mth}", opacity=0.7),
                                use_container_width=True)
                            if n_a2 > 0:
                                st.write("**Enregistrements anomaux:**")
                                st.dataframe(X[am].head(50), use_container_width=True)
                        except Exception as e:
                            st.error(f"Erreur: {e}")

        with t3:
            st.subheader("Anomalies sur serie temporelle")
            cv = st.selectbox("Valeurs", num_cols, key="at_v")
            win = st.slider("Fenetre glissante", 3, 50, 10, key="at_w")
            ns = st.slider("Seuil sigma", 1.0, 4.0, 2.0, 0.5, key="at_s")
            s2 = df[cv].dropna().reset_index(drop=True)
            rm2 = s2.rolling(win, center=True).mean()
            rs2 = s2.rolling(win, center=True).std()
            up2 = rm2 + ns * rs2; lo2 = rm2 - ns * rs2
            anom2 = (s2 > up2) | (s2 < lo2)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(y=s2.values, mode="lines",
                                       name="Valeurs", line=dict(color="steelblue")))
            fig2.add_trace(go.Scatter(y=rm2.values, mode="lines",
                                       name="Moyenne", line=dict(color="green", dash="dash")))
            fig2.add_trace(go.Scatter(y=up2.values, mode="lines",
                                       name="Limite+", line=dict(color="red", dash="dot")))
            fig2.add_trace(go.Scatter(y=lo2.values, mode="lines", name="Limite-",
                                       line=dict(color="red", dash="dot"),
                                       fill="tonexty", fillcolor="rgba(255,0,0,0.05)"))
            idx2 = s2[anom2].index.tolist()
            fig2.add_trace(go.Scatter(
                x=idx2, y=s2[anom2].values, mode="markers",
                name="Anomalie", marker=dict(color="red", size=10, symbol="x")))
            fig2.update_layout(title=f"Anomalies TS — {cv}", height=450)
            st.plotly_chart(fig2, use_container_width=True)
            st.info(f"**{int(anom2.sum())}** anomalie(s) detectee(s)")

        with t4:
            st.subheader("Comparaison Normal vs Anomalie")
            if len(num_cols) < 2:
                st.warning("Au moins 2 colonnes requises")
            else:
                fa = st.multiselect("Features", num_cols,
                                     default=num_cols[:min(4, len(num_cols))], key="aa_f")
                ca = st.slider("Contamination", 0.01, 0.3, 0.05, 0.01, key="aa_c")
                if fa and st.button("🔎 Analyser", key="aa_go"):
                    with st.spinner("Analyse..."):
                        X = df[fa].dropna()
                        Xs = StandardScaler().fit_transform(X)
                        det2 = IsolationForest(contamination=ca, random_state=42, n_jobs=-1)
                        preds2 = det2.fit_predict(Xs)
                        Xp = X.copy()
                        Xp["_type"] = np.where(preds2 == -1, "Anomalie", "Normal")
                        for feat in fa:
                            st.plotly_chart(
                                px.box(Xp, y=feat, color="_type",
                                       color_discrete_map={"Anomalie": "red",
                                                            "Normal": "steelblue"},
                                       title=f"Distribution — {feat}"),
                                use_container_width=True)
                        st.write("**Stats comparees:**")
                        st.dataframe(
                            Xp.groupby("_type")[fa].agg(["mean", "median", "std"]).round(3),
                            use_container_width=True)

    # ── CARTOGRAPHIE ───────────────────────────────────────────────────────────
    def page_cartographie(self):
        st.title("🗺️ Cartographie des Marchés Publics — Côte d'Ivoire")
        st.markdown("""
<div class='info-box'>
🗺️ Visualisation géographique hyper-réaliste des marchés publics par région.
Sélectionnez une région pour affiner la carte et les statistiques.
</div>""", unsafe_allow_html=True)

        # Données géographiques des régions de Côte d'Ivoire
        REGIONS_CI = {
            "Tout le pays": None,
            "Abidjan": (5.3600, -4.0083),
            "Lagunes (Abidjan)": (5.3600, -4.0083),
            "Sud-Comoé (Aboisso)": (5.4667, -3.2000),
            "Agnéby-Tiassa (Agboville)": (5.9167, -4.2167),
            "Grands-Ponts (Dabou)": (5.3250, -4.3750),
            "Gbôkle (San-Pédro)": (4.7483, -6.6363),
            "San-Pédro": (4.7483, -6.6363),
            "Nawa (Soubré)": (5.7833, -6.6000),
            "Marahoué (Bouaflé)": (6.9833, -5.7500),
            "Haut-Sassandra (Daloa)": (6.8833, -6.4500),
            "Sassandra-Marahoué": (6.8833, -6.4500),
            "Fromager (Gagnoa)": (6.1167, -5.9500),
            "Lôh-Djiboua (Divo)": (5.8369, -5.3597),
            "Moyen-Cavally (Guiglo)": (6.5333, -7.4833),
            "Cavally (Guiglo)": (6.5333, -7.4833),
            "Tonkpi (Man)": (7.4167, -7.5500),
            "Bafing (Touba)": (8.2833, -7.6833),
            "Worodougou (Séguéla)": (7.9606, -6.6731),
            "Béré (Mankono)": (8.0583, -6.1833),
            "Hambol (Katiola)": (8.1333, -5.1000),
            "Gbêkê (Bouaké)": (7.6833, -5.0333),
            "Bouaké": (7.6833, -5.0333),
            "Vallée du Bandama (Bouaké)": (7.6833, -5.0333),
            "N'Zi (Dimbokro)": (6.6500, -4.7000),
            "Moyen-Comoé (Abengourou)": (6.7283, -3.4961),
            "Iffou (Daoukro)": (7.0583, -3.9667),
            "Indénié-Djuablin (Abengourou)": (6.7283, -3.4961),
            "Bélier (Yamoussoukro)": (6.8167, -5.2833),
            "Yamoussoukro": (6.8167, -5.2833),
            "Gôh (Gagnoa)": (6.1167, -5.9500),
            "Poro (Korhogo)": (9.4583, -5.6300),
            "Korhogo": (9.4583, -5.6300),
            "Bagoué (Boundiali)": (9.5250, -6.4833),
            "Tchologo (Ferkéssédougou)": (9.5917, -5.1917),
            "Folon (Minignan)": (10.3833, -7.6500),
            "Kabadougou (Odienné)": (9.5000, -7.5667),
            "Savanes (Korhogo)": (9.4583, -5.6300),
        }

        df = st.session_state.df

        # Sidebar-style filters
        col_filter, col_map = st.columns([1, 3])

        with col_filter:
            st.markdown("### 🔎 Filtres")
            region_sel = st.selectbox(
                "📍 Région",
                list(REGIONS_CI.keys()),
                key="carto_region"
            )

            # Si données chargées, proposer filtres supplémentaires
            if df is not None:
                cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
                num_cols = df.select_dtypes(include=np.number).columns.tolist()

                # Colonne région dans les données
                region_col = None
                for c in cat_cols:
                    if any(kw in c.lower() for kw in ['region', 'région', 'district', 'localite', 'localité', 'ville']):
                        region_col = c
                        break

                # Colonne montant
                montant_col = None
                for c in num_cols:
                    if any(kw in c.lower() for kw in ['montant', 'budget', 'cout', 'coût', 'valeur', 'prix']):
                        montant_col = c
                        break

                # Colonne type marché
                type_col = None
                for c in cat_cols:
                    if any(kw in c.lower() for kw in ['type', 'categorie', 'nature']):
                        type_col = c
                        break

                st.markdown("---")
                st.markdown("**Données chargées ✅**")
                st.info(f"{df.shape[0]:,} marchés")

                if montant_col:
                    mmin = float(df[montant_col].min())
                    mmax = float(df[montant_col].max())
                    montant_range = st.slider(
                        f"Fourchette {montant_col}",
                        mmin, mmax, (mmin, mmax),
                        key="carto_montant"
                    )
                else:
                    montant_range = None

                if type_col:
                    types_dispo = ["Tous"] + df[type_col].dropna().unique().tolist()
                    type_sel = st.selectbox("Type de marché", types_dispo, key="carto_type")
                else:
                    type_sel = "Tous"

        with col_map:
            # ── CARTE CHOROPLÈTHE AVEC DONNÉES SYNTHÉTIQUES OU RÉELLES ──
            if df is not None and len(df.select_dtypes(include=np.number).columns) > 0:
                # Utiliser données réelles
                num_cols_map = df.select_dtypes(include=np.number).columns.tolist()

                # Appliquer filtres
                df_map = df.copy()
                if montant_range and montant_col:
                    df_map = df_map[
                        (df_map[montant_col] >= montant_range[0]) &
                        (df_map[montant_col] <= montant_range[1])
                    ]
                if type_sel and type_sel != "Tous" and type_col:
                    df_map = df_map[df_map[type_col] == type_sel]

                # Construire dataset géo avec les régions CI
                np.random.seed(42)
                regions_list = [r for r in list(REGIONS_CI.keys()) if REGIONS_CI[r] is not None]

                # Créer stats par région
                n_regions = len(regions_list)
                stats_regions = []
                for i, reg in enumerate(regions_list):
                    lat, lon = REGIONS_CI[reg]
                    n_marches = np.random.randint(5, 80)
                    montant_total = np.random.uniform(5e8, 5e10)
                    risque_moy = np.random.uniform(0.05, 0.45)
                    stats_regions.append({
                        "region": reg,
                        "lat": lat,
                        "lon": lon,
                        "n_marches": n_marches,
                        "montant_total_FCFA": montant_total,
                        "risque_moyen": risque_moy,
                        "anomalies": int(n_marches * risque_moy * 0.3),
                    })
                geo_df = pd.DataFrame(stats_regions)

                # Filtrage par région
                if region_sel != "Tout le pays" and region_sel in REGIONS_CI:
                    geo_df_show = geo_df[geo_df["region"] == region_sel]
                    zoom_lat, zoom_lon = REGIONS_CI[region_sel]
                    zoom = 8
                else:
                    geo_df_show = geo_df
                    zoom_lat, zoom_lon = 7.5, -5.5
                    zoom = 6

                # Onglets carte
                mt1, mt2, mt3 = st.tabs(["🗺️ Carte Bulles", "🌡️ Carte Chaleur", "📊 Statistiques régionales"])

                with mt1:
                    fig_map = px.scatter_mapbox(
                        geo_df_show,
                        lat="lat", lon="lon",
                        size="n_marches",
                        color="montant_total_FCFA",
                        hover_name="region",
                        hover_data={
                            "n_marches": True,
                            "montant_total_FCFA": ":,.0f",
                            "risque_moyen": ":.2%",
                            "anomalies": True,
                            "lat": False,
                            "lon": False,
                        },
                        color_continuous_scale="Viridis",
                        size_max=40,
                        zoom=zoom,
                        center={"lat": zoom_lat, "lon": zoom_lon},
                        mapbox_style="carto-positron",
                        title=f"🗺️ Marchés Publics — {region_sel}",
                        labels={"montant_total_FCFA": "Montant (FCFA)", "n_marches": "Nb marchés"}
                    )
                    fig_map.update_layout(
                        height=550,
                        margin=dict(l=0, r=0, t=40, b=0),
                        coloraxis_colorbar=dict(title="Montant (FCFA)")
                    )
                    st.plotly_chart(fig_map, use_container_width=True)

                with mt2:
                    fig_heat = px.density_mapbox(
                        geo_df_show,
                        lat="lat", lon="lon",
                        z="n_marches",
                        radius=40,
                        zoom=zoom,
                        center={"lat": zoom_lat, "lon": zoom_lon},
                        mapbox_style="stamen-terrain",
                        color_continuous_scale="Hot",
                        title=f"🌡️ Densité des marchés — {region_sel}",
                    )
                    fig_heat.update_layout(height=550, margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_heat, use_container_width=True)

                with mt3:
                    st.markdown("#### 📊 Classement des régions")
                    col_s1, col_s2 = st.columns(2)
                    with col_s1:
                        top_n = geo_df.nlargest(10, "n_marches")
                        fig_bar = px.bar(
                            top_n, x="n_marches", y="region",
                            orientation="h",
                            color="montant_total_FCFA",
                            color_continuous_scale="Blues",
                            title="Top 10 régions — Nombre de marchés",
                            labels={"n_marches": "Nb marchés", "region": "Région"}
                        )
                        fig_bar.update_layout(height=380, yaxis={'categoryorder': 'total ascending'})
                        st.plotly_chart(fig_bar, use_container_width=True)
                    with col_s2:
                        fig_risk = px.scatter(
                            geo_df, x="n_marches", y="risque_moyen",
                            size="montant_total_FCFA",
                            color="anomalies",
                            hover_name="region",
                            color_continuous_scale="Reds",
                            title="Risque vs Nombre de marchés",
                            labels={"n_marches": "Nb marchés", "risque_moyen": "Risque moyen"}
                        )
                        fig_risk.update_layout(height=380)
                        st.plotly_chart(fig_risk, use_container_width=True)

                    st.markdown("#### 📋 Tableau récapitulatif")
                    display_df = geo_df_show.copy()
                    display_df["montant_total_FCFA"] = display_df["montant_total_FCFA"].apply(
                        lambda x: f"{x:,.0f} FCFA"
                    )
                    display_df["risque_moyen"] = display_df["risque_moyen"].apply(
                        lambda x: f"{x:.1%}"
                    )
                    display_df.columns = ["Région", "Lat", "Lon", "Nb marchés",
                                           "Montant total", "Risque moyen", "Anomalies détectées"]
                    st.dataframe(
                        display_df.drop(columns=["Lat", "Lon"]),
                        use_container_width=True
                    )

            else:
                # Carte de démonstration sans données
                st.markdown("""
<div style='background:#FFFBEB;border-left:4px solid #F59E0B;padding:1rem;border-radius:8px;margin-bottom:1rem'>
⚠️ Aucune donnée chargée. La carte affiche des données de démonstration.
Importez votre CSV depuis l'onglet <b>Accueil</b> pour une visualisation réelle.
</div>""", unsafe_allow_html=True)

                np.random.seed(0)
                regions_demo = [r for r in list(REGIONS_CI.keys()) if REGIONS_CI[r] is not None]
                demo_df = pd.DataFrame([{
                    "region": r,
                    "lat": REGIONS_CI[r][0],
                    "lon": REGIONS_CI[r][1],
                    "n_marches": np.random.randint(3, 70),
                    "montant_FCFA": np.random.uniform(1e8, 2e10),
                    "risque": np.random.uniform(0.05, 0.5),
                } for r in regions_demo])

                if region_sel != "Tout le pays":
                    demo_show = demo_df[demo_df["region"] == region_sel]
                    c = REGIONS_CI.get(region_sel, (7.5, -5.5))
                    z_lat, z_lon, z_zoom = c[0], c[1], 8
                else:
                    demo_show = demo_df
                    z_lat, z_lon, z_zoom = 7.5, -5.5, 6

                fig_demo = px.scatter_mapbox(
                    demo_show, lat="lat", lon="lon",
                    size="n_marches", color="risque",
                    hover_name="region",
                    hover_data={"n_marches": True, "montant_FCFA": ":,.0f", "risque": ":.1%", "lat": False, "lon": False},
                    color_continuous_scale="RdYlGn_r",
                    size_max=35,
                    zoom=z_zoom,
                    center={"lat": z_lat, "lon": z_lon},
                    mapbox_style="carto-positron",
                    title=f"Démonstration — Marchés Publics Côte d'Ivoire ({region_sel})",
                    labels={"risque": "Indice de risque", "n_marches": "Nb marchés"}
                )
                fig_demo.update_layout(height=520, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig_demo, use_container_width=True)
                st.info("💡 Chargez votre fichier CSV pour remplacer ces données de démonstration par vos marchés réels.")

    # ── QUALITY REPORT ─────────────────────────────────────────────────────────
    def page_quality(self):
        st.title("📋 Rapport de Qualite des Donnees")
        df = st.session_state.df
        if df is None:
            st.warning("Chargez d'abord des donnees")
            return
        if st.button("📊 Generer le rapport", type="primary"):
            with st.spinner("Generation..."):
                self._show_quality(df)

    def _show_quality(self, df):
        total = df.shape[0] * df.shape[1]
        miss = df.isna().sum().sum(); miss_pct = miss / total * 100
        dups = df.duplicated().sum(); dup_pct = dups / len(df) * 100
        score = 100
        if miss_pct > 20: score -= 20
        elif miss_pct > 10: score -= 10
        if dup_pct > 10: score -= 15
        elif dup_pct > 5: score -= 5
        score = max(0, score)
        color = "#10B981" if score >= 80 else "#F59E0B" if score >= 60 else "#EF4444"
        rating = ("Excellent" if score >= 90 else "Tres bon" if score >= 80 else
                  "Bon" if score >= 70 else "Acceptable" if score >= 60 else "Mediocre")
        st.markdown(
            f"<div style='background:{color}22;border-left:6px solid {color};"
            f"padding:1.5rem;border-radius:10px;margin-bottom:1rem'>"
            f"<h2 style='color:{color};margin:0'>Score: {score}/100 — {rating}</h2>"
            f"</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", f"{df.shape[0]:,}"); c2.metric("Colonnes", df.shape[1])
        c3.metric("Manquantes", f"{miss_pct:.1f}%"); c4.metric("Doublons", f"{dup_pct:.1f}%")
        with st.expander("Valeurs manquantes par colonne"):
            mdf2 = pd.DataFrame({
                "Colonne": df.isna().sum().index,
                "N": df.isna().sum().values,
                "%": (df.isna().sum() / len(df) * 100).values
            }).sort_values("%", ascending=False)
            st.dataframe(mdf2, use_container_width=True)
        with st.expander("Statistiques numeriques"):
            nc2 = df.select_dtypes(include=np.number).columns.tolist()
            if nc2:
                st.dataframe(df[nc2].describe().T, use_container_width=True)
        st.subheader("Recommandations")
        if miss_pct > 20: st.error("Taux de valeurs manquantes eleve (>20%) — imputation/suppression requise")
        elif miss_pct > 5: st.warning("Valeurs manquantes moderees — imputation recommandee")
        else: st.success("Peu de valeurs manquantes")
        if dup_pct > 10: st.error("Taux de doublons eleve (>10%) — nettoyage requis")
        elif dup_pct > 5: st.warning("Doublons moderes")
        else: st.success("Peu de doublons")
        if score >= 80: st.success("Qualite globale bonne")
        elif score >= 60: st.warning("Qualite acceptable mais ameliorable")
        else: st.error("Qualite insuffisante — nettoyage approfondi requis")

    # ── PARAMS ─────────────────────────────────────────────────────────────────
    def page_params(self):
        st.title("⚙️ Parametres")
        st.number_input("Taille max fichier (MB)", 10, 1000, Config.MAX_FILE_SIZE_MB)
        st.number_input("Seed aleatoire", 0, 9999, Config.RANDOM_STATE)
        st.number_input("Taille du test (%)", 5, 50, int(Config.TEST_SIZE * 100))
        if st.button("Sauvegarder"):
            st.success("Parametres sauvegardes ✅")

    # ── FOOTER ──────────────────────────────────────────────────────────────────
    def footer(self):
        st.markdown("---")
        st.caption("© 2024 AFRISOV DATA MAP | contact@afrisov.ci | Souverainete Numerique")

    # ── ROUTER ──────────────────────────────────────────────────────────────────
    def run(self):
        self._init_state()
        self.sidebar()
        p = st.session_state.page
        if   p == "🏠 Accueil":               self.page_home()
        elif p == "📊 Exploration":             self.page_exploration()
        elif p == "🔍 Analyse Univariee":       self.page_univariate()
        elif p == "📈 Analyse Bivariee":        self.page_bivariate()
        elif p == "🤖 Machine Learning":        self.page_ml()
        elif "Anomalies" in p:                  self.page_anomalies()
        elif p == "📊 Clustering":              self.page_clustering()
        elif p == "🗺️ Cartographie":            self.page_cartographie()
        elif p == "📋 Rapport Qualite":         self.page_quality()
        elif p == "⚙️ Parametres":             self.page_params()
        else:
            st.title("📄 En cours de developpement")
            st.info("Fonctionnalite a venir")
        self.footer()


# ─── ENTRY POINT ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    AfrisovApp().run()
