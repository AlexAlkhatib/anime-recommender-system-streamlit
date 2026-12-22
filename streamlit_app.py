# ============================================
# 🎌 ANIME RECOMMENDER SYSTEM
# KaggleHub + Streamlit
# ============================================

import json
import os
import re
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import kagglehub

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors


# ============================================
# 1. CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Anime Recommender System",
    page_icon="🎌",
    layout="wide"
)

st.title("🎌 Anime Recommender System")

st.write(
    "Découvre de nouveaux animés grâce à un système "
    "de recommandation basé sur leurs caractéristiques."
)

st.divider()


# ============================================
# 2. CONFIGURATION KAGGLE
# ============================================

KAGGLE_DATASET = "dbdmobile/myanimelist-dataset"

# Fichiers utilisés dans le dataset
ANIME_FILE = "anime-dataset-2023.csv"
RATINGS_FILE = "users-score-2023.csv"

# Nombre de notes à conserver
MAX_RATINGS = 1000

# Nombre maximal de lignes de ratings à examiner
MAX_RATING_ROWS = 1_000_000

# Taille des blocs de lecture
CHUNK_SIZE = 100_000


def configure_kaggle():
    """
    Prépare l'accès à Kaggle sans jamais planter si le fichier
    local kaggle.json est absent ou illisible.
    """

    # 1. Identifiants depuis Streamlit Secrets
    try:
        secrets = st.secrets

        username = str(
            secrets.get("KAGGLE_USERNAME", "") or ""
        ).strip()

        key = str(
            secrets.get("KAGGLE_KEY", "") or ""
        ).strip()

        token = str(
            secrets.get("KAGGLE_API_TOKEN", "") or ""
        ).strip()

        if username and key:
            os.environ["KAGGLE_USERNAME"] = username
            os.environ["KAGGLE_KEY"] = key
        elif token:
            os.environ["KAGGLE_API_TOKEN"] = token

    except Exception:
        pass

    # 2. Fichier local kaggle.json (lecture protégée)
    has_credentials = (
        bool(os.environ.get("KAGGLE_USERNAME"))
        and bool(os.environ.get("KAGGLE_KEY"))
    ) or bool(os.environ.get("KAGGLE_API_TOKEN"))

    if not has_credentials:

        try:
            creds_file = Path.home() / ".kaggle" / "kaggle.json"
            content = json.loads(
                creds_file.read_text(encoding="utf-8")
            )

            username = str(content.get("username", "")).strip()
            key = str(content.get("key", "")).strip()

            if username and key:
                os.environ["KAGGLE_USERNAME"] = username
                os.environ["KAGGLE_KEY"] = key

        except Exception:
            # Fichier absent ou illisible : Kaggle reste accessible
            # pour les datasets publics.
            pass

    # 3. Dossier de configuration accessible en écriture
    if "KAGGLE_CONFIG_DIR" not in os.environ:
        config_dir = Path(tempfile.gettempdir()) / "kaggle_config"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLE_CONFIG_DIR"] = str(config_dir)

    # 4. Éviter le plantage si ~/.kaggle/kaggle.json est illisible
    try:
        import kagglesdk.kaggle_http_client as kaggle_http_client

        original_get_apikey_creds = kaggle_http_client._get_apikey_creds

        def safe_get_apikey_creds():
            try:
                return original_get_apikey_creds()
            except OSError:
                return None

        kaggle_http_client._get_apikey_creds = safe_get_apikey_creds

    except Exception:
        pass


configure_kaggle()


# ============================================
# 3. TÉLÉCHARGEMENT DES FICHIERS KAGGLE
# ============================================

def download_kaggle_file(filename):
    """
    Télécharge uniquement le fichier demandé.
    KaggleHub gère son propre cache sur disque.
    """

    file_path = kagglehub.dataset_download(
        KAGGLE_DATASET,
        path=filename
    )

    return Path(file_path)


# ============================================
# 4. CHARGEMENT DU DATASET ANIME
# ============================================

@st.cache_data(show_spinner=False)
def load_anime_data():

    anime_file = download_kaggle_file(ANIME_FILE)

    df = pd.read_csv(anime_file)

    # Vérification des colonnes
    required_columns = [
        "anime_id",
        "Name",
        "Genres",
        "Type"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Colonnes manquantes : "
            + ", ".join(missing)
        )

    # Supprimer les noms manquants
    df = df.dropna(
        subset=["Name"]
    ).copy()

    # Supprimer les doublons
    df = df.drop_duplicates(
        subset=["anime_id"]
    )

    # Suppression des identifiants indésirables
    ids_to_delete = [
        54618,
        55351,
        55610,
        55582
    ]

    df = df[
        ~df["anime_id"].isin(ids_to_delete)
    ].copy()

    df = df.reset_index(drop=True)

    # Colonnes facultatives
    optional_columns = [
        "Producers",
        "Studios",
        "Episodes",
        "Duration",
        "Premiered",
        "Aired",
        "Score",
        "Rating",
        "Popularity",
        "Members"
    ]

    for col in optional_columns:

        if col not in df.columns:
            df[col] = np.nan

    return df


# ============================================
# 5. SÉLECTION DES 1000 RATINGS
# ============================================

@st.cache_data(show_spinner=False)
def load_relevant_ratings(
    anime_ids,
    max_ratings=1000,
    max_rows=1_000_000
):

    rating_file = download_kaggle_file(RATINGS_FILE)

    valid_anime_ids = set(anime_ids)

    selected_chunks = []

    scanned_rows = 0

    collected_rows = 0

    # Lire progressivement le fichier
    reader = pd.read_csv(
        rating_file,
        chunksize=CHUNK_SIZE,
        usecols=[
            "user_id",
            "anime_id",
            "rating"
        ]
    )

    for chunk in reader:

        # Limiter le nombre de lignes examinées
        remaining_rows = max_rows - scanned_rows

        if remaining_rows <= 0:
            break

        chunk = chunk.head(
            remaining_rows
        ).copy()

        scanned_rows += len(chunk)

        # Conversion numérique
        chunk["anime_id"] = pd.to_numeric(
            chunk["anime_id"],
            errors="coerce"
        )

        chunk["rating"] = pd.to_numeric(
            chunk["rating"],
            errors="coerce"
        )

        # Supprimer les valeurs manquantes
        chunk = chunk.dropna(
            subset=[
                "user_id",
                "anime_id",
                "rating"
            ]
        )

        # Exclure les notes -1
        chunk = chunk[
            chunk["rating"] != -1
        ]

        # Garder uniquement les animés existants
        chunk = chunk[
            chunk["anime_id"].isin(
                valid_anime_ids
            )
        ]

        if not chunk.empty:

            selected_chunks.append(chunk)

            collected_rows += len(chunk)

        # Arrêter si suffisamment de notes sont disponibles
        if collected_rows >= max_ratings:
            break

    # Supprimer le gros fichier local après lecture
    try:
        rating_file.unlink()
    except OSError:
        pass

    if not selected_chunks:

        return pd.DataFrame(
            columns=[
                "user_id",
                "anime_id",
                "rating"
            ]
        )

    ratings_df = pd.concat(
        selected_chunks,
        ignore_index=True
    )

    # Supprimer les évaluations en double
    ratings_df = ratings_df.drop_duplicates(
        subset=[
            "user_id",
            "anime_id"
        ]
    )

    # Sélection aléatoire reproductible
    ratings_df = ratings_df.sample(
        n=min(
            max_ratings,
            len(ratings_df)
        ),
        random_state=42
    )

    ratings_df = ratings_df.reset_index(
        drop=True
    )

    return ratings_df


# ============================================
# 6. CONVERSION DE LA DURÉE
# ============================================

def convert_to_minutes(duration):

    if pd.isna(duration):
        return np.nan

    text = str(duration).strip().lower()

    if text in ["unknown", "?", ""]:
        return np.nan

    hours = re.search(
        r"(\d+)\s*hr",
        text
    )

    minutes = re.search(
        r"(\d+)\s*min",
        text
    )

    total = 0

    if hours:
        total += int(hours.group(1)) * 60

    if minutes:
        total += int(minutes.group(1))

    return total if hours or minutes else np.nan


def extract_year(value):

    match = re.search(
        r"\d{4}",
        str(value)
    )

    return int(match.group()) if match else np.nan


# ============================================
# 7. CONSTRUCTION DU SYSTÈME DE RECOMMANDATION
# ============================================

@st.cache_resource(show_spinner=False)
def prepare_recommendation_system():

    df = load_anime_data()

    # ----------------------------------------
    # Variables textuelles
    # ----------------------------------------

    text_columns = [
        "Genres",
        "Producers",
        "Studios",
        "Type",
        "Rating"
    ]

    for col in text_columns:

        df[col] = df[col].fillna(
            ""
        ).astype(str)

    df["description"] = df[
        text_columns
    ].agg(
        " ".join,
        axis=1
    )

    df["description"] = df[
        "description"
    ].replace(
        "",
        "unknown"
    )

    vectorizer = TfidfVectorizer(
        max_features=30000,
        token_pattern=r"(?u)\b\w+\b"
    )

    text_features = vectorizer.fit_transform(
        df["description"]
    )

    # ----------------------------------------
    # Variables numériques
    # ----------------------------------------

    df["Duration"] = df[
        "Duration"
    ].apply(
        convert_to_minutes
    )

    df["Aired_start"] = df[
        "Aired"
    ].apply(
        extract_year
    )

    df["Premiered_year"] = df[
        "Premiered"
    ].apply(
        extract_year
    )

    numeric_columns = [
        "Episodes",
        "Duration",
        "Premiered_year",
        "Aired_start",
        "Score",
        "Popularity",
        "Members"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    numeric_data = df[
        numeric_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric_data = numeric_data.fillna(
        numeric_data.median()
    )

    numeric_data = numeric_data.fillna(0)

    scaler = MinMaxScaler()

    numeric_features = scaler.fit_transform(
        numeric_data
    )

    numeric_features = csr_matrix(
        numeric_features
    )

    # ----------------------------------------
    # Fusion des caractéristiques
    # ----------------------------------------

    final_features = hstack(
        [
            text_features,
            numeric_features
        ],
        format="csr"
    )

    # ----------------------------------------
    # Modèle NearestNeighbors
    # ----------------------------------------

    model = NearestNeighbors(
        n_neighbors=min(11, len(df)),
        metric="cosine",
        algorithm="brute"
    )

    model.fit(final_features)

    return df, final_features, model


# ============================================
# 8. FONCTION DE RECOMMANDATION
# ============================================

def recommend_anime(
    index,
    df,
    features,
    model,
    number=10
):

    anime_vector = features[index]

    distances, neighbors = model.kneighbors(
        anime_vector,
        n_neighbors=min(
            number + 1,
            len(df)
        )
    )

    recommendations = []

    for distance, neighbor in zip(
        distances[0],
        neighbors[0]
    ):

        if neighbor == index:
            continue

        anime = df.iloc[neighbor]

        similarity = max(
            0,
            1 - float(distance)
        ) * 100

        recommendations.append({

            "Titre": anime["Name"],
            "Type": anime["Type"],
            "Genres": anime["Genres"],
            "Score": anime["Score"],
            "Similarité (%)": round(
                similarity,
                2
            )

        })

    return pd.DataFrame(
        recommendations
    )


# ============================================
# 9. CHARGEMENT DES DONNÉES
# ============================================

st.sidebar.header("⚙️ Configuration")

try:

    with st.spinner(
        "Téléchargement du dataset depuis Kaggle..."
    ):

        df = load_anime_data()

except Exception as error:

    st.error(
        f"Erreur pendant le chargement du dataset : {error}"
    )

    st.info(
        "Vérifie l'accès au dataset Kaggle et les identifiants Kaggle. "
        "Sur Streamlit Cloud, ajoute KAGGLE_USERNAME et KAGGLE_KEY "
        "dans les Secrets de l'application."
    )

    st.stop()


try:

    with st.spinner(
        "Sélection des 1000 ratings pertinents..."
    ):

        ratings_df = load_relevant_ratings(
            tuple(df["anime_id"].tolist()),
            max_ratings=MAX_RATINGS,
            max_rows=MAX_RATING_ROWS
        )

except Exception as error:

    ratings_df = pd.DataFrame(
        columns=[
            "user_id",
            "anime_id",
            "rating"
        ]
    )

    st.sidebar.warning(
        f"Ratings non chargés : {error}"
    )


try:

    with st.spinner(
        "Construction du modèle de recommandation..."
    ):

        df, features, model = prepare_recommendation_system()

except Exception as error:

    st.error(
        f"Erreur pendant la construction du modèle : {error}"
    )

    st.stop()


st.sidebar.success(
    "Datasets chargés avec succès !"
)


if len(df) < 2:

    st.error(
        "Le dataset doit contenir au moins deux animés."
    )

    st.stop()


# ============================================
# 10. TABLEAU DE BORD
# ============================================

st.subheader(
    "📊 Aperçu des données"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Nombre d'animés",
    f"{len(df):,}"
)

col2.metric(
    "Ratings conservés",
    f"{len(ratings_df):,}"
)

average_score = pd.to_numeric(
    df["Score"],
    errors="coerce"
).mean()

col3.metric(
    "Score moyen",
    f"{average_score:.2f}/10"
    if pd.notna(average_score)
    else "Non disponible"
)

col4.metric(
    "Nombre de genres",
    df["Genres"].dropna().str.split(",").explode().nunique()
)

st.divider()


# ============================================
# 11. EXPLORATION DES RATINGS
# ============================================

with st.expander(
    "⭐ Consulter les ratings sélectionnés"
):

    if ratings_df.empty:

        st.warning(
            "Aucune note valide trouvée."
        )

    else:

        st.dataframe(
            ratings_df,
            use_container_width=True,
            hide_index=True
        )

        st.write(
            f"Nombre de notes : {len(ratings_df)}"
        )


# ============================================
# 12. RECHERCHE D'ANIMÉS
# ============================================

st.subheader(
    "🔎 Rechercher un animé"
)

search = st.text_input(
    "Saisis le nom d'un animé",
    placeholder="Exemple : Naruto"
)

if search:

    filtered_df = df[
        df["Name"].str.contains(
            search,
            case=False,
            na=False,
            regex=False
        )
    ]

else:

    filtered_df = df


st.write(
    f"**{len(filtered_df):,} animé(s) trouvé(s)**"
)

display_columns = [
    col for col in [
        "Name",
        "Type",
        "Genres",
        "Score",
        "Episodes"
    ]
    if col in filtered_df.columns
]

st.dataframe(
    filtered_df[display_columns].head(20),
    use_container_width=True,
    hide_index=True
)


# ============================================
# 13. SÉLECTION D'UN ANIMÉ
# ============================================

st.divider()

st.subheader(
    "🎯 Obtenir des recommandations"
)

if filtered_df.empty:

    st.warning(
        "Aucun animé ne correspond à ta recherche."
    )

    st.stop()


anime_options = filtered_df.index.tolist()

selected_index = st.selectbox(
    "Choisis un animé :",
    options=anime_options,
    format_func=lambda i: df.loc[i, "Name"]
)


# ============================================
# 14. INFORMATIONS SUR L'ANIMÉ
# ============================================

selected_anime = df.loc[
    selected_index
]

st.markdown(
    "### 🎬 Animé sélectionné"
)

st.write(
    f"## {selected_anime['Name']}"
)

col1, col2 = st.columns(2)

with col1:

    st.write(
        f"**Type :** {selected_anime['Type']}"
    )

    st.write(
        f"**Genres :** {selected_anime['Genres']}"
    )

    st.write(
        f"**Épisodes :** {selected_anime['Episodes']}"
    )

with col2:

    st.write(
        f"**Score :** {selected_anime['Score']}"
    )

    st.write(
        f"**Studio(s) :** {selected_anime['Studios']}"
    )

    st.write(
        f"**Producteur(s) :** {selected_anime['Producers']}"
    )


# ============================================
# 15. GÉNÉRER LES RECOMMANDATIONS
# ============================================

number_recommendations = st.slider(
    "Nombre de recommandations",
    min_value=1,
    max_value=min(10, len(df) - 1),
    value=min(10, len(df) - 1)
)

if st.button(
    "✨ Trouver des animés similaires",
    type="primary"
):

    with st.spinner(
        "Recherche des animés similaires..."
    ):

        recommendations = recommend_anime(
            selected_index,
            df,
            features,
            model,
            number=number_recommendations
        )

    st.divider()

    st.subheader(
        "🍿 Tes recommandations"
    )

    if recommendations.empty:

        st.warning(
            "Aucune recommandation disponible."
        )

    else:

        for i, anime in recommendations.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### {i + 1}. {anime['Titre']}"
                )

                st.write(
                    f"**Type :** {anime['Type']}"
                )

                st.write(
                    f"**Genres :** {anime['Genres']}"
                )

                st.write(
                    f"**Score :** {anime['Score']}"
                )

                similarity = float(
                    anime["Similarité (%)"]
                )

                st.write(
                    f"**Similarité estimée : "
                    f"{similarity:.2f} %**"
                )

                st.progress(
                    min(
                        max(similarity / 100, 0),
                        1
                    )
                )


# ============================================
# 16. À PROPOS DU PROJET
# ============================================

with st.expander(
    "ℹ️ À propos du projet"
):

    st.write("""
    **Anime Recommender System**

    Cette application utilise le Content-Based Filtering
    pour proposer des animés similaires.

    **Techniques utilisées :**

    - KaggleHub pour télécharger les datasets.
    - Pandas pour nettoyer et préparer les données.
    - TF-IDF pour les caractéristiques textuelles.
    - MinMaxScaler pour les caractéristiques numériques.
    - NearestNeighbors pour rechercher les animés similaires.
    - Similarité cosinus pour comparer les animés.

    **Optimisation des ratings :**

    - Téléchargement du seul fichier de notes nécessaire.
    - Lecture par blocs de 100 000 lignes.
    - Examen d'un maximum de 1 000 000 de lignes.
    - Exclusion des notes manquantes et des notes -1.
    - Conservation des notes associées aux animés du dataset.
    - Sélection aléatoire de 1 000 évaluations maximum.

    Le pourcentage de similarité est un indicateur
    calculé à partir de la distance cosinus.
    """)
