import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- CONFIGURATION ---
DATA_PATH = 'data/result.csv'
OUTPUT_DIR = 'outputs'

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def load_and_clean_data(filepath):
    """
    Charge les données, nettoie les incohérences et optimise la mémoire.
    """
    print(f"--- 1. CHARGEMENT ET NETTOYAGE ({filepath}) ---")

    try:
        df = pd.read_csv(filepath, sep=';')
    except FileNotFoundError:
        print(f"ERREUR CRITIQUE: Le fichier {filepath} est introuvable.")
        return None

    text_cols = ['canal_recommande', 'campaign_success', 'recommended_product']
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    df['recommended_product'] = df['recommended_product'].replace({'fornite': 'fortnite'})
    df['campaign_success'] = df['campaign_success'] == 'true'

    if 'age' in df.columns:
        median_age = df['age'].median()
        df['age'] = df['age'].fillna(median_age)

    if 'football_interest_score' in df.columns:
        df['football_interest_score'] = df['football_interest_score'].fillna(0)

    df = df[df['recommended_product'] != 'nan']

    df['age'] = df['age'].astype('int8')
    score_cols = ['gaming_interest_score', 'insta_design_interest_score', 'football_interest_score']
    for col in score_cols:
        if col in df.columns:
            df[col] = df[col].astype('float32')

    print(f"Données nettoyées et optimisées : {df.shape[0]} lignes.")
    print(df.info())
    return df


def detect_anomalies(df, column):
    """
    Détecte les anomalies via IQR et retourne une copie propre des données.
    """
    print(f"\n--- 2. DÉTECTION D'ANOMALIES ({column}) ---")

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    anomalies = df[(df[column] < lower_bound) | (df[column] > upper_bound)]

    # CORRECTION 1 : Ajout de .copy() pour éviter le SettingWithCopyWarning plus tard
    normales = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()

    print(f"Anomalies détectées : {len(anomalies)} (Seuils: {lower_bound:.2f} - {upper_bound:.2f})")

    plt.figure(figsize=(10, 6))
    plt.scatter(normales.index, normales[column], c='blue', label='Normal', alpha=0.6, s=15)
    plt.scatter(anomalies.index, anomalies[column], c='red', label='Anomalie', marker='x', s=50)

    plt.axhline(y=lower_bound, color='green', linestyle='--', label='Seuils IQR')
    plt.axhline(y=upper_bound, color='green', linestyle='--')

    plt.title(f"Détection d'anomalies : {column}")
    plt.legend()
    plt.ylabel("Score")
    plt.xlabel("Index Utilisateur")

    outfile = os.path.join(OUTPUT_DIR, f'anomalies_{column}.png')
    plt.savefig(outfile)
    print(f"Graphique sauvegardé : {outfile}")
    plt.close()

    return normales


def analyze_stats_and_storytelling(df):
    """
    Génère les KPIs et les graphiques.
    """
    print("\n--- 3. ANALYSE STATISTIQUE & STORYTELLING ---")

    bins = [18, 25, 45, 60, 100]
    labels = ['19-25 ans', '26-45 ans', '46-60 ans', '60+ ans']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

    # CORRECTION 2 : Ajout de observed=True pour éviter le FutureWarning Pandas
    pivot_success = df.pivot_table(
        index='age_group',
        columns='canal_recommande',
        values='campaign_success',
        aggfunc='mean',
        observed=True
    )

    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot_success, annot=True, fmt=".1%", cmap="RdYlGn", cbar_kws={'label': 'Taux de Succès'})
    plt.title("Vulnérabilité aux attaques par Âge et Canal")

    outfile_heatmap = os.path.join(OUTPUT_DIR, 'kpi_vulnerabilite_heatmap.png')
    plt.savefig(outfile_heatmap)
    print(f"Heatmap sauvegardée : {outfile_heatmap}")
    plt.close()

    plt.figure(figsize=(8, 6))
    # CORRECTION 3 : Ajout de hue=... et legend=False pour éviter le FutureWarning Seaborn
    sns.boxplot(
        x='campaign_success',
        y='gaming_interest_score',
        data=df,
        hue='campaign_success',
        legend=False,
        palette="Set2"
    )
    plt.title("Score Gaming des victimes (True) vs non-victimes (False)")
    plt.xlabel("Campagne Réussie ?")
    plt.ylabel("Score d'intérêt Gaming")

    outfile_boxplot = os.path.join(OUTPUT_DIR, 'kpi_gaming_correlation.png')
    plt.savefig(outfile_boxplot)
    print(f"Boxplot sauvegardé : {outfile_boxplot}")
    plt.close()


def bonus_recommendation_model(age, gaming_score):
    if 26 <= age <= 45 and gaming_score > 50:
        return "Facebook - Phishing 'Skins Fortnite Gratuits'"
    elif age > 45:
        return "Email - Phishing 'Alerte Sécurité Compte'"
    elif 19 <= age <= 25:
        return "Instagram - Arnaque Influenceur"
    else:
        return "SMS - Approche générique"


if __name__ == "__main__":
    df = load_and_clean_data(DATA_PATH)

    if df is not None:
        df_clean = detect_anomalies(df, 'gaming_interest_score')
        analyze_stats_and_storytelling(df_clean)

        print("\n--- 4. DÉMONSTRATION DU MODÈLE (BONUS) ---")
        test_age = 32
        test_score = 75
        attack = bonus_recommendation_model(test_age, test_score)
        print(f"Pour un profil de {test_age} ans avec un score gaming de {test_score} :")
        print(f"--> ATTAQUE RECOMMANDÉE : {attack}")

    print("\n✅ TRAITEMENT TERMINÉ. Ouvre le dossier 'outputs/' pour récupérer tes preuves.")