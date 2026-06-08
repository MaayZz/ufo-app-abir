"""
Script d'entraînement pour le projet UFO - Tâche 1
Charge la base de données ufo.csv, filtre les données, encode les pays,
entraîne une Régression Logistique avec scikit-learn et sauvegarde le modèle dans ufo-model.pkl.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def train():
    data_path = 'data/ufos.csv'
    if not os.path.exists(data_path):
        print(f"❌ Error: Data file not found at {data_path}")
        return

    print("⏳ Loading UFO dataset...")
    ufos = pd.read_csv(data_path)
    
    # Sélectionner et renommer les colonnes
    ufos = pd.DataFrame({
        'Seconds': ufos['duration (seconds)'], 
        'Country': ufos['country'],
        'Latitude': ufos['latitude'],
        'Longitude': ufos['longitude']
    })
    
    # Nettoyage des valeurs manquantes et filtrage par durée de signal (1 à 60s)
    ufos.dropna(inplace=True)
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    # Encodage du pays (Target variable)
    # L'ordre d'encodage officiel : ["Australia", "Canada", "Germany", "UK", "US"]
    encoder = LabelEncoder()
    ufos['Country'] = encoder.fit_transform(ufos['Country'])
    
    print("Classes encodées :", encoder.classes_)
    
    # Séparation des features (X) et de la target (y)
    selected_features = ['Seconds', 'Latitude', 'Longitude']
    X = ufos[selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    # Entraîner le modèle de Régression Logistique
    print("🧠 Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Validation du modèle
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print("📊 Evaluation Report:")
    print(classification_report(y_test, predictions))
    print(f"🎯 Model Accuracy on test set: {acc * 100:.2f}%")
    
    # Sauvegarde du modèle via pickle
    model_filename = 'ufo-model.pkl'
    with open(model_filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"🎉 Model saved successfully as '{model_filename}'!")

if __name__ == "__main__":
    train()
