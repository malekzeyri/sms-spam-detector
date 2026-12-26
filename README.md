# Détecteur de SMS spam et smishing

Mini-projet d'Intelligence Artificielle (cybersécurité) : classification de SMS
en « spam » ou « ham » (message normal) avec le machine learning, et interface Streamlit.

## Fichiers
- `data.py` : chargement des données et nettoyage du texte
- `explore.py` : exploration du dataset
- `prepare.py` : séparation train/test et TF-IDF
- `compare.py` : comparaison de 7 algorithmes
- `train.py` : entraînement du modèle final (Random Forest) et sauvegarde
- `app.py` : interface Streamlit

## Dataset
SMS Spam Collection (UCI Machine Learning Repository), 5 574 SMS en anglais.

## Lancer le projet
    pip install -r requirements.txt
    python compare.py
    python train.py
    streamlit run app.py

## Limites
- Le modèle est entraîné sur des SMS en anglais : le français et l'arabe ne sont pas fiables.
- Les spams sans numéro, lien ni symbole monétaire passent plus facilement.
- Le résultat est une estimation, pas une vérification.