import joblib
import pandas as pd
import streamlit as st

from data import clean_text

st.set_page_config(page_title="Détecteur de SMS spam", page_icon="📱")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


pipe = load_model()
tfidf = pipe.named_steps["tfidf"]
rf = pipe.named_steps["clf"]
importances = pd.Series(rf.feature_importances_, index=tfidf.get_feature_names_out())

st.title("📱 Détecteur de SMS spam et smishing")
st.caption("Le modèle a appris sur des SMS en anglais : les messages en français "
           "ou en arabe ne sont pas fiablement analysés.")

tab1, tab2 = st.tabs(["Analyser un SMS", "Comparaison des modèles"])

with tab1:
    sms = st.text_area("Colle le texte du SMS", height=120)
    seuil = st.slider("Sensibilité : seuil de décision", 0.2, 0.8, 0.5, 0.05,
                      help="Plus le seuil est bas, plus le modèle signale de spams, "
                           "mais plus il fait de fausses alertes.")

    if st.button("Analyser") and sms.strip():
        clean = clean_text(sms)
        p_spam = float(pipe.predict_proba([clean])[0][1])

        if p_spam >= seuil:
            st.error(f"⚠️ SMS suspect : spam probable ({p_spam:.1%})")
        else:
            st.success(f"✅ SMS probablement normal ({1 - p_spam:.1%} de confiance)")
        st.progress(p_spam, text="Probabilité de spam")

        # Termes du message connus du modèle, classés par importance
        vecteur = tfidf.transform([clean])
        termes = [tfidf.get_feature_names_out()[i] for i in vecteur.nonzero()[1]]
        pesants = importances[termes].sort_values(ascending=False).head(5)

        st.subheader("Termes qui pèsent le plus dans l'analyse")
        if len(pesants) and pesants.iloc[0] > 0.005:
            for terme, poids in pesants.items():
                st.write(f"• **{terme}** (importance {poids:.3f})")
            st.caption("« longnumber », « urltoken » et « currency » remplacent un long "
                       "numéro, un lien et un symbole monétaire.")
        else:
            st.write("Aucun terme caractéristique du spam n'a été repéré.")

        with st.expander("Texte après nettoyage"):
            st.code(clean)

with tab2:
    st.write("Performances des modèles sur le jeu de test (20 %).")
    try:
        st.dataframe(pd.read_csv("results.csv"))
    except FileNotFoundError:
        st.warning("Le fichier results.csv est introuvable.")