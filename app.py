import streamlit as st
import requests
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="AI Jamendo Music Explorer", page_icon="🎧", layout="centered")
st.title("🎧 AI Jamendo Music Explorer")
st.write("Cerca musica royalty-free nel catalogo globale di Jamendo usando l'Intelligenza Artificiale semantica.")

with st.sidebar:
    st.header("🔑 Configurazione API")
    jamendo_client_id = st.text_input(
        "Inserisci il tuo Jamendo Client ID",
        type="password",
        help="Copialo dalla sezione Applications del Jamendo Developer Portal"
    )
    num_risultati = st.slider("Brani da mostrare", min_value=1, max_value=10, value=5)
    st.info("L'IA analizza la tua richiesta in italiano e la confronta semanticamente con generi, strumenti e tag dei brani.")

@st.cache_resource
def carica_modello_ia():
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data(ttl=600, show_spinner=False)
def cerca_su_jamendo(client_id, limite=50):
        url = "https" + "://api." + "jamendo" + ".com/v3.0/tracks/"
    parametri = {
        "client_id": client_id,
        "format": "json",
        "limit": limite,
        "include": "musicinfo+licenses",
        "boost": "popularity_month",
        "audioformat": "mp32",
        "audiodlformat": "mp32"
    }
    risposta = requests.get(url, params=parametri, timeout=15)
    risposta.raise_for_status()
    dati = risposta.json()
    
    brani_validi = []
    for track in dati.get("results", []):
        if track.get("audiodownload_allowed") and track.get("audiodownload"):
            musicinfo = track.get("musicinfo", {})
            tags = musicinfo.get("tags", {})
            generi = " ".join(tags.get("genres", []))
            strumenti = " ".join(tags.get("instruments", []))
            vartags = " ".join(tags.get("vartags", []))
            
            profilo_semantico = f"{track.get('name', '')} {generi} {strumenti} {vartags}".strip()
            track["profilo_semantico"] = profilo_semantico if profilo_semantico else track.get("name", "")
            brani_validi.append(track)
            
    return brani_validi

def classifica_con_ia(modello, prompt_utente, brani, top_k=5):
    if not brani:
        return []
    
    embedding_utente = modello.encode(prompt_utente, convert_to_tensor=True)
    profili_brani = [b["profilo_semantico"] for b in brani]
    embeddings_brani = modello.encode(profili_brani, convert_to_tensor=True)
    
    punteggi = util.cos_sim(embedding_utente, embeddings_brani)[0]
    
    risultati = []
    for idx, score in enumerate(punteggi):
        risultati.append((brani[idx], float(score)))
        
    risultati.sort(key=lambda x: x[1], reverse=True)
    return risultati[:top_k]

@st.cache_data(show_spinner=False)
def scarica_audio_bytes(url_download):
    r = requests.get(url_download, timeout=20)
    r.raise_for_status()
    return r.content

if not jamendo_client_id:
    st.warning("👈 Inserisci il tuo **Jamendo Client ID** nella barra laterale per collegarti al catalogo musicale.")
else:
    with st.spinner("Caricamento modello neurale IA in corso (solo al primo avvio)..."):
        modello_ia = carica_modello_ia()

    prompt_utente = st.text_input(
        "Che atmosfera, genere o attività stai cercando?",
        placeholder="Es. Chitarra acustica rilassante al tramonto, oppure beat elettronico energetico..."
    )

    if prompt_utente:
        with st.spinner("Interrogazione catalogo Jamendo e analisi semantica IA..."):
            try:
                catalogo_reale = cerca_su_jamendo(jamendo_client_id, limite=50)
                if not catalogo_reale:
                    st.info("Nessun brano scaricabile trovato al momento. Riprova.")
                else:
                    migliori_brani = classifica_con_ia(modello_ia, prompt_utente, catalogo_reale, top_k=num_risultati)
                    
                    st.subheader(f"✨ Top {len(migliori_brani)} brani selezionati dall'IA")
                    for brano, score in migliori_brani:
                        with st.container(border=True):
                            col_img, col_info = st.columns([1, 4])
                            with col_img:
                                if brano.get("image"):
                                    st.image(brano["image"], use_container_width=True)
                            with col_info:
                                st.markdown(f"### {brano['name']}")
                                st.caption(f"👤 **{brano['artist_name']}** | 🧠 Affinità IA: **{max(0, int(score * 100))}%**")
                                st.caption(f"🏷️ Tag rilevati: `{brano['profilo_semantico']}`")
                            
                            st.audio(brano["audio"], format="audio/mp3")
                            
                            try:
                                file_bytes = scarica_audio_bytes(brano["audiodownload"])
                                nome_pulito = "".join(c for c in brano["name"] if c.isalnum() or c in (" ", "_", "-")).rstrip()
                                st.download_button(
                                    label="⬇️ Scarica MP3 (Creative Commons)",
                                    data=file_bytes,
                                    file_name=f"{nome_pulito.replace(' ', '_')}.mp3",
                                    mime="audio/mpeg",
                                    key=f"dl_{brano['id']}"
                                )
                            except Exception:
                                st.error("Errore durante la preparazione del download per questo brano.")
                                
            except requests.exceptions.HTTPError as err:
                st.error(f"Errore API Jamendo (controlla che il Client ID sia valido): {err}")
            except Exception as e:
                st.error(f"Si è verificato un errore: {e}")
