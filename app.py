import streamlit as st
import requests
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="AI Music Finder", page_icon="🎧", layout="centered")
st.title("🎧 AI Jamendo Music Explorer")
st.write("Cerca musica royalty-free su Jamendo con l'IA semantica.")

with st.sidebar:
    st.header("🔑 Configurazione")
    client_id = st.text_input("Jamendo Client ID", type="password")
    top_n = st.slider("Numero di brani", 1, 10, 5)

@st.cache_resource
def load_ai():
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data(ttl=600, show_spinner=False)
def fetch_tracks(cid, limit=50):
    api_url = "https" + "://api." + "jamendo" + ".com/v3.0/tracks/"
    params = {
        "client_id": cid,
        "format": "json",
        "limit": limit,
        "include": "musicinfo+licenses",
        "boost": "popularity_month",
        "audioformat": "mp32",
        "audiodlformat": "mp32",
    }
    res = requests.get(api_url, params=params, timeout=15)
    res.raise_for_status()
    valid = []
    for item in res.json().get("results", []):
        if item.get("audiodownload_allowed") and item.get("audiodownload"):
            tags = item.get("musicinfo", {}).get("tags", {})
            words = tags.get("genres", []) + tags.get("instruments", []) + tags.get("vartags", [])
            item["profile"] = f"{item.get('name', '')} {' '.join(words)}".strip()
            valid.append(item)
    return valid

def rank_tracks(model, query, tracks, k=5):
    if not tracks:
        return []
    q_emb = model.encode(query, convert_to_tensor=True)
    t_emb = model.encode([t["profile"] for t in tracks], convert_to_tensor=True)
    scores = util.cos_sim(q_emb, t_emb)[0]
    ranked = [(tracks[i], float(scores[i])) for i in range(len(tracks))]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:k]

@st.cache_data(show_spinner=False)
def get_mp3(dl_url):
    r = requests.get(dl_url, timeout=20)
    r.raise_for_status()
    return r.content

if not client_id:
    st.warning("👈 Inserisci il tuo Client ID nella barra laterale.")
else:
    model = load_ai()
    query = st.text_input("Che musica cerchi?", placeholder="Es. Piano rilassante o beat elettronico...")
    if query:
        with st.spinner("Ricerca e analisi IA..."):
            try:
                tracks = fetch_tracks(client_id)
                results = rank_tracks(model, query, tracks, k=top_n)
                for track, score in results:
                    with st.container(border=True):
                        st.subheader(track["name"])
                        st.caption(f"Artista: {track['artist_name']} | Affinità: {max(0, int(score * 100))}%")
                        st.audio(track["audio"], format="audio/mp3")
                        mp3_data = get_mp3(track["audiodownload"])
                        fname = "".join(c for c in track["name"] if c.isalnum() or c in " _-").strip()
                        st.download_button("⬇️ Scarica MP3", mp3_data, f"{fname}.mp3", "audio/mpeg", key=f"dl_{track['id']}")
            except Exception as err:
                st.error(f"Errore: {err}")
