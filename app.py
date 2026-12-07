import streamlit as st
from features import load_artifacts, predict_match

st.set_page_config(page_title="Brawl Stars Ranked Predictor", layout="centered")

@st.cache_resource
def get_model():
    return load_artifacts()

booster, meta = get_model()
brawlers = sorted(meta["bnames"])
map_mode = meta["map_mode"]
modes = sorted(set(map_mode.values()))

# Edit these to match the mode names the script printed above
MODE_NAMES = {
    "gemGrab": "Gem Grab", "heist": "Heist", "hotZone": "Hot Zone",
    "knockout": "Knockout", "bounty": "Bounty", "brawlBall": "Brawl Ball",
}
mode_label = lambda m: MODE_NAMES.get(m, m)

def team_picker(prefix, n=3):
    """Three dropdowns; a brawler picked in one slot is removed from the others."""
    chosen = []
    for i in range(n):
        others = {st.session_state.get(f"{prefix}{j}") for j in range(n) if j != i}
        options = [b for b in brawlers if b not in others]
        chosen.append(st.selectbox(
            f"Brawler {i + 1}", options, index=None, key=f"{prefix}{i}",
            format_func=str.title, placeholder="Choose a brawler",
        ))
    return chosen

tab_predict, tab_about = st.tabs(["Predict", "About"])

with tab_predict:
    st.title("Brawl Stars Ranked Draft Predictor")

    c1, c2 = st.columns(2)
    mode = c1.selectbox("Mode", modes, index=None, format_func=mode_label,
                        placeholder="Choose a mode")
    map_options = sorted(m for m, md in map_mode.items() if md == mode) if mode else []
    map_name = c2.selectbox("Map", map_options, index=None,
                            placeholder="Choose a mode first" if not mode else "Choose a map",
                            disabled=not mode)

    left, right = st.columns(2)
    with left:
        st.subheader("Team 1")
        team1 = team_picker("a")
    with right:
        st.subheader("Team 2")
        team2 = team_picker("b")

    if st.button("Predict", type="primary"):
        if map_name is None or None in team1 or None in team2:
            st.error("Choose a mode, a map, and all six brawlers.")
        else:
            p = predict_match(booster, meta, team1, team2, map_name)
            st.metric("Team 1 win probability", f"{p:.0%}")
            st.progress(p)
            if abs(p - 0.5) < 0.04:
                st.info("Too close to call. The draft alone doesn't separate these teams.")

with tab_about:
    st.markdown("""
**About me:** This is a machine learning model that uses a lightGMB regressor trained on all
Brawl Stars Ranked matches with a minimum average rank of Legendary 1. The model gives the chance
for one team to win. 

**Limitations:** Each player's skill, cooperation, and in-game execution. As Brawl Stars is a
draft-heavy game, matchups play a big role in determining which team would win in a match. With
this in mind, the model predicts the right team about 60% of the time and is consistently correct
when given a lopsided draft. This model was trained in games of the current season of Ranked.
""")