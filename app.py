import streamlit as st
from features import load_artifacts, predict_match, suggest_picks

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

tab_predict, tab_draft, tab_about = st.tabs(["Predict", "Draft", "About"])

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

PICK_ORDER = [1, 2, 2, 1, 1, 2]   # team picking at each step if Team 1 picks first (1-2-2-1)

with tab_draft:
    st.subheader("Under Construction")
    # st.subheader("Draft simulator")
    # c1, c2 = st.columns(2)
    # d_mode = c1.selectbox("Mode", modes, index=None, key="d_mode",
    #                       format_func=mode_label, placeholder="Choose a mode")
    # d_maps = sorted(m for m, md in map_mode.items() if md == d_mode) if d_mode else []
    # d_map = c2.selectbox("Map", d_maps, index=None, key="d_map", disabled=not d_mode,
    #                      placeholder="Choose a mode first" if not d_mode else "Choose a map")
    # first = st.radio("Team with first pick", [1, 2], format_func=lambda t: f"Team {t}",
    #                  horizontal=True, key="first",
    #                  on_change=lambda: st.session_state.update(picks=[]))
    # banned = st.multiselect("Banned brawlers", brawlers, format_func=str.title, key="bans")

    # picks = st.session_state.setdefault("picks", [])      # list of (team, brawler)
    # order = PICK_ORDER if first == 1 else [3 - t for t in PICK_ORDER]
    # team1 = [b for t, b in picks if t == 1]
    # team2 = [b for t, b in picks if t == 2]

    # l, r = st.columns(2)
    # l.markdown("**Team 1:** " + (", ".join(b.title() for b in team1) or "—"))
    # r.markdown("**Team 2:** " + (", ".join(b.title() for b in team2) or "—"))

    # if d_map and len(picks) < 6:
    #     turn = order[len(picks)]
    #     st.markdown(f"### Team {turn} to pick")
    #     used = set(team1) | set(team2) | set(banned)
    #     free = [b for b in brawlers if b not in used]
    #     choice = st.selectbox("Pick a brawler", free, index=None, format_func=str.title,
    #                           key=f"choice{len(picks)}", placeholder="Choose a brawler")
    #     b1, b2 = st.columns(2)
    #     if b1.button("Lock in pick", disabled=choice is None):
    #         picks.append((turn, choice))
    #         st.rerun()
    #     if b2.button("Suggest best pick"):
    #         with st.spinner("Scoring candidates..."):
    #             s = suggest_picks(booster, meta, team1, team2, d_map, turn, banned=banned)
    #         st.dataframe(pd.DataFrame({"Brawler": s.index.str.title(),
    #                                    "Estimated win chance (%)": (s.values * 100).round(1)}),
    #                      hide_index=True)
    # elif d_map and len(picks) == 6:
    #     p = predict_match(booster, meta, team1, team2, d_map)
    #     st.metric("Team 1 win probability", f"{p:.0%}")

    # if st.button("Reset draft"):
    #     picks.clear()
    #     st.rerun()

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