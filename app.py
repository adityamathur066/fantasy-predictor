import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from nba_api.stats.endpoints import leaguedashplayerstats

# --- PAGE CONFIG ---
st.set_page_config(page_title="2026-27 Fantasy Predictor", page_icon="🏀", layout="centered")
st.title("🏀 2026-2027 Fantasy Basketball Predictor")
st.write("Train an AI model instantly and generate your custom draft kit.")

# --- STEP 1: FETCH & PROCESS DATA ---
@st.cache_data # This keeps the app fast so it doesn't download data on every click
def load_data():
    stats_past = leaguedashplayerstats.LeagueDashPlayerStats(season='2024-25').get_data_frames()[0]
    stats_recent = leaguedashplayerstats.LeagueDashPlayerStats(season='2025-26').get_data_frames()[0]
    
    for df in [stats_past, stats_recent]:
        df['FAN_PTS'] = (df['PTS']*1 + df['REB']*1.2 + df['AST']*1.5 + df['STL']*3 + df['BLK']*3 - df['TOV']*1)
        
    cols = ['PLAYER_ID', 'PLAYER_NAME', 'MIN', 'GP', 'FAN_PTS']
    merged = pd.merge(stats_past[cols], stats_recent[cols], on='PLAYER_ID', suffixes=('_24_25', '_25_26'))
    return merged, stats_recent[cols]

merged_df, df_recent = load_data()

# --- STEP 2: TRAIN THE MODEL ---
X = merged_df[['MIN_24_25', 'GP_24_25', 'FAN_PTS_24_25']]
y = merged_df['FAN_PTS_25_26']
model = LinearRegression().fit(X, y)

# --- STEP 3: GENERATE PREDICTIONS ---
df_recent['PROJECTED_2026_27'] = model.predict(df_recent[['MIN', 'GP', 'FAN_PTS']])
draft_board = df_recent[['PLAYER_NAME', 'PROJECTED_2026_27']].sort_values(by='PROJECTED_2026_27', ascending=False)

# --- STEP 4: INTERACTIVE UI ---
# Sidebar / Mobile Menu for Navigation
option = st.sidebar.selectbox("Choose View", ["Full Draft Board", "Search Individual Player"])

if option == "Full Draft Board":
    st.subheader("🏆 Predicted Top Players for 2026-2027")
    st.dataframe(draft_board.reset_index(drop=True), use_container_width=True)

elif option == "Search Individual Player":
    st.subheader("🔍 Look up a Player")
    player_list = draft_board['PLAYER_NAME'].tolist()
    selected_player = st.selectbox("Type or select a player:", player_list)
    
    # Get player stats
    player_row = draft_board[draft_board['PLAYER_NAME'] == selected_player]
    predicted_score = player_row['PROJECTED_2026_27'].values[0]
    
    st.metric(label=f"Projected Total Fantasy Points", value=f"{predicted_score:.1f} pts")
