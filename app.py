import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="EA4 Esports Deployment", layout="wide")
st.title("EA4 - Deployment del modelo de clasificación")
st.write("Predicción de MVP Award")

with open('best_model_ea4.pkl', 'rb') as f:
    model = pickle.load(f)

player_id = st.number_input('player_id', min_value=1, value=160)
team_name = st.selectbox('team_name', ['Titan Esports', 'Team Alpha', 'Team Nova', 'Phantom Squad', 'Red Vortex', 'CyberX'])
player_role = st.selectbox('player_role', ['Flex', 'Support', 'IGL', 'Sniper', 'Entry Fragger'])
map_played = st.selectbox('map_played', ['Dust Arena', 'Neon City', 'Desert Storm', 'Skyline', 'Frozen Base'])
match_type = st.selectbox('match_type', ['Group Stage', 'Qualifier', 'Playoff', 'Semi-Final', 'Final'])
kills = st.number_input('kills', min_value=0, value=18)
assists = st.number_input('assists', min_value=0, value=6)
deaths = st.number_input('deaths', min_value=0, value=7)
accuracy_percent = st.number_input('accuracy_percent', min_value=0.0, max_value=100.0, value=40.43)
reaction_time_ms = st.number_input('reaction_time_ms', min_value=0.0, value=192.28)
fatigue_index = st.number_input('fatigue_index', min_value=0.0, max_value=1.0, value=0.52)

input_df = pd.DataFrame([{
    'player_id': player_id,
    'team_name': team_name,
    'player_role': player_role,
    'map_played': map_played,
    'match_type': match_type,
    'kills': kills,
    'assists': assists,
    'deaths': deaths,
    'accuracy_percent': accuracy_percent,
    'reaction_time_ms': reaction_time_ms,
    'fatigue_index': fatigue_index
}])

if st.button('Predecir MVP'):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    label = 'Yes' if pred == 1 else 'No'
    st.success(f'Predicción: {label}')
    st.info(f'Probabilidad de ser MVP: {prob:.2%}')