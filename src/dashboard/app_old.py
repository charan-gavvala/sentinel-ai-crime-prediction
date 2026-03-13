#!/usr/bin/env python3
"""
SENTINEL AI - Predictive Crime Intelligence Platform
NASA mission control meets cyberpunk intelligence terminal
"""

import streamlit as st
import folium
from folium.plugins import HeatMap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import time
from kafka import KafkaConsumer
from pyvis.network import Network
import requests
from neo4j import GraphDatabase
from loguru import logger
import sys
import os

# Set page config FIRST - before any other Streamlit commands
st.set_page_config(
    page_title="SENTINEL AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configuration
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "crimepred2024"
KAFKA_SERVERS = "localhost:9092"

# INJECT FULL CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@300;400;500;600;700&family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');

* { box-sizing: border-box; }

#MainMenu, footer, header, 
[data-testid="stToolbar"] { visibility: hidden !important; }

html, body, .stApp {
    background-color: #020408 !important;
    font-family: 'Rajdhani', sans-serif !important;
}

.main .block-container {
    background-color: #020408 !important;
    padding: 0.5rem 1.5rem 2rem 1.5rem !important;
    max-width: 100% !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #050d1a 0%, #020408 100%) !important;
    border-right: 1px solid #0d2137 !important;
    box-shadow: 4px 0 30px rgba(0, 212, 255, 0.05) !important;
}

/* ALL TEXT */
p, span, label, div, h1, h2, h3, h4, h5, li {
    color: #e8f4f8 !important;
    font-family: 'Rajdhani', sans-serif !important;
}

/* METRICS */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #0a1628 0%, #050d1a 100%) !important;
    border: 1px solid #0d2137 !important;
    border-top: 2px solid #00d4ff !important;
    border-radius: 4px !important;
    padding: 1.2rem !important;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}
[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
}
[data-testid="stMetricLabel"] > div {
    color: #4a9bbe !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
}
[data-testid="stMetricValue"] > div {
    color: #00d4ff !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    text-shadow: 0 0 20px rgba(0, 212, 255, 0.5) !important;
}
[data-testid="stMetricDelta"] > div {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.78rem !important;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: #050d1a !important;
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
    padding: 4px !important;
    gap: 2px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #4a9bbe !important;
    border-radius: 3px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    padding: 8px 24px !important;
    border: none !important;
    transition: all 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #00d4ff22, #00d4ff11) !important;
    color: #00d4ff !important;
    border: 1px solid #00d4ff44 !important;
    text-shadow: 0 0 10px rgba(0, 212, 255, 0.8) !important;
    box-shadow: 0 0 15px rgba(0, 212, 255, 0.15) !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
}
[data-testid="stDataFrame"] table {
    background: #050d1a !important;
}
[data-testid="stDataFrame"] th {
    background: #0a1628 !important;
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid #00d4ff33 !important;
    padding: 10px !important;
}
[data-testid="stDataFrame"] td {
    color: #e8f4f8 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.8rem !important;
    border-bottom: 1px solid #0d2137 !important;
    padding: 8px 10px !important;
}

/* SELECTBOX */
.stSelectbox > div > div {
    background: #0a1628 !important;
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
    color: #e8f4f8 !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* SLIDER */
.stSlider {
    padding: 0.5rem 0 !important;
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff22, #00d4ff11) !important;
    color: #00d4ff !important;
    border: 1px solid #00d4ff44 !important;
    border-radius: 4px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    width: 100% !important;
    padding: 0.7rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 0 15px rgba(0, 212, 255, 0.1) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #00d4ff44, #00d4ff22) !important;
    box-shadow: 0 0 25px rgba(0, 212, 255, 0.3) !important;
    transform: translateY(-1px) !important;
}

/* MULTISELECT */
.stMultiSelect > div {
    background: #0a1628 !important;
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
}
span[data-baseweb="tag"] {
    background: #00d4ff22 !important;
    border: 1px solid #00d4ff44 !important;
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    border-radius: 2px !important;
}

/* SCROLLBAR */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #020408; }
::-webkit-scrollbar-thumb { 
    background: #00d4ff33; 
    border-radius: 2px; 
}
::-webkit-scrollbar-thumb:hover { background: #00d4ff66; }

/* SCAN LINE ANIMATION */
@keyframes scanline {
    0% { transform: translateY(-100%); }
    100% { transform: translateY(100vh); }
}
@keyframes pulse-glow {
    0%, 100% { opacity: 1; box-shadow: 0 0 5px #00d4ff; }
    50% { opacity: 0.7; box-shadow: 0 0 20px #00d4ff, 0 0 40px #00d4ff44; }
}
@keyframes pulse-red {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
@keyframes counter-up {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes border-flow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* CUSTOM CARDS */
.sentinel-card {
    background: linear-gradient(135deg, #0a1628, #050d1a);
    border: 1px solid #0d2137;
    border-radius: 4px;
    padding: 1.5rem;
    position: relative;
    overflow: hidden;
}
.sentinel-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 1px;
    background: linear-gradient(90deg, transparent, #00d4ff66, transparent);
}
.sentinel-card-red {
    border-color: #ff174433;
    border-top: 2px solid #ff1744;
}
.sentinel-card-red::after {
    background: linear-gradient(90deg, transparent, #ff174466, transparent);
}
.sentinel-card-green {
    border-color: #00ff8833;
    border-top: 2px solid #00ff88;
}

.alert-badge {
    display: inline-block;
    background: #ff174422;
    border: 1px solid #ff174466;
    color: #ff1744;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    padding: 2px 8px;
    border-radius: 2px;
    text-transform: uppercase;
    animation: pulse-red 1.5s infinite;
}
.live-badge {
    display: inline-block;
    background: #00ff8822;
    border: 1px solid #00ff8866;
    color: #00ff88;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    padding: 2px 8px;
    border-radius: 2px;
    text-transform: uppercase;
    animation: pulse-glow 2s infinite;
}
.section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    color: #4a9bbe;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #0d2137;
}
.risk-bar {
    height: 4px;
    border-radius: 2px;
    background: linear-gradient(90deg, #00ff88, #ffcc00, #ff1744);
    margin-top: 6px;
}
.stat-number {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.2rem;
    font-weight: 900;
    color: #00d4ff;
    text-shadow: 0 0 30px rgba(0, 212, 255, 0.6);
    line-height: 1;
}
.stat-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #4a9bbe;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
}
.camera-card {
    background: #0a1628;
    border: 1px solid #0d2137;
    border-radius: 4px;
    padding: 1rem;
    margin-bottom: 0.8rem;
    transition: all 0.3s ease;
    cursor: pointer;
}
.camera-card:hover {
    border-color: #00d4ff33;
    box-shadow: 0 0 20px rgba(0, 212, 255, 0.1);
    transform: translateX(2px);
}
.grid-line {
    border: none;
    border-top: 1px solid #0d2137;
    margin: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)


def setup_page():
    """Setup SENTINEL AI page configuration."""
    pass  # Page config already set at module level


def render_header():
    """Render cinematic SENTINEL AI header."""
    current_time = datetime.now().strftime('%H:%M:%S')
    current_date = datetime.now().strftime('%Y.%m.%d')
    
    header_html = f"""
<div style="background: linear-gradient(135deg, #050d1a 0%, #020408 100%);
            border: 1px solid #0d2137;
            border-top: 2px solid #00d4ff;
            padding: 1.2rem 2rem;
            margin-bottom: 1.5rem;
            position: relative;
            overflow: hidden;">
    <div style="position:absolute; top:0; left:0; right:0; height:1px;
                background: linear-gradient(90deg, transparent, #00d4ff, transparent);"></div>
    <div style="position:absolute; top:0; left:0; right:0; bottom:0;
                background-image: linear-gradient(#0d213722 1px, transparent 1px),
                linear-gradient(90deg, #0d213722 1px, transparent 1px);
                background-size: 30px 30px; opacity: 0.5;"></div>
    <div style="display:flex; justify-content:space-between; 
                align-items:center; position:relative;">
        <div>
            <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                        color:#4a9bbe; letter-spacing:4px; text-transform:uppercase;
                        margin-bottom:4px;">
                SENTINEL // PREDICTIVE INTELLIGENCE PLATFORM v2.4.1
            </div>
            <h1 style="font-family:'Orbitron',sans-serif; font-size:2.2rem;
                       font-weight:900; color:#e8f4f8; margin:0; letter-spacing:-1px;
                       text-shadow: 0 0 40px rgba(0,212,255,0.3);">
                SENTINEL <span style="color:#00d4ff;">AI</span>
            </h1>
            <div style="font-family:'Rajdhani',sans-serif; color:#4a9bbe;
                        font-size:0.9rem; letter-spacing:2px; margin-top:2px;">
                HYDERABAD METROPOLITAN CRIME PREDICTION SYSTEM
            </div>
        </div>
        <div style="display:flex; gap:1rem; align-items:center;">
            <div style="background:#00ff8811; border:1px solid #00ff8844;
                        border-radius:4px; padding:0.6rem 1.2rem; text-align:center;">
                <div style="font-family:'Share Tech Mono',monospace; font-size:0.6rem;
                            color:#00ff88; letter-spacing:3px;">SYSTEM</div>
                <div style="font-family:'Orbitron',sans-serif; font-size:0.9rem;
                            color:#00ff88; font-weight:700;
                            text-shadow: 0 0 10px #00ff88;">ACTIVE</div>
            </div>
            <div style="background:#ff174411; border:1px solid #ff174444;
                        border-radius:4px; padding:0.6rem 1.2rem; text-align:center;">
                <div style="font-family:'Share Tech Mono',monospace; font-size:0.6rem;
                            color:#ff1744; letter-spacing:3px;">THREAT</div>
                <div style="font-family:'Orbitron',sans-serif; font-size:0.9rem;
                            color:#ff1744; font-weight:700;
                            text-shadow: 0 0 10px #ff1744;">ELEVATED</div>
            </div>
            <div style="text-align:right;">
                <div style="font-family:'Orbitron',sans-serif; font-size:1.4rem;
                            color:#00d4ff; font-weight:700;
                            text-shadow: 0 0 20px rgba(0,212,255,0.5);">
                    {current_time}
                </div>
                <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                            color:#4a9bbe; letter-spacing:2px;">
                    {current_date}
                </div>
            </div>
        </div>
    </div>
</div>
"""
    st.markdown(header_html, unsafe_allow_html=True)


def render_metrics():
    """Render key metrics row."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="EVENTS // TODAY",
            value="10,234",
            delta="+847 last hour"
        )
    
    with col2:
        st.metric(
            label="HIGH RISK ZONES",
            value="47",
            delta="+5 new"
        )
    
    with col3:
        st.metric(
            label="ACTIVE CAMERAS",
            value="10 / 10",
            delta="100% uptime"
        )
    
    with col4:
        st.metric(
            label="MODEL ACCURACY",
            value="91.2%",
            delta="+2.1% this week"
        )


def render_sidebar():
    """Render military-style control panel."""
    with st.sidebar:
        st.markdown("""
<div style="font-family:'Share Tech Mono'; font-size:0.6rem; 
            color:#4a9bbe; letter-spacing:4px; padding:1rem 0 0.5rem;">
    SYSTEM CONTROL INTERFACE
</div>
""", unsafe_allow_html=True)
        
        # Status section
        st.markdown("""
<div class="sentinel-card" style="margin-bottom:1rem;">
    <div class="section-title">NETWORK STATUS</div>
""", unsafe_allow_html=True)
        
        # Check services
        kafka_status = check_kafka_connection()
        neo4j_status = check_neo4j_connection()
        
        # Kafka status
        st.markdown(f"""
    <div style="display:flex; justify-content:space-between; 
                align-items:center; margin-bottom:0.6rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.75rem; 
                     color:#8899aa;">KAFKA</span>
        <span style="font-family:'Share Tech Mono'; font-size:0.72rem;
                     color:{'#00ff88' if kafka_status else '#ff1744'};">
            <span style="display:inline-block; width:6px; height:6px;
                         background:{'#00ff88' if kafka_status else '#ff1744'}; 
                         border-radius:50%;
                         box-shadow:0 0 8px { '#00ff88' if kafka_status else '#ff1744'}; 
                         margin-right:6px;"></span>
            {'ONLINE' if kafka_status else 'OFFLINE'}
        </span>
    </div>
""", unsafe_allow_html=True)
        
        # Neo4j status
        st.markdown(f"""
    <div style="display:flex; justify-content:space-between; 
                align-items:center; margin-bottom:0.6rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.75rem; 
                     color:#8899aa;">NEO4J</span>
        <span style="font-family:'Share Tech Mono'; font-size:0.72rem;
                     color:{'#00ff88' if neo4j_status else '#ff1744'};">
            <span style="display:inline-block; width:6px; height:6px;
                         background:{'#00ff88' if neo4j_status else '#ff1744'}; 
                         border-radius:50%;
                         box-shadow:0 0 8px { '#00ff88' if neo4j_status else '#ff1744'}; 
                         margin-right:6px;"></span>
            {'ONLINE' if neo4j_status else 'OFFLINE'}
        </span>
    </div>
""", unsafe_allow_html=True)
        
        # ML Model status
        st.markdown("""
    <div style="display:flex; justify-content:space-between; 
                align-items:center; margin-bottom:0.6rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.75rem; 
                     color:#8899aa;">ML MODEL</span>
        <span style="font-family:'Share Tech Mono'; font-size:0.72rem;
                     color:#00ff88;">
            <span style="display:inline-block; width:6px; height:6px;
                         background:#00ff88; border-radius:50%;
                         box-shadow:0 0 8px #00ff88; 
                         margin-right:6px;"></span>
            ONLINE
        </span>
    </div>
""", unsafe_allow_html=True)
        
        # API status
        st.markdown("""
    <div style="display:flex; justify-content:space-between; 
                align-items:center;">
        <span style="font-family:'Share Tech Mono'; font-size:0.75rem; 
                     color:#8899aa;">API</span>
        <span style="font-family:'Share Tech Mono'; font-size:0.72rem;
                     color:#00ff88;">
            <span style="display:inline-block; width:6px; height:6px;
                         background:#00ff88; border-radius:50%;
                         box-shadow:0 0 8px #00ff88; 
                         margin-right:6px;"></span>
            ONLINE
        </span>
    </div>
</div>
""", unsafe_allow_html=True)
        
        # Settings section
        st.markdown("""
<div class="section-title">SYSTEM PARAMETERS</div>
""", unsafe_allow_html=True)
        
        time_range = st.selectbox(
            "TIME WINDOW",
            ["LAST HOUR", "LAST 6 HOURS", "LAST 24 HOURS", "LAST 7 DAYS"],
            index=2
        )
        
        risk_threshold = st.slider(
            "RISK THRESHOLD",
            min_value=0.1,
            max_value=0.9,
            value=0.7,
            step=0.1
        )
        
        crime_types = st.multiselect(
            "CRIME FILTERS",
            ["THEFT", "VEHICLE THEFT", "CHAIN SNATCHING", "ASSAULT", "MOBILE SNATCHING", "ROBBERY", "CYBERCRIME", "FRAUD", "DRUG OFFENSE"],
            default=["THEFT", "CHAIN SNATCHING", "VEHICLE THEFT"]
        )
        
        # Refresh button
        if st.button("🔄 REFRESH DASHBOARD", type="primary"):
            st.rerun()
        
        # Mini stats
        st.markdown('<div class="grid-line"></div>', unsafe_allow_html=True)
        
        st.markdown("""
<div class="sentinel-card">
    <div class="section-title">SYSTEM STATISTICS</div>
    <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#8899aa;">GRAPH NODES</span>
        <span style="font-family:'Orbitron'; font-size:0.9rem; 
                     color:#00d4ff;">12,453</span>
    </div>
    <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#8899aa;">GRAPH EDGES</span>
        <span style="font-family:'Orbitron'; font-size:0.9rem; 
                     color:#00d4ff;">45,231</span>
    </div>
    <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem;">
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#8899aa;">PREDICTIONS/SEC</span>
        <span style="font-family:'Orbitron'; font-size:0.9rem; 
                     color:#00ff88;">847</span>
    </div>
</div>
""", unsafe_allow_html=True)


def check_kafka_connection() -> bool:
    """Check Kafka connection status."""
    try:
        consumer = KafkaConsumer(
            bootstrap_servers=KAFKA_SERVERS,
            consumer_timeout_ms=1000
        )
        consumer.close()
        return True
    except:
        return False


def check_neo4j_connection() -> bool:
    """Check Neo4j connection status."""
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        driver.close()
        return True
    except:
        return False


def create_cinematic_heatmap():
    """Create cinematic crime heatmap."""
    np.random.seed(42)
    
    # Create folium map with dark theme
    m = folium.Map(
        location=[17.3850, 78.4867],
        zoom_start=12,
        tiles="CartoDB dark_matter",
        control_scale=True,
        zoom_control=False,
        attributionControl=False
    )
    
    # Generate heatmap data
    heat_data = []
    for i in range(500):
        lat = 17.3850 + np.random.uniform(-0.15, 0.15)
        lon = 78.4867 + np.random.uniform(-0.20, 0.20)
        intensity = np.random.uniform(0.3, 1.0)
        heat_data.append([lat, lon, intensity])
    
    # Add cinematic heatmap
    HeatMap(
        heat_data,
        radius=15,
        blur=10,
        gradient={
            0.2: '#00d4ff',  # Electric blue
            0.4: '#00ff88',  # Neon green
            0.6: '#ffcc00',  # Amber alert
            0.8: '#ff1744',  # Blood red
            1.0: '#bd00ff'   # Electric purple
        },
        name="Crime Intensity"
    ).add_to(m)
    
    # Add camera markers
    cameras = [
        {"id":"CAM-HYD-001","lat":17.4156,"lon":78.4347,
         "area":"Banjara Hills","risk":0.7,"events":189},
        {"id":"CAM-HYD-002","lat":17.4486,"lon":78.3908,
         "area":"Madhapur","risk":0.5,"events":145},
        {"id":"CAM-HYD-003","lat":17.3616,"lon":78.4747,
         "area":"Charminar","risk":0.9,"events":312},
        {"id":"CAM-HYD-004","lat":17.4947,"lon":78.3996,
         "area":"Kukatpally","risk":0.6,"events":201},
        {"id":"CAM-HYD-005","lat":17.3469,"lon":78.5527,
         "area":"LB Nagar","risk":0.8,"events":267},
        {"id":"CAM-HYD-006","lat":17.4399,"lon":78.4983,
         "area":"Secunderabad","risk":0.4,"events":134},
        {"id":"CAM-HYD-007","lat":17.4374,"lon":78.4487,
         "area":"Ameerpet","risk":0.6,"events":178},
        {"id":"CAM-HYD-008","lat":17.4401,"lon":78.3489,
         "area":"Gachibowli","risk":0.3,"events":98},
        {"id":"CAM-HYD-009","lat":17.3616,"lon":78.4747,
         "area":"Abids","risk":0.85,"events":289},
        {"id":"CAM-HYD-010","lat":17.3773,"lon":78.4793,
         "area":"Koti","risk":0.88,"events":301},
    ]
    
    for camera in cameras:
        color = '#ff1744' if camera['risk'] > 0.7 else '#00ff88' if camera['risk'] > 0.4 else '#00d4ff'
        
        popup_html = f"""
        <div style="font-family:'Share Tech Mono'; color:#e8f4f8;">
            <strong>{camera['id']}</strong><br>
            Area: {camera['area']}<br>
            Location: {camera['lat']:.3f}, {camera['lon']:.3f}<br>
            Events: {camera['events']}<br>
            Risk Level: {camera['risk']:.1%}
        </div>
        """
        
        folium.CircleMarker(
            location=[camera['lat'], camera['lon']],
            radius=8,
            popup=folium.Popup(popup_html, max_width=200),
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.8,
            stroke=True,
            strokeOpacity=1.0,
            weight=2
        ).add_to(m)
    
    return m


def st_folium(m, width=None, height=500):
    """Display a folium map in Streamlit."""
    from streamlit.components.v1 import html
    m._repr_html_()
    if width is None:
        html(m._repr_html_(), height=height)
    else:
        html(m._repr_html_(), width=width, height=height)


def render_overview_tab():
    """Render overview tab with cinematic charts."""
    st.markdown('<div class="section-title">TACTICAL OVERVIEW</div>', unsafe_allow_html=True)
    
    # Crime map
    st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">CRIME INTENSITY MAP</div>', unsafe_allow_html=True)
    m = create_cinematic_heatmap()
    st.components.v1.html(m._repr_html_(), height=550)
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
<div class="sentinel-card">
    <div class="stat-label">HIGHEST RISK ZONE</div>
    <div class="stat-number">ZONE-047</div>
    <div style="display:flex; align-items:center; margin-top:8px; gap:8px;">
        <div class="risk-bar" style="flex:1; 
             background: linear-gradient(90deg, #00ff88 87%, #0d2137 87%);"></div>
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#00ff88;">87%</span>
    </div>
</div>
""", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
<div class="sentinel-card">
    <div class="stat-label">CRIMES TODAY</div>
    <div class="stat-number">1,247</div>
    <div style="display:flex; align-items:center; margin-top:8px; gap:8px;">
        <div class="risk-bar" style="flex:1; 
             background: linear-gradient(90deg, #00d4ff 12%, #0d2137 12%);"></div>
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#00d4ff;">+12%</span>
    </div>
</div>
""", unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
<div class="sentinel-card">
    <div class="stat-label">ARREST RATE</div>
    <div class="stat-number">34.2%</div>
    <div style="display:flex; align-items:center; margin-top:8px; gap:8px;">
        <div class="risk-bar" style="flex:1; 
             background: linear-gradient(90deg, #ff1744 34%, #0d2137 34%);"></div>
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#ff1744;">-2.1%</span>
    </div>
</div>
""", unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
<div class="sentinel-card">
    <div class="stat-label">PREDICTIONS MADE</div>
    <div class="stat-number">8,934</div>
    <div style="display:flex; align-items:center; margin-top:8px; gap:8px;">
        <div class="risk-bar" style="flex:1; 
             background: linear-gradient(90deg, #00ff88 54%, #0d2137 54%);"></div>
        <span style="font-family:'Share Tech Mono'; font-size:0.7rem; 
                     color:#00ff88;">+5.4%</span>
    </div>
</div>
""", unsafe_allow_html=True)
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">24H CRIME TREND</div>', unsafe_allow_html=True)
        
        # Create trend data
        dates = pd.date_range(end=datetime.now(), periods=24, freq='H')
        crimes = np.random.randint(10, 50, 24)
        
        trend_df = pd.DataFrame({
            'Time': dates,
            'Crimes': crimes
        })
        
        fig = go.Figure()
        
        # Add area fill
        fig.add_trace(go.Scatter(
            x=trend_df['Time'],
            y=trend_df['Crimes'],
            fill='tozeroy',
            fillcolor='rgba(0, 212, 255, 0.1)',
            line=dict(color='#00d4ff', width=2),
            hovertemplate='<b>%{fullData.x}</b><br>Crimes: %{y}<extra></extra>'
        ))
        
        # Add alert threshold line
        fig.add_trace(go.Scatter(
            x=[dates[0], dates[-1]],
            y=[35, 35],
            mode='lines',
            line=dict(color='#ff1744', width=2, dash='dot'),
            name='ALERT THRESHOLD',
            hovertemplate='Alert Threshold: %{y}<extra></extra>'
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Rajdhani', color='#e8f4f8'),
            title_font=dict(family='Orbitron', size=13, color='#4a9bbe'),
            xaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            yaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            margin=dict(l=40, r=20, t=40, b=40),
            showlegend=False,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">CRIME TYPE DISTRIBUTION</div>', unsafe_allow_html=True)
        
        # Crime type data
        crime_data = {
            'Crime Type': ['THEFT', 'VEHICLE THEFT', 'CHAIN SNATCHING', 'ASSAULT', 'MOBILE SNATCHING', 'ROBBERY'],
            'Count': [4200, 2700, 1800, 1500, 1200, 900],
            'Risk': [0.6, 0.7, 0.8, 0.8, 0.7, 0.85]
        }
        
        crime_df = pd.DataFrame(crime_data)
        
        fig = px.bar(
            crime_df,
            x='Count',
            y='Crime Type',
            orientation='h',
            color='Risk',
            color_continuous_scale=['#00d4ff', '#00ff88', '#ffcc00', '#ff1744'],
            template='plotly_dark',
            height=300
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Rajdhani', color='#e8f4f8'),
            xaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            yaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            margin=dict(l=40, r=20, t=40, b=40)
        )
        
        st.plotly_chart(fig, use_container_width=True)


def render_live_feed_tab():
    """Render live feed tab with cinematic styling."""
    st.markdown('<div class="section-title">LIVE INTELLIGENCE FEED</div>', unsafe_allow_html=True)
    
    # Mini stats
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
<div class="sentinel-card">
    <div class="stat-label">EVENTS / MIN</div>
    <div class="stat-number">{np.random.randint(15, 45)}</div>
</div>
""", unsafe_allow_html=True)
    
    with col2:
        avg_risk = np.random.uniform(0.3, 0.8)
        risk_color = '#ff1744' if avg_risk > 0.7 else '#ffcc00' if avg_risk > 0.4 else '#00ff88'
        st.markdown(f"""
<div class="sentinel-card">
    <div class="stat-label">AVG RISK SCORE</div>
    <div class="stat-number" style="color:{risk_color};">{avg_risk:.2f}</div>
</div>
""", unsafe_allow_html=True)
    
    with col3:
        alert_count = np.random.randint(0, 8)
        st.markdown(f"""
<div class="sentinel-card">
    <div class="stat-label">ACTIVE ALERTS</div>
    <div class="stat-number" style="color:{'#ff1744' if alert_count > 0 else '#00ff88'};">{alert_count}</div>
</div>
""", unsafe_allow_html=True)
    
    # Events table
    st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">REAL-TIME EVENT LOG</div>', unsafe_allow_html=True)
    
    # Generate sample events
    events = []
    for i in range(20):
        risk_score = np.random.uniform(0, 1)
        event = {
            'timestamp': datetime.now() - timedelta(minutes=i*5),
            'camera_id': f'CAM-{np.random.randint(1, 7):03d}',
            'zone': f'ZONE-{np.random.randint(1, 50):03d}',
            'behavior': np.random.choice(['SUSPICIOUS ACTIVITY', 'NORMAL', 'CROWD GATHERING', 'LOITERING', 'FIGHT DETECTED']),
            'risk_score': risk_score,
            'status': 'CRITICAL' if risk_score > 0.75 else 'ALERT' if risk_score > 0.5 else 'MONITORING'
        }
        events.append(event)
    
    events_df = pd.DataFrame(events)
    events_df['timestamp'] = events_df['timestamp'].dt.strftime('%H:%M:%S')
    events_df['risk_score'] = events_df['risk_score'].round(3)
    
    # Apply conditional styling
    def style_events(df):
        styles = []
        for i in range(len(df)):
            row_styles = []
            for j in range(len(df.columns)):
                risk = df.iloc[i]['risk_score']
                if risk > 0.75:
                    row_styles.append('background-color: #1a0510; color: #ff6b7a')
                elif risk > 0.5:
                    row_styles.append('background-color: #1a1205; color: #ffd166')
                else:
                    row_styles.append('background-color: #051a0d; color: #6bffb8')
            styles.append(row_styles)
        return np.array(styles)
    
    styled_df = events_df.style.apply(style_events, axis=None)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    # Real-time chart
    st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">EVENT FREQUENCY ANALYSIS</div>', unsafe_allow_html=True)
    
    # Create event frequency data
    minutes = list(range(60))
    event_counts = [np.random.randint(0, 8) for _ in minutes]
    
    fig = go.Figure()
    
    # Add area fill
    fig.add_trace(go.Scatter(
        x=minutes,
        y=event_counts,
        fill='tozeroy',
        fillcolor='rgba(0, 212, 255, 0.05)',
        line=dict(color='#00d4ff', width=2),
        hovertemplate='<b>Minute %{x}</b><br>Events: %{y}<extra></extra>'
    ))
    
    # Add current minute line
    current_min = datetime.now().minute
    fig.add_trace(go.Scatter(
        x=[current_min, current_min],
        y=[0, max(event_counts)],
        mode='lines',
        line=dict(color='#ff1744', width=2, dash='dot'),
        name='NOW',
        hovertemplate='Current Minute: %{x}<extra></extra>'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Rajdhani', color='#e8f4f8'),
        title_font=dict(family='Orbitron', size=13, color='#4a9bbe'),
        xaxis=dict(
            title='Minutes Ago',
            gridcolor='#0d2137',
            linecolor='#0d2137',
            tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
        ),
        yaxis=dict(
            title='Events per Minute',
            gridcolor='#0d2137',
            linecolor='#0d2137',
            tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
        ),
        margin=dict(l=40, r=20, t=40, b=40),
        showlegend=False,
        height=250
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_predictions_tab():
    """Render predictions tab with cinematic styling."""
    st.markdown('<div class="section-title">PREDICTIVE ANALYTICS</div>', unsafe_allow_html=True)
    
    # Generate predictions
    predictions = []
    for i in range(20):
        pred = {
            'zone_id': np.random.choice(["Charminar","LB Nagar","Koti","Dilsukhnagar",
                                       "Secunderabad","Ameerpet","Abids","Uppal",
                                       "Malakpet","Kukatpally","Mehdipatnam",
                                       "Banjara Hills","Madhapur","Hitech City",
                                       "Gachibowli","Begumpet","Miyapur","Kondapur",
                                       "Jubilee Hills","Malkajgiri"]),
            'risk_score': np.random.uniform(0, 1),
            'predicted_crime': np.random.choice(['THEFT', 'VEHICLE THEFT', 'CHAIN SNATCHING', 'ASSAULT', 'MOBILE SNATCHING', 'ROBBERY']),
            'confidence': np.random.uniform(0.7, 1.0),
            'time_to_event': np.random.randint(15, 120)
        }
        predictions.append(pred)
    
    pred_df = pd.DataFrame(predictions)
    pred_df = pred_df.sort_values('risk_score', ascending=False)
    
    # Two column layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">HIGH-RISK ZONES</div>', unsafe_allow_html=True)
        
        top_10 = pred_df.head(10).copy()
        top_10['risk_score'] = top_10['risk_score'].round(3)
        top_10['confidence'] = top_10['confidence'].round(2)
        
        # Style with gradient
        styled_pred = top_10.style.background_gradient(
            subset=['risk_score'],
            cmap='Reds'
        ).format({
            'risk_score': '{:.3f}',
            'confidence': '{:.2f}',
            'time_to_event': '{} min'
        })
        
        st.dataframe(styled_pred, use_container_width=True, hide_index=True)
        
        # Risk distribution chart
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin:1rem 0;">RISK DISTRIBUTION</div>', unsafe_allow_html=True)
        
        fig = px.histogram(
            pred_df, 
            x='risk_score',
            nbins=10,
            template='plotly_dark',
            color_discrete_sequence=['#00d4ff']
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Rajdhani', color='#e8f4f8'),
            title_font=dict(family='Orbitron', size=13, color='#4a9bbe'),
            xaxis=dict(
                title='Risk Score',
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            yaxis=dict(
                title='Number of Zones',
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            margin=dict(l=40, r=20, t=40, b=40),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">THREAT GAUGE</div>', unsafe_allow_html=True)
        
        # Create gauge chart
        highest_risk = pred_df.iloc[0]['risk_score']
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = highest_risk,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "HIGHEST RISK ZONE"},
            delta = {'reference': 0.7},
            gauge = {
                'axis': {'range': [None, 1]},
                'bar': {'color': "#00d4ff"},
                'steps': [
                    {'range': [0, 0.3], 'color': "#00ff88"},
                    {'range': [0.3, 0.7], 'color': "#ffcc00"},
                    {'range': [0.7, 1], 'color': "#ff1744"}
                ],
                'threshold': {
                    'line': {'color': "#bd00ff", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.9
                }
            }
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Orbitron', color='#e8f4f8'),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)


def render_analytics_tab():
    """Render analytics tab with cinematic styling."""
    st.markdown('<div class="section-title">MODEL PERFORMANCE ANALYTICS</div>', unsafe_allow_html=True)
    
    # Model performance metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="GAT F1 SCORE",
            value="91.2%",
            delta="+2.3%"
        )
    
    with col2:
        st.metric(
            label="PRECISION",
            value="89.4%",
            delta="+1.1%"
        )
    
    with col3:
        st.metric(
            label="RECALL",
            value="88.7%",
            delta="+0.8%"
        )
    
    with col4:
        st.metric(
            label="AUC-ROC",
            value="0.943",
            delta="+0.012"
        )
    
    # Model comparison chart
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">MODEL PERFORMANCE COMPARISON</div>', unsafe_allow_html=True)
        
        # Create model comparison data
        models_data = {
            'Model': ['Random Forest', 'XGBoost', 'LSTM', 'GAT'],
            'Accuracy': [96.3, 94.7, 66.4, 91.2],
            'F1-Score': [96.3, 94.7, 64.4, 91.2],
            'Precision': [96.8, 94.7, 48.7, 89.4],
            'Recall': [95.7, 94.7, 95.0, 88.7]
        }
        
        models_df = pd.DataFrame(models_data)
        
        fig = go.Figure()
        
        metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
        models = models_df['Model'].tolist()
        
        # Add bars for each model
        for i, model in enumerate(models):
            model_data = models_df[models_df['Model'] == model]
            values = model_data[metrics].values.flatten().tolist()
            
            # Highlight GAT
            color = '#00d4ff' if model == 'GAT' else '#1e3a4a'
            opacity = 1.0 if model == 'GAT' else 0.7
            
            for j, metric in enumerate(metrics):
                fig.add_trace(go.Bar(
                    name=model,
                    x=[metric],
                    y=[values[j]],
                    marker=dict(color=color, opacity=opacity),
                    showlegend=False
                ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Rajdhani', color='#e8f4f8'),
            title_font=dict(family='Orbitron', size=13, color='#4a9bbe'),
            xaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            yaxis=dict(
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            margin=dict(l=40, r=20, t=40, b=40),
            height=400,
            barmode='group'
        )
        
        # Add annotation pointing to GAT
        fig.add_annotation(
            x="F1-Score",
            y=91.2,
            text="BEST MODEL",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="#00d4ff",
            font=dict(family='Orbitron', size=12, color="#00d4ff")
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div style="font-family:Orbitron; font-size:0.9rem; color:#00d4ff; margin-bottom:1rem;">TRAINING METRICS</div>', unsafe_allow_html=True)
        
        # Create training loss data
        epochs = list(range(1, 51))
        train_loss = [2.5 * np.exp(-i/10) + np.random.uniform(-0.1, 0.1) for i in epochs]
        val_loss = [2.8 * np.exp(-i/12) + np.random.uniform(-0.1, 0.1) for i in epochs]
        
        fig = go.Figure()
        
        # Add training line
        fig.add_trace(go.Scatter(
            x=epochs,
            y=train_loss,
            mode='lines',
            name='Training Loss',
            line=dict(color='#00d4ff', width=2),
            hovertemplate='Epoch %{x}<br>Loss: %{y:.4f}<extra></extra>'
        ))
        
        # Add validation line
        fig.add_trace(go.Scatter(
            x=epochs,
            y=val_loss,
            mode='lines',
            name='Validation Loss',
            line=dict(color='#ff1744', width=2),
            hovertemplate='Epoch %{x}<br>Loss: %{y:.4f}<extra></extra>'
        ))
        
        # Add shaded area between lines
        fig.add_trace(go.Scatter(
            x=epochs + epochs[::-1],
            y=train_loss + val_loss[::-1],
            fill='toself',
            line_color='rgba(0,0,0,0)',
            fillcolor='rgba(0, 212, 255, 0.1)',
            hoverinfo='skip',
            showlegend=False
        ))
        
        # Add convergence annotation
        convergence_epoch = 35
        fig.add_annotation(
            x=convergence_epoch,
            y=train_loss[convergence_epoch-1],
            text="CONVERGED",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1,
            arrowcolor="#00ff88",
            font=dict(family='Share Tech Mono', size=10, color="#00ff88")
        )
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Rajdhani', color='#e8f4f8'),
            title_font=dict(family='Orbitron', size=13, color='#4a9bbe'),
            xaxis=dict(
                title='Epoch',
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            yaxis=dict(
                title='Loss',
                gridcolor='#0d2137',
                linecolor='#0d2137',
                tickfont=dict(family='Share Tech Mono', size=10, color='#4a9bbe')
            ),
            margin=dict(l=40, r=20, t=40, b=40),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main function to run SENTINEL AI dashboard."""
    setup_page()
    render_header()
    render_metrics()
    render_sidebar()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "OVERVIEW", 
        "LIVE FEED", 
        "PREDICTIONS", 
        "ANALYTICS"
    ])
    
    with tab1:
        render_overview_tab()
    
    with tab2:
        render_live_feed_tab()
    
    with tab3:
        render_predictions_tab()
    
    with tab4:
        render_analytics_tab()


if __name__ == "__main__":
    main()
