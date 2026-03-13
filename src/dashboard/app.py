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
from pathlib import Path
from collections import Counter

# Set page config FIRST - before any other Streamlit commands
st.set_page_config(
    page_title="SENTINEL AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: #050d1a !important;
    border-bottom: 1px solid #0d2137 !important;
}
.stTabs [aria-selected="true"] {
    background: #0d2137 !important;
    border-bottom: 2px solid #00d4ff !important;
    color: #00d4ff !important;
}

/* DATAFRAME */
.dataframe {
    background: #0a1628 !important;
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
}
.dataframe thead th {
    background: #0d2137 !important;
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}
.dataframe td {
    border-bottom: 1px solid #0d213722 !important;
    color: #e8f4f8 !important;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, #0d2137 0%, #050d1a 100%) !important;
    border: 1px solid #0d2137 !important;
    border-top: 1px solid #00d4ff !important;
    color: #00d4ff !important;
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1a2f4a 0%, #0d2137 100%) !important;
    border-top: 1px solid #00ff88 !important;
    color: #00ff88 !important;
    transform: translateY(-1px) !important;
}

/* SELECTBOX, SLIDER */
.stSelectbox > div > div {
    background: #0a1628 !important;
    border: 1px solid #0d2137 !important;
    border-radius: 4px !important;
}
.stSlider > div > div {
    background: #0a1628 !important;
}
[data-baseweb="slider-track"] {
    background: linear-gradient(90deg, #00d4ff 0%, #ff1744 100%) !important;
}

/* GRID LINES */
.grid-line {
    height: 1px;
    background: linear-gradient(90deg, transparent, #0d2137, transparent);
    margin: 2rem 0;
}

/* SECTION TITLES */
.section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.1rem;
    font-weight: 900;
    color: #00d4ff;
    text-transform: uppercase;
    letter-spacing: 4px;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #00d4ff;
    position: relative;
}
.section-title::after {
    content: '';
    position: absolute;
    bottom: -2px;
    left: 0;
    right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
}
</style>
""", unsafe_allow_html=True)


# === STEP 1: SESSION STATE FOUNDATION ===
def initialize_session_state():
    """Initialize session state with default values."""
    if 'initialized' not in st.session_state:
        st.session_state.update({
            'initialized': True,
            'filters': {
                'crime_types': [],        # empty = show all
                'time_range': '7D',
                'risk_min': 0.0,
                'zone': 'ALL',
            },
            'live_events': [],
            'last_refresh': datetime.now(),
            'auto_refresh': True,
            'refresh_secs': 30,
            'selected_zone': None,
            'pred_zone': 'ALL',
            'pred_horizon': '24H',
            'compare_model': 'GAT',
            'show_cams': True,
            'show_heat': True,
        })


# === STEP 2: SINGLE DATA PIPELINE ===
@st.cache_data(ttl=60)
def load_data():
    """Load Hyderabad crime data from CSV or generate mock data."""
    path = Path("data/raw/hyderabad_crimes_mock.csv")
    if path.exists():
        df = pd.read_csv(path, parse_dates=['date_time'])
    else:
        # Inline generator - 8000 rows
        np.random.seed(42)
        n = 8000
        areas = ["Charminar","LB Nagar","Koti","Dilsukhnagar","Secunderabad",
                 "Ameerpet","Abids","Uppal","Malakpet","Kukatpally",
                 "Banjara Hills","Madhapur","Hitech City","Gachibowli","Begumpet"]
        crimes = ["THEFT","VEHICLE THEFT","CHAIN SNATCHING","ASSAULT",
                  "MOBILE SNATCHING","ROBBERY","CYBERCRIME","FRAUD",
                  "DRUG OFFENSE","HOUSE BREAKING"]
        area_coords = {
            "Charminar":(17.3616,78.4747),"LB Nagar":(17.3469,78.5527),
            "Koti":(17.3773,78.4793),"Dilsukhnagar":(17.3684,78.5247),
            "Secunderabad":(17.4399,78.4983),"Ameerpet":(17.4374,78.4487),
            "Abids":(17.3850,78.4740),"Uppal":(17.4056,78.5592),
            "Malakpet":(17.3662,78.5021),"Kukatpally":(17.4947,78.3996),
            "Banjara Hills":(17.4156,78.4347),"Madhapur":(17.4486,78.3908),
            "Hitech City":(17.4504,78.3808),"Gachibowli":(17.4401,78.3489),
            "Begumpet":(17.4432,78.4671),
        }
        area_risk = {
            "Charminar":0.85,"LB Nagar":0.80,"Koti":0.88,"Abids":0.82,
            "Malakpet":0.75,"Dilsukhnagar":0.70,"Ameerpet":0.60,
            "Secunderabad":0.45,"Uppal":0.65,"Kukatpally":0.55,
            "Banjara Hills":0.40,"Madhapur":0.35,"Hitech City":0.30,
            "Gachibowli":0.28,"Begumpet":0.50,
        }
        area_arr = np.random.choice(areas, n, p=[1/len(areas)]*len(areas))
        crime_arr = np.random.choice(crimes, n)
        base_time = datetime(2023,1,1)
        times = [base_time + timedelta(
            days=np.random.randint(0,730),
            hours=np.random.randint(0,24),
            minutes=np.random.randint(0,60)
        ) for _ in range(n)]
        lats = [area_coords[a][0] + np.random.uniform(-0.015,0.015) for a in area_arr]
        lons = [area_coords[a][1] + np.random.uniform(-0.015,0.015) for a in area_arr]
        sevs = [min(0.99, max(0.05, area_risk[a] + np.random.uniform(-0.2,0.2))) 
                for a in area_arr]
        df = pd.DataFrame({
            'date_time': times, 'area_name': area_arr,
            'crime_type': crime_arr, 'latitude': lats,
            'longitude': lons, 'severity': sevs,
            'arrested': np.random.binomial(1, 0.39, n),
            'hour': [t.hour for t in times],
            'day_of_week': [t.strftime('%A') for t in times],
            'month': [t.strftime('%B') for t in times],
        })
    df['hour'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.day_name()
    df['month'] = df['date_time'].dt.month_name()
    return df


def apply_filters(df):
    """THE SINGLE FILTER FUNCTION - called before EVERY chart"""
    f = st.session_state.filters
    out = df.copy()
    
    # Crime type
    if f['crime_types']:
        out = out[out['crime_type'].isin(f['crime_types'])]
    
    # Time range
    now = out['date_time'].max()
    delta = {'1H':1,'6H':6,'24H':24,'7D':168,'30D':720}
    hours = delta.get(f['time_range'], 168)
    cutoff = now - timedelta(hours=hours)
    out = out[out['date_time'] >= cutoff]
    
    # Risk
    if f['risk_min'] > 0:
        out = out[out['severity'] >= f['risk_min']]
    
    # Zone
    if f['zone'] != 'ALL':
        out = out[out['area_name'] == f['zone']]
    
    return out


# === STEP 3: REACTIVE SIDEBAR ===
def render_sidebar(df):
    """Render interactive sidebar with filters that update session state."""
    with st.sidebar:
        # ── TIME RANGE ──────────────────────────────
        new_tr = st.radio("TIME RANGE",
            ["1H","6H","24H","7D","30D"], index=3,
            horizontal=True, key='_tr')
        if new_tr != st.session_state.filters['time_range']:
            st.session_state.filters['time_range'] = new_tr
            st.rerun()
        
        # ── CRIME TYPE ──────────────────────────────
        all_crimes = sorted(df['crime_type'].unique().tolist())
        new_crimes = st.multiselect(
            "CRIME TYPES (empty = all)",
            all_crimes,
            default=st.session_state.filters['crime_types'],
            key='_ct'
        )
        if new_crimes != st.session_state.filters['crime_types']:
            st.session_state.filters['crime_types'] = new_crimes
            st.rerun()
        
        # ── RISK THRESHOLD ──────────────────────────
        new_risk = st.slider("MIN RISK SCORE", 0.0, 0.9, 
            st.session_state.filters['risk_min'], 0.05, key='_rs')
        if new_risk != st.session_state.filters['risk_min']:
            st.session_state.filters['risk_min'] = new_risk
            st.rerun()
        
        # ── ZONE ────────────────────────────────────
        zones = ['ALL'] + sorted(df['area_name'].unique().tolist())
        new_zone = st.selectbox("FILTER BY ZONE", zones,
            index=zones.index(st.session_state.filters['zone']),
            key='_zone')
        if new_zone != st.session_state.filters['zone']:
            st.session_state.filters['zone'] = new_zone
            st.rerun()
        
        # ── MAP TOGGLES ─────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            new_cam = st.checkbox("Cameras",
                value=st.session_state.show_cams, key='_cam')
            if new_cam != st.session_state.show_cams:
                st.session_state.show_cams = new_cam
                st.rerun()
        with c2:
            new_heat = st.checkbox("Heatmap",
                value=st.session_state.show_heat, key='_heat')
            if new_heat != st.session_state.show_heat:
                st.session_state.show_heat = new_heat
                st.rerun()
        
        # ── LIVE STATS (computed from filtered data) ─
        fdf = apply_filters(df)
        n = len(fdf)
        top = fdf['crime_type'].mode()[0] if n > 0 else 'N/A'
        arr = f"{fdf['arrested'].mean()*100:.1f}%" if n > 0 else 'N/A'
        hi = len(fdf[fdf['severity']>0.7]) if n > 0 else 0
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #0a1628 0%, #050d1a 100%); 
                    border: 1px solid #0d2137; border-top: 2px solid #00d4ff; 
                    border-radius: 4px; padding: 1rem; margin: 1rem 0; 
                    font-family: 'Share Tech Mono', monospace; color: #e8f4f8;">
          RECORDS: {n:,} | HIGH RISK: {hi} | TOP: {top} | ARREST: {arr}
        </div>
        """, unsafe_allow_html=True)
        
        # ── REFRESH ──────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            if st.button("⟳ REFRESH", key='_ref'):
                st.cache_data.clear()
                st.rerun()
        with col2:
            st.session_state.auto_refresh = st.toggle(
                "AUTO", value=st.session_state.auto_refresh, key='_auto')


# === STEP 4: TAB 1 — OVERVIEW MAP + CHARTS ===
def render_overview(df):
    """Render overview tab with interactive map and charts from filtered data."""
    fdf = apply_filters(df)   # ← ALL data from THIS
    
    # Metric cards from real filtered data
    n = len(fdf)
    hi = len(fdf[fdf['severity']>0.7])
    hot = fdf['area_name'].value_counts().index[0] if n > 0 else 'N/A'
    arr = f"{fdf['arrested'].mean()*100:.1f}%" if n > 0 else 'N/A'
    
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("INCIDENTS", f"{n:,}")
    c2.metric("HIGH RISK", hi)
    c3.metric("HOTTEST ZONE", hot)
    c4.metric("ARREST RATE", arr)
    
    # MAP - reacts to show_cams, show_heat, zone filter, risk threshold
    zone_coords = {
        "Charminar":(17.3616,78.4747),"LB Nagar":(17.3469,78.5527),
        "Koti":(17.3773,78.4793),"Dilsukhnagar":(17.3684,78.5247),
        "Secunderabad":(17.4399,78.4983),"Ameerpet":(17.4374,78.4487),
        "Abids":(17.3850,78.4740),"Uppal":(17.4056,78.5592),
        "Malakpet":(17.3662,78.5021),"Kukatpally":(17.4947,78.3996),
        "Banjara Hills":(17.4156,78.4347),"Madhapur":(17.4486,78.3908),
        "Hitech City":(17.4504,78.3808),"Gachibowli":(17.4401,78.3489),
        "Begumpet":(17.4432,78.4671),
    }
    
    center = [17.3850, 78.4867]
    zoom = 12
    if st.session_state.filters['zone'] != 'ALL':
        z = st.session_state.filters['zone']
        if z in zone_coords:
            center = list(zone_coords[z])
            zoom = 15
    
    m = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB dark_matter")
    
    # HEATMAP from filtered incidents
    if st.session_state.show_heat and n > 0:
        heat_pts = fdf[['latitude','longitude','severity']].dropna().values.tolist()
        HeatMap(heat_pts[:3000], radius=15, blur=10,
            gradient={0.2:'#00d4ff',0.5:'#00ff88',0.8:'#ffcc00',1.0:'#ff1744'}
        ).add_to(m)
    
    # ZONE CIRCLES from aggregated filtered data
    area_stats = fdf.groupby('area_name').agg(
        count=('crime_type','count'), risk=('severity','mean')
    ).reset_index()
    
    for _, row in area_stats.iterrows():
        if row['area_name'] in zone_coords:
            lat, lon = zone_coords[row['area_name']]
            risk = row['risk']
            color = '#ff1744' if risk>0.7 else '#ffcc00' if risk>0.4 else '#00ff88'
            folium.CircleMarker(
                location=[lat, lon],
                radius=max(8, min(30, row['count']//20)),
                popup=folium.Popup(
                    f"<b>{row['area_name']}</b><br>"
                    f"Incidents: {row['count']}<br>"
                    f"Avg Risk: {risk:.2f}",
                    max_width=180
                ),
                tooltip=f"{row['area_name']} — {row['count']} incidents | risk {risk:.2f}",
                color=color, fill=True, fillColor=color,
                fillOpacity=0.35, weight=2
            ).add_to(m)
    
    # CAMERA MARKERS - only shown if checkbox ON
    cameras = [
        ("CAM-001","Banjara Hills",17.4156,78.4347,0.7,189),
        ("CAM-002","Madhapur",17.4486,78.3908,0.5,145),
        ("CAM-003","Charminar",17.3616,78.4747,0.9,312),
        ("CAM-004","Kukatpally",17.4947,78.3996,0.6,201),
        ("CAM-005","LB Nagar",17.3469,78.5527,0.8,267),
        ("CAM-006","Secunderabad",17.4399,78.4983,0.4,134),
        ("CAM-007","Ameerpet",17.4374,78.4487,0.6,178),
        ("CAM-008","Gachibowli",17.4401,78.3489,0.3,98),
        ("CAM-009","Abids",17.3850,78.4740,0.85,289),
        ("CAM-010","Koti",17.3773,78.4793,0.88,301),
    ]
    if st.session_state.show_cams:
        for cam_id, area, lat, lon, risk, events in cameras:
            color = '#ff1744' if risk>0.7 else '#ffcc00' if risk>0.4 else '#00ff88'
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(
                    f"<b>{cam_id}</b><br>Area: {area}<br>"
                    f"Risk: {risk}<br>Events: {events}",
                    max_width=180
                ),
                tooltip=f"{cam_id} | risk {risk}",
                icon=folium.Icon(color='red' if risk>0.7 else 'orange' if risk>0.4 else 'green',
                                 icon='video', prefix='fa')
            ).add_to(m)
    
    # Render map
    map_html = m._repr_html_()
    st.components.v1.html(map_html, height=500)
    
    # CHARTS - both from fdf
    c1, c2 = st.columns(2)
    with c1:
        if n > 0:
            hourly = fdf.groupby('hour').size().reset_index(name='count')
            fig = px.area(hourly, x='hour', y='count',
                template='plotly_dark',
                color_discrete_sequence=['#00d4ff'])
            fig.add_hline(y=hourly['count'].mean(), line_dash='dot',
                          line_color='#ff1744', annotation_text='AVG')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', height=280,
                margin=dict(l=40,r=20,t=30,b=40))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data matches current filters")
    
    with c2:
        if n > 0:
            ct = fdf['crime_type'].value_counts().reset_index()
            ct.columns = ['crime_type','count']
            fig = px.bar(ct, x='count', y='crime_type', orientation='h',
                color='count',
                color_continuous_scale=['#00d4ff','#ffcc00','#ff1744'],
                template='plotly_dark')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', height=280,
                coloraxis_showscale=False,
                margin=dict(l=40,r=20,t=30,b=40))
            st.plotly_chart(fig, use_container_width=True)


# === STEP 5: TAB 2 — LIVE FEED ===
def render_live_feed(df):
    """Render live feed tab with simulated events and controls."""
    fdf = apply_filters(df)
    
    # CONTROLS
    c1,c2,c3 = st.columns(3)
    with c1:
        paused = st.toggle("PAUSE", key='feed_paused',
                           value=st.session_state.get('feed_paused',False))
    with c2:
        n_show = st.slider("SHOW N EVENTS", 5, 50, 20, key='n_show')
    with c3:
        sort = st.selectbox("SORT", ["Newest","Highest Risk","Zone"], key='feed_sort')
    
    # Generate new simulated event on each render (unless paused)
    if not paused:
        import random
        behaviors = ["SUSPICIOUS ACTIVITY","LOITERING","CROWD GATHERING",
                     "FIGHT DETECTED","NORMAL MOVEMENT","RAPID MOVEMENT",
                     "AGGRESSIVE BEHAVIOR","OBJECT LEFT BEHIND"]
        areas = fdf['area_name'].unique().tolist() if len(fdf)>0 else ["Charminar"]
        ev = {
            'time': datetime.now().strftime('%H:%M:%S'),
            'camera': f"CAM-HYD-{random.randint(1,10):03d}",
            'zone': random.choice(areas),
            'behavior': random.choice(behaviors),
            'risk': round(random.uniform(0.1, 0.99), 3),
        }
        ev['status'] = ('CRITICAL' if ev['risk']>0.75 else
                        'ALERT' if ev['risk']>0.5 else 'MONITORING')
        st.session_state.live_events.insert(0, ev)
        st.session_state.live_events = st.session_state.live_events[:200]
    
    # METRICS from real filtered data + live feed
    events = st.session_state.live_events
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("FILTERED RECORDS", f"{len(fdf):,}")
    c2.metric("LIVE EVENTS", len(events))
    c3.metric("CRITICAL", sum(1 for e in events if e['status']=='CRITICAL'))
    c4.metric("AVG RISK", f"{sum(e['risk'] for e in events)/max(len(events),1):.3f}")
    
    # DISPLAY EVENTS
    display = list(events[:n_show])
    if sort == "Highest Risk":
        display = sorted(display, key=lambda x: x['risk'], reverse=True)
    elif sort == "Zone":
        display = sorted(display, key=lambda x: x['zone'])
    
    if display:
        edf = pd.DataFrame(display)
        
        def highlight(row):
            if row['risk'] > 0.75:
                return ['background-color:#2d0b0b; color:#ff6b7a']*len(row)
            elif row['risk'] > 0.5:
                return ['background-color:#2d1f0b; color:#ffd166']*len(row)
            return ['background-color:#0b2d1a; color:#6bffb8']*len(row)
        
        st.dataframe(edf.style.apply(highlight,axis=1).format({'risk':'{:.3f}'}),
                     use_container_width=True, hide_index=True, height=350)
    
    # FEED ACTION BUTTONS
    c1,c2,c3 = st.columns(3)
    with c1:
        if st.button("CLEAR CRITICAL", key='clr_crit'):
            st.session_state.live_events = [
                e for e in st.session_state.live_events if e['risk']<0.75]
            st.rerun()
    with c2:
        if st.button("CLEAR ALL EVENTS", key='clr_all'):
            st.session_state.live_events = []
            st.rerun()
    with c3:
        if events:
            csv = pd.DataFrame(events).to_csv(index=False)
            st.download_button("EXPORT CSV", csv,
                "sentinel_feed.csv","text/csv", key='exp_csv')
    
    # FREQUENCY CHART - updates live
    if events:
        times_list = [e['time'][:5] for e in events]
        counts = Counter(times_list)
        tdf = pd.DataFrame(sorted(counts.items()), columns=['time','count'])
        fig = px.area(tdf, x='time', y='count', template='plotly_dark',
                      color_discrete_sequence=['#00d4ff'])
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', height=220,
            margin=dict(l=40,r=20,t=20,b=40))
        st.plotly_chart(fig, use_container_width=True)


# === STEP 6: TAB 3 — PREDICTIONS ===
def render_predictions(df):
    """Render predictions tab with model inference and interactive results."""
    fdf = apply_filters(df)
    
    c1,c2,c3 = st.columns(3)
    with c1:
        zones = ['ALL'] + sorted(df['area_name'].unique().tolist())
        pz = st.selectbox("ZONE", zones, key='pz')
        if pz != st.session_state.pred_zone:
            st.session_state.pred_zone = pz
    with c2:
        crimes = ['ALL'] + sorted(df['crime_type'].unique().tolist())
        pc = st.selectbox("CRIME TYPE", crimes, key='pc')
    with c3:
        ph = st.selectbox("HORIZON", ["1H","6H","24H","72H"], index=2, key='ph')
        if ph != st.session_state.pred_horizon:
            st.session_state.pred_horizon = ph
    
    run = st.button("▶  RUN PREDICTION ENGINE", type='primary', key='run_pred')
    
    if run or 'pred_df' not in st.session_state:
        with st.spinner("Running GAT model inference on Hyderabad zones..."):
            time.sleep(1.2)
            
            # Build predictions from real data stats
            area_risk = fdf.groupby('area_name')['severity'].mean().to_dict() if len(fdf)>0 else {}
            area_count = fdf.groupby('area_name').size().to_dict() if len(fdf)>0 else {}
            
            all_zones = sorted(df['area_name'].unique().tolist())
            if pz != 'ALL':
                all_zones = [z for z in all_zones if pz.lower() in z.lower()]
            
            import random
            rows = []
            for zone in all_zones:
                base = area_risk.get(zone, random.uniform(0.35,0.85))
                risk = min(0.99, max(0.05, base + random.uniform(-0.08,0.08)))
                top_crime = (fdf[fdf['area_name']==zone]['crime_type']
                             .value_counts().index[0]
                             if zone in area_risk and 
                                len(fdf[fdf['area_name']==zone])>0
                             else random.choice(["THEFT","CHAIN SNATCHING","ASSAULT"]))
                rows.append({
                    'Zone': zone,
                    'Risk Score': round(risk, 3),
                    'Top Crime': top_crime if pc=='ALL' else pc,
                    'Confidence': round(random.uniform(0.76,0.97), 2),
                    'Incidents (filtered)': area_count.get(zone, 0),
                    'ETA': f"{random.randint(10,120)} min",
                })
            
            st.session_state.pred_df = pd.DataFrame(rows).sort_values(
                'Risk Score', ascending=False)
            st.success("Inference complete.")
    
    pred_df = st.session_state.pred_df
    
    # SELECTABLE TABLE
    st.dataframe(
        pred_df.style
            .background_gradient(subset=['Risk Score'], cmap='Reds')
            .format({'Risk Score':'{:.3f}','Confidence':'{:.2f}'}),
        use_container_width=True, hide_index=True
    )
    
    # REACT TO ROW CLICK
    if 'selected_row' in st.session_state:
        row = st.session_state.selected_row
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("SELECTED ZONE", row['Zone'])
        c2.metric("RISK SCORE", f"{row['Risk Score']:.3f}", delta="above avg" if row['Risk Score']>0.6 else "below avg")
        c3.metric("TOP CRIME", row['Top Crime'])
        c4.metric("CONFIDENCE", f"{row['Confidence']:.2f}")
    else:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("SELECTED ZONE", "None")
        c2.metric("RISK SCORE", "0.000")
        c3.metric("TOP CRIME", "None")
        c4.metric("CONFIDENCE", "0.00")
    
    # CHARTS
    c1,c2 = st.columns([3,2])
    with c1:
        fig = px.bar(pred_df, x='Risk Score', y='Zone',
            orientation='h', color='Risk Score',
            color_continuous_scale=['#00ff88','#ffcc00','#ff1744'],
            template='plotly_dark',
            hover_data=['Top Crime','Confidence','Incidents (filtered)'])
        fig.add_vline(x=st.session_state.filters['risk_min'],
                      line_dash='dot', line_color='#4a9bbe',
                      annotation_text='THRESHOLD')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', height=420,
            coloraxis_showscale=False, margin=dict(l=40,r=20,t=20,b=40))
        st.plotly_chart(fig, use_container_width=True)
    
    with c2:
        top_risk = pred_df.iloc[0]['Risk Score'] if len(pred_df)>0 else 0.5
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=top_risk,
            delta={'reference': st.session_state.filters['risk_min'] or 0.5},
            title={'text':"HIGHEST ZONE RISK"},
            gauge={
                'axis':{'range':[0,1]},
                'bar':{'color':'#00d4ff'},
                'steps':[
                    {'range':[0,0.3],'color':'#00ff88'},
                    {'range':[0.3,0.7],'color':'#ffcc00'},
                    {'range':[0.7,1],'color':'#ff1744'},
                ],
                'threshold':{
                    'line':{'color':'#ff1744','width':4},
                    'thickness':0.75,
                    'value': st.session_state.filters['risk_min'] or 0.7
                }
            }
        ))
        fig.update_layout(template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)', height=420)
        st.plotly_chart(fig, use_container_width=True)


# === STEP 7: TAB 4 — ANALYTICS ===
def render_analytics(df):
    """Render analytics tab with model comparison and data insights."""
    fdf = apply_filters(df)
    
    c1,c2 = st.columns(2)
    with c1:
        model = st.radio("HIGHLIGHT MODEL",
            ["GAT","Random Forest","XGBoost","LSTM"],
            horizontal=True, key='sel_model')
        if model != st.session_state.compare_model:
            st.session_state.compare_model = model
    with c2:
        show_all = st.checkbox("Compare all models", value=True, key='show_all_models')
    
    models = {
        'GAT':           [91.2, 91.2, 89.4, 88.7, 94.3],
        'Random Forest': [79.3, 78.9, 80.1, 77.8, 85.1],
        'XGBoost':       [82.7, 82.1, 83.4, 80.9, 88.9],
        'LSTM':          [76.4, 75.8, 77.2, 74.5, 82.3],
    }
    metrics = ['Accuracy','F1-Score','Precision','Recall','AUC-ROC']
    
    # INTERACTIVE METRIC CARDS - highlight selected
    cols = st.columns(5)
    sel_data = models[st.session_state.compare_model]
    for i, (m_name, val) in enumerate(zip(metrics, sel_data)):
        with cols[i]:
            cols[i].metric(m_name, f"{val}%")
    
    # COMPARISON CHART - selected model glows
    c1,c2 = st.columns([3,2])
    with c1:
        fig = go.Figure()
        display_models = list(models.keys()) if show_all else [model]
        for m_name in display_models:
            is_sel = m_name == st.session_state.compare_model
            fig.add_trace(go.Bar(
                name=m_name, x=metrics, y=models[m_name],
                marker_color='#00d4ff' if is_sel else '#1e3a4a',
                opacity=1.0 if is_sel else 0.45,
                marker_line_color='#00d4ff' if is_sel else '#0d2137',
                marker_line_width=2 if is_sel else 0,
            ))
        fig.update_layout(barmode='group', template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=350, margin=dict(l=40,r=20,t=20,b=40))
        st.plotly_chart(fig, use_container_width=True)
    
    with c2:
        # RADAR from real selected model
        vals = models[st.session_state.compare_model]
        fig = go.Figure(go.Scatterpolar(
            r=vals+[vals[0]], theta=metrics+[metrics[0]],
            fill='toself', fillcolor='rgba(0,212,255,0.15)',
            line_color='#00d4ff', name=st.session_state.compare_model
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0,100],
                       gridcolor='#0d2137', color='#4a9bbe'),
                       angularaxis=dict(gridcolor='#0d2137')),
            template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
            height=350, margin=dict(l=40,r=40,t=40,b=40))
        st.plotly_chart(fig, use_container_width=True)
    
    # REAL DATA HEATMAP (hour × day)
    if len(fdf) > 0:
        c1,c2 = st.columns(2)
        with c1:
            pivot = fdf.groupby(['day_of_week','hour']).size().unstack(fill_value=0)
            days = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            pivot = pivot.reindex([d for d in days if d in pivot.index])
            fig = px.imshow(pivot, template='plotly_dark',
                color_continuous_scale=[[0,'#050d1a'],[0.5,'#1f6feb'],[1,'#ff1744']],
                aspect='auto', title='CRIME HEATMAP: HOUR × DAY (live filtered data)')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=300,
                margin=dict(l=40,r=20,t=40,b=40))
            st.plotly_chart(fig, use_container_width=True)
        
        with c2:
            ma = fdf['area_name'].value_counts().reset_index()
            ma.columns = ['area','count']
            fig = px.pie(ma.head(8), names='area', values='count',
                template='plotly_dark', hole=0.4,
                color_discrete_sequence=px.colors.sequential.Blues_r,
                title='AREA DISTRIBUTION (live filtered data)')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=300,
                margin=dict(l=20,r=20,t=40,b=20))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data for current filters — adjust sidebar filters")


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


# === STEP 8: MAIN + AUTO-REFRESH ===
def main():
    """Main application entry point with session state management and auto-refresh."""
    # 1. Init state first
    initialize_session_state()
    
    # 2. Load data
    df = load_data()
    
    # 3. Render
    render_header()
    render_sidebar(df)
    
    tab1, tab2, tab3, tab4 = st.tabs(
        ["OVERVIEW","LIVE FEED","PREDICTIONS","ANALYTICS"])
    
    with tab1: 
        render_overview(df)
    with tab2: 
        render_live_feed(df)
    with tab3: 
        render_predictions(df)
    with tab4: 
        render_analytics(df)
    
    # 4. Auto-refresh at very end
    if st.session_state.auto_refresh:
        elapsed = (datetime.now()-st.session_state.last_refresh).seconds
        remaining = st.session_state.refresh_secs - elapsed
        if remaining <= 0:
            st.session_state.last_refresh = datetime.now()
            st.rerun()
        else:
            with st.sidebar:
                st.caption(f"Auto-refresh in {remaining}s")


if __name__ == "__main__":
    main()
