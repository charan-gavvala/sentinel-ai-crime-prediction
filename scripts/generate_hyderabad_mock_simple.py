#!/usr/bin/env python3
"""
Hyderabad Crime Mock Dataset Generator (No pandas version)
Generates realistic Hyderabad crime data calibrated to NCRB statistics.
"""

import json
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

# Hyderabad area coordinates with small random offsets
area_coords = {
    "Banjara Hills":   (17.4156, 78.4347),
    "Jubilee Hills":   (17.4313, 78.4065),
    "Hitech City":     (17.4504, 78.3808),
    "Gachibowli":      (17.4401, 78.3489),
    "Madhapur":        (17.4486, 78.3908),
    "Kondapur":        (17.4600, 78.3615),
    "Kukatpally":      (17.4947, 78.3996),
    "Secunderabad":    (17.4399, 78.4983),
    "Begumpet":        (17.4432, 78.4671),
    "Ameerpet":        (17.4374, 78.4487),
    "Dilsukhnagar":    (17.3684, 78.5247),
    "LB Nagar":        (17.3469, 78.5527),
    "Charminar":       (17.3616, 78.4747),
    "Uppal":           (17.4056, 78.5592),
    "Mehdipatnam":     (17.3927, 78.4344),
    "Tolichowki":      (17.4012, 78.4189),
    "Abids":           (17.3850, 78.4740),
    "Koti":            (17.3773, 78.4793),
    "Malakpet":        (17.3662, 78.5021),
    "Miyapur":         (17.4938, 78.3461)
}

# Crime weights by area (Hyderabad-specific patterns)
crime_weights_by_area = {
    "Hitech City":   {"CYBERCRIME": 0.35, "FRAUD": 0.25, "THEFT": 0.2},
    "Gachibowli":    {"CYBERCRIME": 0.30, "VEHICLE THEFT": 0.25, "FRAUD": 0.2},
    "Charminar":     {"CHAIN SNATCHING": 0.35, "THEFT": 0.30, "ROBBERY": 0.2},
    "Koti":          {"CHAIN SNATCHING": 0.30, "MOBILE SNATCHING": 0.25, "THEFT": 0.25},
    "LB Nagar":      {"VEHICLE THEFT": 0.30, "ROBBERY": 0.25, "THEFT": 0.25},
    "Dilsukhnagar":  {"VEHICLE THEFT": 0.30, "CHAIN SNATCHING": 0.25, "THEFT": 0.2},
    "Banjara Hills": {"FRAUD": 0.30, "HARASSMENT": 0.20, "THEFT": 0.25},
    "Jubilee Hills": {"FRAUD": 0.25, "DRUNK DRIVING": 0.20, "THEFT": 0.25},
    "Secunderabad":  {"THEFT": 0.30, "ASSAULT": 0.20, "MOBILE SNATCHING": 0.2},
    "Kukatpally":    {"VEHICLE THEFT": 0.25, "THEFT": 0.25, "CHAIN SNATCHING": 0.2},
}

# Default crime weights for other areas
default_crime_weights = {
    "THEFT": 0.25, "VEHICLE THEFT": 0.20, "CHAIN SNATCHING": 0.15,
    "ASSAULT": 0.10, "MOBILE SNATCHING": 0.10, "ROBBERY": 0.08,
    "FRAUD": 0.05, "CYBERCRIME": 0.04, "DRUG OFFENSE": 0.02, "OTHER": 0.01
}

# Hour distribution (realistic crime patterns)
hour_weights = {
    0: 0.02, 1: 0.01, 2: 0.01, 3: 0.01, 4: 0.01, 5: 0.02,
    6: 0.03, 7: 0.05, 8: 0.07, 9: 0.07, 10: 0.05, 11: 0.04,
    12: 0.04, 13: 0.04, 14: 0.03, 15: 0.03, 16: 0.04, 17: 0.06,
    18: 0.08, 19: 0.08, 20: 0.06, 21: 0.05, 22: 0.04, 23: 0.03
}

# Festival dates (higher crime rates)
festival_dates_2023_2024 = [
    "2023-10-24", "2023-11-12", "2023-11-13",  # Diwali
    "2023-09-19", "2023-09-20", "2023-09-21",  # Ganesh Chaturthi
    "2023-06-29", "2024-04-10", "2024-04-11",  # Eid
    "2024-01-14", "2024-01-15",                 # Sankranti
    "2024-03-25", "2024-03-26",                 # Holi
]

# IPC section mapping
ipc_mapping = {
    "THEFT": "IPC-378",
    "ROBBERY": "IPC-390",
    "CHAIN SNATCHING": "IPC-392",
    "MOBILE SNATCHING": "IPC-392",
    "BURGLARY": "IPC-445",
    "ASSAULT": "IPC-351",
    "VEHICLE THEFT": "IPC-379",
    "CYBERCRIME": "IT-Act-66",
    "FRAUD": "IPC-420",
    "HARASSMENT": "IPC-354",
    "DRUNK DRIVING": "MV-Act-185",
    "DRUG OFFENSE": "NDPS-Act-21",
    "EVE TEASING": "IPC-354A",
    "HOUSE BREAKING": "IPC-454",
    "KIDNAPPING": "IPC-363"
}

# Police zone mapping
police_zone_mapping = {
    "Banjara Hills": "Hyderabad", "Jubilee Hills": "Hyderabad",
    "Begumpet": "Hyderabad", "Abids": "Hyderabad",
    "Charminar": "Hyderabad", "Nampally": "Hyderabad",
    "Hitech City": "Cyberabad", "Gachibowli": "Cyberabad",
    "Madhapur": "Cyberabad", "Kondapur": "Cyberabad",
    "Kukatpally": "Cyberabad", "Miyapur": "Cyberabad",
    "LB Nagar": "Rachakonda", "Uppal": "Rachakonda",
    "Dilsukhnagar": "Rachakonda", "Hayathnagar": "Rachakonda",
    "Secunderabad": "Secunderabad", "Alwal": "Secunderabad",
    "Malkajgiri": "Secunderabad", "Bowenpally": "Secunderabad"
}

def weighted_choice(options, weights):
    """Make weighted random choice."""
    total = sum(weights.values())
    r = random.uniform(0, total)
    upto = 0
    for option, weight in weights.items():
        if upto + weight >= r:
            return option
        upto += weight
    return list(options.keys())[-1]

def generate_hyderabad_crimes(num_records=15000):
    """Generate realistic Hyderabad crime dataset."""
    
    print(f"🛡️ Generating {num_records} Hyderabad crime records...")
    
    records = []
    festival_dates_set = set(festival_dates_2023_2024)
    
    # Date range
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2024, 12, 31)
    total_days = (end_date - start_date).days
    
    for i in range(num_records):
        # Pick random area
        area = random.choice(list(area_coords.keys()))
        base_lat, base_lon = area_coords[area]
        
        # Add small random offset
        lat = base_lat + random.uniform(-0.003, 0.003)
        lon = base_lon + random.uniform(-0.003, 0.003)
        
        # Pick random date and time
        random_days = random.randint(0, total_days)
        date = start_date + timedelta(days=random_days)
        
        # Pick hour using weighted distribution
        hour = weighted_choice(hour_weights, hour_weights)
        date_time = date.replace(hour=hour, minute=random.randint(0, 59))
        
        # Check if festival day
        date_str = date_time.strftime('%Y-%m-%d')
        is_festival_day = date_str in festival_dates_set
        
        # Pick crime type
        if area in crime_weights_by_area:
            crime_type = weighted_choice(crime_weights_by_area[area], crime_weights_by_area[area])
        else:
            crime_type = weighted_choice(default_crime_weights, default_crime_weights)
        
        # Calculate severity (0-1 scale)
        severity_map = {
            "MURDER": 1.0, "ROBBERY": 0.9, "CHAIN SNATCHING": 0.8,
            "ASSAULT": 0.7, "VEHICLE THEFT": 0.6, "THEFT": 0.5,
            "MOBILE SNATCHING": 0.4, "FRAUD": 0.3, "CYBERCRIME": 0.3,
            "DRUG OFFENSE": 0.4, "HARASSMENT": 0.3, "DRUNK DRIVING": 0.2,
            "OTHER": 0.1
        }
        severity = severity_map.get(crime_type, 0.3)
        
        # Increase severity on festival days for theft/snatching
        if is_festival_day and crime_type in ["THEFT", "CHAIN SNATCHING"]:
            severity = min(1.0, severity * 1.3)
        
        # Arrest probability by crime type
        arrest_prob = {
            "DRUNK DRIVING": 0.8, "DRUG OFFENSE": 0.7, "ASSAULT": 0.5,
            "THEFT": 0.3, "VEHICLE THEFT": 0.25, "CYBERCRIME": 0.2,
            "ROBBERY": 0.15, "CHAIN SNATCHING": 0.1, "MOBILE SNATCHING": 0.1,
            "FRAUD": 0.05, "HARASSMENT": 0.05, "OTHER": 0.02
        }
        arrested = random.random() < arrest_prob.get(crime_type, 0.2)
        
        # Weapon usage probability
        weapon_prob = {
            "ROBBERY": 0.6, "ASSAULT": 0.4, "CHAIN SNATCHING": 0.3,
            "THEFT": 0.05, "VEHICLE THEFT": 0.05, "OTHER": 0.05
        }
        weapon_used = random.random() < weapon_prob.get(crime_type, 0.05)
        
        # Vehicle involvement
        vehicle_involved = random.random() < 0.3
        
        # Weather condition
        weather_options = ["Clear", "Hot", "Rain", "Fog"]
        weather_weights = [0.5, 0.25, 0.15, 0.1]
        weather_condition = weighted_choice(dict(zip(weather_options, weather_weights)), 
                                          dict(zip(weather_options, weather_weights)))
        
        # Police station (simplified)
        police_station = f"{area} Police Station"
        
        # Police zone
        police_zone = police_zone_mapping.get(area, "Hyderabad")
        
        # IPC section
        ipc_section = ipc_mapping.get(crime_type, "IPC-0")
        
        # Accused count
        accused_count = random.choices([1, 2, 3, 4, 5], weights=[0.6, 0.25, 0.1, 0.04, 0.01])[0]
        
        record = {
            "incident_id": f"INC-{i+1:06d}",
            "date_time": date_time.strftime("%Y-%m-%d %H:%M:%S"),
            "crime_type": crime_type,
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "area_name": area,
            "police_station": police_station,
            "police_zone": police_zone,
            "ipc_section": ipc_section,
            "accused_count": accused_count,
            "arrested": arrested,
            "weapon_used": weapon_used,
            "vehicle_involved": vehicle_involved,
            "severity": round(severity, 2),
            "weather_condition": weather_condition,
            "is_festival_day": is_festival_day
        }
        
        records.append(record)
        
        if (i + 1) % 5000 == 0:
            print(f"  Generated {i + 1}/{num_records} records...")
    
    return records

def save_dataset(records, output_dir):
    """Save dataset and summary statistics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    csv_path = output_dir / "hyderabad_crimes_mock.csv"
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = records[0].keys()
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"✅ Dataset saved to: {csv_path}")
    
    # Generate summary statistics
    area_counts = {}
    crime_counts = {}
    zone_counts = {}
    weather_counts = {}
    arrested_count = 0
    festival_count = 0
    weapon_count = 0
    vehicle_count = 0
    severity_sum = 0
    
    for record in records:
        # Area counts
        area = record["area_name"]
        area_counts[area] = area_counts.get(area, 0) + 1
        
        # Crime counts
        crime = record["crime_type"]
        crime_counts[crime] = crime_counts.get(crime, 0) + 1
        
        # Zone counts
        zone = record["police_zone"]
        zone_counts[zone] = zone_counts.get(zone, 0) + 1
        
        # Weather counts
        weather = record["weather_condition"]
        weather_counts[weather] = weather_counts.get(weather, 0) + 1
        
        # Other stats
        if record["arrested"]:
            arrested_count += 1
        if record["is_festival_day"]:
            festival_count += 1
        if record["weapon_used"]:
            weapon_count += 1
        if record["vehicle_involved"]:
            vehicle_count += 1
        severity_sum += record["severity"]
    
    summary = {
        "total_records": len(records),
        "date_range": {
            "start": min(r["date_time"] for r in records),
            "end": max(r["date_time"] for r in records)
        },
        "top_areas": dict(sorted(area_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
        "top_crime_types": dict(sorted(crime_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
        "arrest_rate": round((arrested_count / len(records)) * 100, 2),
        "festival_day_crimes": festival_count,
        "weapon_usage_rate": round((weapon_count / len(records)) * 100, 2),
        "vehicle_involvement_rate": round((vehicle_count / len(records)) * 100, 2),
        "average_severity": round(severity_sum / len(records), 3),
        "police_zones": zone_counts,
        "weather_conditions": weather_counts
    }
    
    # Save summary
    summary_path = output_dir / "hyderabad_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✅ Summary saved to: {summary_path}")
    
    return summary

def print_summary(summary):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("🛡️ HYDERABAD CRIME DATASET SUMMARY")
    print("="*60)
    print(f"📊 Total records: {summary['total_records']:,}")
    print(f"📅 Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")
    print(f"🚔 Arrest rate: {summary['arrest_rate']}%")
    print(f"🎉 Festival day crimes: {summary['festival_day_crimes']}")
    print(f"🔫 Weapon usage rate: {summary['weapon_usage_rate']}%")
    print(f"🚗 Vehicle involvement rate: {summary['vehicle_involvement_rate']}%")
    print(f"⚠️ Average severity: {summary['average_severity']}")
    
    print("\n🏙️ Top 5 Areas by Crime Count:")
    for area, count in list(summary['top_areas'].items())[:5]:
        print(f"  {area}: {count:,}")
    
    print("\n🔍 Top 5 Crime Types:")
    for crime, count in list(summary['top_crime_types'].items())[:5]:
        print(f"  {crime}: {count:,}")
    
    print("\n👮 Police Zones:")
    for zone, count in summary['police_zones'].items():
        print(f"  {zone}: {count:,}")
    
    print("="*60)

if __name__ == "__main__":
    print("🛡️ HYDERABAD CRIME MOCK DATASET GENERATOR")
    print("="*50)
    
    # Generate dataset
    records = generate_hyderabad_crimes(15000)
    
    # Save dataset
    summary = save_dataset(records, "data/raw")
    
    # Print summary
    print_summary(summary)
    
    print("\n🚀 Next Steps:")
    print("1. Dataset ready at: data/raw/hyderabad_crimes_mock.csv")
    print("2. Run: python src/pipeline/preprocess.py to build the graph")
    print("3. Run: streamlit run src/dashboard/app.py to view dashboard")
