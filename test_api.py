"""Call and test the two endpoints of the running API.
Usage:  python test_api.py            (default http://localhost:5000)
        python test_api.py http://host:port
"""
import json
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"

price_cases = [
    {"Make": "Toyota", "Type": "Land Cruiser", "Year": 2018, "Origin": "Saudi", "Color": "White",
     "Options": "Full", "Engine_Size": 5.7, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
     "Mileage": 95000, "Region": "Riyadh"},
    {"Make": "Hyundai", "Type": "Accent", "Year": 2016, "Origin": "Saudi", "Color": "Silver",
     "Options": "Standard", "Engine_Size": 1.6, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
     "Mileage": 180000, "Region": "Jeddah"},
    {"Make": "Toyota", "Type": "Camry", "Year": 2020, "Mileage": 40000},   # missing fields -> imputed
]
gear_cases = [
    {"Make": "Toyota", "Type": "Hilux", "Year": 2012, "Origin": "Saudi", "Options": "Standard",
     "Engine_Size": 2.7, "Fuel_Type": "Gas", "Mileage": 320000, "Price": 35000, "Negotiable": False},
    {"Make": "Lexus", "Type": "LX", "Year": 2019, "Origin": "Gulf Arabic", "Options": "Full",
     "Engine_Size": 5.7, "Fuel_Type": "Gas", "Mileage": 60000, "Price": 0, "Negotiable": True},
]

print("GET /health ->", requests.get(f"{BASE}/health", timeout=10).json())
for case in price_cases:
    r = requests.post(f"{BASE}/predict/price", json=case, timeout=10)
    print(f"\nPOST /predict/price [{r.status_code}]\n  in : {json.dumps(case)}\n  out: {r.json()}")
for case in gear_cases:
    r = requests.post(f"{BASE}/predict/gear_type", json=case, timeout=10)
    print(f"\nPOST /predict/gear_type [{r.status_code}]\n  in : {json.dumps(case)}\n  out: {r.json()}")
r = requests.post(f"{BASE}/predict/price", data="not json", timeout=10)
print(f"\nBad request test [{r.status_code}] -> {r.json()}")
