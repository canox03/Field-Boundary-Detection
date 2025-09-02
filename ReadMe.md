# Field Boundary Detection from Satellite Imagery

## Overview
This project detects agricultural field boundaries from satellite images (GeoTIFF) and exports the results as polygons in a Shapefile.

## Steps
1. Preprocess the input image
2. Segment the image into different parcels using clustering
3. Extract boundaries and save as Shapefile

## How to Run
```bash
# Activate virtual environment
.venv\Scripts\Activate.ps1   # (PowerShell)
.venv\Scripts\activate.bat   # (CMD)

# Run project
python src/app.py
