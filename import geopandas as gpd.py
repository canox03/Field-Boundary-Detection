import geopandas as gpd
import matplotlib.pyplot as plt

# Load the shapefile
gdf = gpd.read_file("fields.shp")

# Plot
gdf.plot(figsize=(8,8), edgecolor="black", facecolor="lightgreen")
plt.title("Detected Field Boundaries")
plt.show()