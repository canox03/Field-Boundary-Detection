# field_boundary_detection.py
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu, sobel, gaussian
from skimage.morphology import remove_small_objects, remove_small_holes, closing, square
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def read_raster(path, downsample=1):
    with rasterio.open(path) as src:
        data = src.read(out_shape=(src.count,
                                  src.height // downsample,
                                  src.width // downsample)) if downsample > 1 else src.read()
        transform = src.transform if downsample == 1 else src.transform * rasterio.Affine.scale(
            src.width / (src.width // downsample),
            src.height / (src.height // downsample)
        )
        crs = src.crs
    data = data.astype(np.float32)
    return data, transform, crs

def compute_ndvi(data, red_idx=2, nir_idx=3):
    """Assumes 0-based: common ordering is [B,G,R,NIR] or [R,G,B,NIR] - defaults try R=2,NIR=3."""
    if data.shape[0] <= max(red_idx, nir_idx):
        return None
    red = data[red_idx].astype(np.float32)
    nir = data[nir_idx].astype(np.float32)
    denom = (nir + red)
    denom[denom == 0] = 1e-6
    ndvi = (nir - red) / denom
    ndvi = (ndvi - np.nanmin(ndvi)) / (np.nanmax(ndvi) - np.nanmin(ndvi) + 1e-6)
    return ndvi

def pca_intensity(data):
    B,H,W = data.shape
    X = data.reshape(B, -1).T
    pca = PCA(n_components=1, random_state=0)
    comp = pca.fit_transform(X).reshape(H,W)
    comp = (comp - comp.min())/(comp.max()-comp.min()+1e-6)
    return comp

def build_features(data, ndvi=None, sigma=1.0):
    """Return (H,W,chan) feature image"""
    B,H,W = data.shape
    bands = np.transpose(data,(1,2,0))  # (H,W,B)
    feats = [bands]
    if ndvi is not None:
        feats.append(ndvi[...,None])
    # add texture (edge) from intensity
    intensity = pca_intensity(data) if ndvi is None else ndvi
    edge = sobel(gaussian(intensity, sigma=sigma))
    feats.append(edge[...,None])
    feat_img = np.concatenate(feats, axis=2)
    return feat_img

def cluster_pixels(feat_img, n_clusters=6):
    H,W,C = feat_img.shape
    X = feat_img.reshape(-1,C)
    km = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = km.fit_predict(X).reshape(H,W)
    return labels

def choose_field_clusters(labels, ndvi=None):
    """Return list of cluster ids considered 'fields'."""
    n_labels = labels.max()+1
    mean_ndvi = []
    perc = []
    for k in range(n_labels):
        mask = (labels==k)
        perc.append(mask.sum()/mask.size)
        if ndvi is not None:
            mean_ndvi.append(ndvi[mask].mean() if mask.sum()>0 else 0.0)
        else:
            mean_ndvi.append(None)
    # If NDVI available: use Otsu on NDVI to pick clusters whose mean_ndvi > threshold
    if ndvi is not None:
        try:
            th = threshold_otsu(ndvi[~np.isnan(ndvi)])
        except Exception:
            th = 0.2
        selected = [k for k,m in enumerate(mean_ndvi) if (m is not None and m > th*0.9)]
    else:
        # Fallback: pick clusters that cover a reasonable fraction and have higher mean intensity
        selected = sorted(range(len(perc)), key=lambda k: perc[k], reverse=True)[:2]
    # Debug print:
    print("Clusters:", list(range(n_labels)))
    if ndvi is not None:
        print("Cluster mean NDVI:", ["{:.3f}".format(x if x is not None else 0) for x in mean_ndvi])
        print("Otsu NDVI threshold:", round(float(th),3))
    print("Cluster cover fractions:", ["{:.3f}".format(x) for x in perc])
    print("Selected clusters (as fields):", selected)
    return selected

def clean_mask(mask, min_area_pixels=500, hole_area_pixels=200):
    mask = mask.astype(bool)
    mask = remove_small_objects(mask, min_size=min_area_pixels)
    mask = remove_small_holes(mask, area_threshold=hole_area_pixels)
    # closing to connect boundaries a bit
    mask = closing(mask, square(3))
    return mask

def polygons_from_mask(mask, transform, crs, min_area_m2=500.0):
    # Extract polygons only where mask==True
    results = []
    for geom, val in shapes(mask.astype('uint8'), mask=mask.astype('uint8'), transform=transform):
        poly = shape(geom)
        results.append(poly)
    if not results:
        return gpd.GeoDataFrame(columns=['geometry'], geometry='geometry', crs=crs)
    gdf = gpd.GeoDataFrame(geometry=results, crs=crs)
    # compute area in m^2 robustly: if geographic (lat/lon) reproject to web mercator for area calc
    try:
        if gdf.crs is not None and (not gdf.crs.is_geographic):
            gdf['area_m2'] = gdf.geometry.area
        else:
            gdf_proj = gdf.to_crs(epsg=3857)
            gdf['area_m2'] = gdf_proj.geometry.area
    except Exception:
        gdf['area_m2'] = 0.0
    # filter by area
    gdf = gdf[gdf['area_m2'] >= min_area_m2].copy()
    gdf.reset_index(drop=True, inplace=True)
    return gdf

def visualize_intermediate(img, ndvi, labels, mask, gdf=None):
    fig, axs = plt.subplots(1,4, figsize=(18,5))
    # original RGB or first 3 bands
    if img.shape[0] >= 3:
        rgb = np.dstack([img[0], img[1], img[2]])
        rgb = np.clip(rgb,0,1)
        axs[0].imshow(rgb)
    else:
        axs[0].imshow(img[0], cmap='gray')
    axs[0].set_title("Input (RGB or band1)")
    axs[0].axis('off')

    if ndvi is not None:
        axs[1].imshow(ndvi, vmin=0, vmax=1)
        axs[1].set_title("NDVI")
    else:
        axs[1].imshow(pca_intensity(img), cmap='viridis')
        axs[1].set_title("PCA intensity")
    axs[1].axis('off')

    axs[2].imshow(labels, cmap='tab20')
    axs[2].set_title("KMeans labels")
    axs[2].axis('off')

    axs[3].imshow(mask, cmap='gray')
    axs[3].set_title("Final cleaned mask")
    axs[3].axis('off')

    plt.tight_layout()
    if gdf is not None and not gdf.empty:
        # overlay polygons on RGB in a new figure
        fig2, ax2 = plt.subplots(1,1, figsize=(8,8))
        if img.shape[0] >= 3:
            ax2.imshow(rgb)
        else:
            ax2.imshow(img[0], cmap='gray')
        gdf.boundary.plot(ax=ax2, edgecolor='red', linewidth=1)
        ax2.set_title("Detected polygons overlay")
        ax2.axis('off')
    plt.show()

def run(path_in="input.tif",
        n_clusters=6,
        min_area_m2=500.0,
        min_area_pixels=None,
        downsample=1,
        red_idx=2, nir_idx=3,
        smoothing_sigma=1.0,
        debug=True,
        out_shp="fields.shp"):
    data, transform, crs = read_raster(path_in, downsample=downsample)
    B,H,W = data.shape
    print("Raster bands, HxW:", B, H, W)
    # Normalize bands 0..1
    for i in range(B):
        band = data[i]
        data[i] = (band - np.nanpercentile(band,2))/(np.nanpercentile(band,98)-np.nanpercentile(band,2)+1e-6)
    # Try NDVI
    ndvi = None
    if B >= 4:
        ndvi = compute_ndvi(data, red_idx=red_idx, nir_idx=nir_idx)
        print("NDVI computed using indices red:", red_idx, "nir:", nir_idx)
    else:
        print("NDVI not available (band count < 4). Using PCA intensity as fallback.")
    feat = build_features(data, ndvi=ndvi, sigma=smoothing_sigma)
    labels = cluster_pixels(feat, n_clusters=n_clusters)
    selected_clusters = choose_field_clusters(labels, ndvi=ndvi)
    mask = np.isin(labels, selected_clusters)
    # compute pixel area (approx) to convert min_area_m2 to pixels if needed
    pix_w = transform.a
    pix_h = transform.e
    pixel_area = abs(pix_w * pix_h) if (pix_w is not None and pix_h is not None) else 1.0
    if min_area_pixels is None:
        min_area_pixels = max(50, int(min_area_m2 / (pixel_area + 1e-9)))
    # Clean
    mask_clean = clean_mask(mask, min_area_pixels=min_area_pixels, hole_area_pixels=int(min_area_pixels/5))
    # polygons and filter by area
    gdf = polygons_from_mask(mask_clean, transform, crs, min_area_m2=min_area_m2)
    if gdf.empty:
        print("No polygons passed the area filter. Try lowering min_area_m2 or check selected clusters.")
    else:
        print("Number of polygons saved:", len(gdf))
        gdf.to_file(out_shp)
        print("Saved shapefile:", out_shp)
    if debug:
        visualize_intermediate(data, ndvi, labels, mask_clean, gdf if not gdf.empty else None)

if __name__ == "__main__":
    # Replace input.tif with your file name
    run(path_in="input.tif",
        n_clusters=6,
        min_area_m2=1000.0,   # tune this (area in m^2)
        downsample=1,
        red_idx=2, nir_idx=3, # adjust if your band order differs (0-based)
        smoothing_sigma=1.0,
        debug=True,
        out_shp="fields.shp")
