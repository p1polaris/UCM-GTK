import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
import rasterio
import os

class RuleFeatureMapBuilder:
    """
    Builds rule feature maps from DEM, OSM, and Landsat data

    Fr channels:
    - Morphological: building distance, road connectivity
    - Spectral-phenological: PPD phase angle, phenological weight
    - Spatial-topographical: slope, elevation, flow direction, ecological zone
    """

    def __init__(self, rule_config, image_size=512):
        self.config = rule_config
        self.image_size = image_size

    def load_dem(self, dem_path):
        """Load DEM data from GeoTIFF"""
        with rasterio.open(dem_path) as src:
            dem = src.read(1)
            dem = self._resize(dem)
        return dem

    def load_osm_mask(self, osm_path, feature_type):
        """Load OSM rasterized mask"""
        with rasterio.open(osm_path) as src:
            mask = src.read(1)
            mask = self._resize(mask)
        return mask

    def compute_ndvi_series(self, landsat_dir):
        """Compute NDVI time series from Landsat images"""
        ndvi_series = []
        for file in sorted(os.listdir(landsat_dir)):
            if file.endswith(('.tif', '.tiff')):
                with rasterio.open(os.path.join(landsat_dir, file)) as src:
                    red = src.read(3)  # Band 4: Red
                    nir = src.read(4)  # Band 5: NIR
                    ndvi = (nir - red) / (nir + red + 1e-8)
                    ndvi = self._resize(ndvi)
                    ndvi_series.append(ndvi)
        return np.stack(ndvi_series, axis=0)

    def compute_building_distance(self, building_mask, threshold=50):
        """Building distance constraint (Section 3.1.1)"""
        dist = distance_transform_edt(1 - building_mask)
        dist_normalized = np.clip(dist / threshold, 0, 1)
        return dist_normalized

    def compute_road_connectivity(self, road_mask_t1, road_mask_t2):
        """Road connectivity via overlap ratio (Eq. 1)"""
        intersection = np.logical_and(road_mask_t1, road_mask_t2).sum()
        area_t2 = road_mask_t2.sum()
        if area_t2 == 0:
            return np.zeros_like(road_mask_t1)
        ratio = intersection / area_t2
        return np.ones_like(road_mask_t1) * ratio

    def compute_ppd(self, ndvi_series):

        from scipy.fft import fft, fftfreq

        H, W = ndvi_series.shape[1], ndvi_series.shape[2]
        ppd_map = np.zeros((H, W))

        for i in range(H):
            for j in range(W):
                signal = ndvi_series[:, i, j]
                fft_vals = fft(signal)
                freqs = fftfreq(len(signal))
                dominant_idx = np.argmax(np.abs(fft_vals[1:])) + 1
                phase = np.angle(fft_vals[dominant_idx])
                ppd_map[i, j] = (phase + np.pi) / (2 * np.pi)

        return ppd_map

    def compute_phenological_weight(self, ppd):
        """
        μ_enh = exp(-... ) × cos²(PPD/2)
        """
        sigma = self.config["ppd_sigma"]
        amplitude = np.exp(-ppd ** 2 / (2 * sigma ** 2))
        phase_term = np.cos(ppd * np.pi / 2) ** 2
        return amplitude * phase_term

    def compute_slope(self, dem, resolution=1):
        """Slope constraint (Section 3.1.3)"""
        dy, dx = np.gradient(dem, resolution)
        slope = np.arctan(np.sqrt(dx ** 2 + dy ** 2)) * 180 / np.pi
        slope_normalized = np.clip(slope / 90, 0, 1)
        return slope_normalized

    def compute_elevation_zone(self, dem):
        """Elevation-based constraint"""
        elevation_normalized = (dem - dem.min()) / (dem.max() - dem.min() + 1e-8)
        return elevation_normalized

    def compute_flow_direction(self, dem):
        """Water flow direction (D8 algorithm)"""
        dy, dx = np.gradient(dem)
        direction = np.arctan2(dy, dx)
        flow_normalized = (direction + np.pi) / (2 * np.pi)
        return flow_normalized

    def compute_ecological_zone(self, water_mask, buffer=500):
        """Ecological protection zone (Eq. 9)"""
        dist_to_water = distance_transform_edt(1 - water_mask)
        ecological = (dist_to_water > buffer).astype(np.float32)
        return ecological

    def _resize(self, arr):
        """Resize array to target image size"""
        import cv2
        return cv2.resize(arr, (self.image_size, self.image_size))

    def build(self, dem_path, osm_paths, landsat_dir):
        """
        Build complete rule feature map

        Returns:
            Fr: (H, W, Cr) rule feature map
        """
        # Load data
        dem = self.load_dem(dem_path)
        building_mask = self.load_osm_mask(osm_paths["building"], "building")
        road_mask_t1 = self.load_osm_mask(osm_paths["road_t1"], "road")
        road_mask_t2 = self.load_osm_mask(osm_paths["road_t2"], "road")
        water_mask = self.load_osm_mask(osm_paths["water"], "water")
        ndvi_series = self.compute_ndvi_series(landsat_dir)

        H, W = self.image_size, self.image_size
        Cr = 8
        Fr = np.zeros((H, W, Cr), dtype=np.float32)

        # Channel 0: Building distance (morphological)
        Fr[:, :, 0] = self.compute_building_distance(
            building_mask, self.config["building_distance_threshold"]
        )

        # Channel 1: Road connectivity (morphological)
        Fr[:, :, 1] = self.compute_road_connectivity(road_mask_t1, road_mask_t2)

        # Channel 2: PPD phase angle (spectral-phenological)
        ppd = self.compute_ppd(ndvi_series)
        Fr[:, :, 2] = ppd

        # Channel 3: Phenological weight (spectral-phenological)
        Fr[:, :, 3] = self.compute_phenological_weight(ppd)

        # Channel 4: Slope (spatial-topographical)
        Fr[:, :, 4] = self.compute_slope(dem)

        # Channel 5: Elevation (spatial-topographical)
        Fr[:, :, 5] = self.compute_elevation_zone(dem)

        # Channel 6: Flow direction (spatial-topographical)
        Fr[:, :, 6] = self.compute_flow_direction(dem)

        # Channel 7: Ecological zone (spatial-topographical)
        Fr[:, :, 7] = self.compute_ecological_zone(
            water_mask, self.config["ecological_buffer"]
        )

        return torch.from_numpy(Fr).permute(2, 0, 1).float()