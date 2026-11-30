import numpy as np

# Bands: B02 (490), B03 (560), B04 (665), B05 (705), B08 (842), B11 (1610), B12 (2190)
# Real Manganese oxide ore (pyrolusite/braunite): flat, dark, low reflectance
mn_ore_true = np.array([0.045, 0.055, 0.065, 0.070, 0.080, 0.110, 0.085])

# Real agricultural farmland / bare soil (Jalandhar):
soil_farmland = np.array([0.084, 0.112, 0.142, 0.178, 0.241, 0.303, 0.232])

# Real vegetated forest / crop:
vegetation = np.array([0.030, 0.050, 0.040, 0.150, 0.450, 0.200, 0.090])

def sam_angle_deg(v1, v2):
    cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return np.degrees(np.arccos(np.clip(cos_t, -1, 1)))

print("SAM angle to True Mn Ore:")
print("  True Mn Ore vs True Mn Ore:    ", sam_angle_deg(mn_ore_true, mn_ore_true))
print("  Farmland / Soil vs True Mn Ore:", sam_angle_deg(soil_farmland, mn_ore_true))
print("  Vegetation vs True Mn Ore:     ", sam_angle_deg(vegetation, mn_ore_true))

# And Euclidean / Spectral distance (which accounts for brightness):
print("\nSpectral Euclidean Distance to True Mn Ore:")
print("  True Mn Ore vs True Mn Ore:    ", np.linalg.norm(mn_ore_true - mn_ore_true))
print("  Farmland / Soil vs True Mn Ore:", np.linalg.norm(soil_farmland - mn_ore_true))
print("  Vegetation vs True Mn Ore:     ", np.linalg.norm(vegetation - mn_ore_true))
