import os
import torch
import numpy as np
from tqdm import tqdm

# === Config ===
input_folder = r"C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs_db_m_with_psd_loop-29-full"  # Your folder
output_folder = r"C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs_db_m_with_psd_loop-29-full-normalized"  # Output folder

os.makedirs(output_folder, exist_ok=True)

# === Step 1: Collect all node features from all graphs ===
all_features = []

graph_paths = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.endswith('.pt')])
print(f"Total graphs found: {len(graph_paths)}")

for path in tqdm(graph_paths, desc="Collecting node features"):
    data = torch.load(path)
    x = data.x  # shape: [num_nodes, num_features]
    all_features.append(x)

# Concatenate all node features across all graphs
all_features = torch.cat(all_features, dim=0)  # shape: [total_nodes_in_all_graphs, num_features]
print(f"Total node features shape: {all_features.shape}")

# === Step 2: Compute mean and std for each feature dimension ===
feature_mean = all_features.mean(dim=0)
feature_std = all_features.std(dim=0)

# To prevent division by zero
feature_std[feature_std == 0] = 1.0

print("Feature-wise mean:", feature_mean)
print("Feature-wise std deviation:", feature_std)

# === Step 3: Normalize each graph’s node features ===
for path in tqdm(graph_paths, desc="Normalizing and saving graphs"):
    data = torch.load(path)
    
    # Normalize node features: (x - mean) / std
    data.x = (data.x - feature_mean) / feature_std
    
    # Save normalized graph to new folder
    out_path = os.path.join(output_folder, os.path.basename(path))
    torch.save(data, out_path)

print(f"✅ Normalized graphs saved in: {output_folder}")


