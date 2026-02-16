import os
import pickle
import torch

# === Paths ===
pkl_path = r'C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs----02\all_sleep_edf_graphs_PSD_fully_connected.pkl'
save_dir = r'C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs----02\new_graphs_db_mi'
os.makedirs(save_dir, exist_ok=True)

# === Load the PKL file ===
print(f"🔄 Loading graph list from: {pkl_path}")
with open(pkl_path, 'rb') as f:
    graphs = pickle.load(f)

print(f"✅ Total graphs loaded: {len(graphs)}")

# === Save each graph as a separate .pt file ===
for idx, graph in enumerate(graphs):
    save_path = os.path.join(save_dir, f'graph_{idx}.pt')
    torch.save(graph, save_path)

print(f"📦 Saved {len(graphs)} graphs to: {save_dir}")
