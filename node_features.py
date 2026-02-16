import torch
from torch_geometric.data import Data

# === Provide your .pt file path here ===
graph_path = r"C:/Users/P Deepak Sai/Downloads/HGP-SL-master/sleep_data/graphs_db_m_with_psd_loop-29-full-normalized/graph_700.pt"

# === Load the graph ===
data = torch.load(graph_path)

print("✅ Graph Loaded!")
print(f"Number of Nodes: {data.num_nodes}")
print(f"Node Feature Shape: {data.x.shape}")  # [num_nodes, num_features]
print("\nNode Features (x):\n", data.x)

# === Optional: Print label ===
if hasattr(data, 'y'):
    print("\nGraph Label (y):", data.y.item())
