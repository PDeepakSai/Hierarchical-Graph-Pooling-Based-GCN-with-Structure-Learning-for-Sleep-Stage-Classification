import os
import torch
from collections import Counter

# Specify the exact path where the graphs are stored
graphs_path = r'C:/Users/P Deepak Sai/Downloads/HGP-SL-master/sleep_data/graphs_db_m_with_psd_loop-29-full-normalized'

# List all .pt files in the folder (graph data)
graph_files = [f for f in os.listdir(graphs_path) if f.endswith('.pt')]

print(f"Total graph files found: {len(graph_files)}")

labels = []

# Loop through each .pt file, load it, and collect the label
for file in graph_files:
    data = torch.load(os.path.join(graphs_path, file))
    labels.append(data.y.item())  # 'y' holds the label for this graph

# Count the label distribution
label_counts = Counter(labels)

print("Label distribution:", label_counts)
