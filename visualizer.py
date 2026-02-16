import torch
from torch_geometric.data import Data
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.utils import to_networkx
import argparse

def visualize_graph(pt_file_path):
    # Load the PyTorch Geometric Data object
    data = torch.load(pt_file_path)

    # If it's a list, pick the first graph
    if isinstance(data, list):
        data = data[0]

    # Convert to NetworkX format
    G = to_networkx(data)
    G = G.to_undirected()  # Ensure the graph is undirected

    # Prepare node labels from node features (data.x)
    node_features = data.x
    labels = {}
    for i in range(node_features.shape[0]):
        feature = node_features[i].tolist()
        # Optional: display only first few features for readability
        feature_str = ','.join([f"{f:.2f}" for f in feature[:3]])  # Show first 3 features
        labels[i] = feature_str

    # Plot the graph
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)  # Position nodes with spring layout

    nx.draw(G, pos, with_labels=True, node_color='skyblue', edge_color='gray',
            node_size=500, font_size=8)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)

    plt.title("Graph Visualization with Node Features")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a PyG .pt Graph File with Node Features")
    parser.add_argument("--pt_file", type=str, required=True, help="Path to the .pt file containing the graph")

    args = parser.parse_args()
    visualize_graph(args.pt_file)
