import os
import mne
import numpy as np
from torch_geometric.data import Data
import torch
import pickle
from scipy.signal import welch

# === Paths ===
data_dir = r'C:\Users\P Deepak Sai\Downloads\sleep-edf-database-1.0.0\sleep-telemetry'
save_dir = r'C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs_db_m_with_psd_loop-29-full'
os.makedirs(save_dir, exist_ok=True)

# === Collect PSG-Hypnogram file pairs ===
psg_files = [f for f in os.listdir(data_dir) if 'PSG.edf' in f]
hyp_files = [f for f in os.listdir(data_dir) if 'Hypnogram.edf' in f]

file_pairs = []
print("🔍 Matched PSG-Hypnogram file pairs:\n")
for psg_file in psg_files:
    base_id = psg_file[:7]
    matching_hyp = [hyp for hyp in hyp_files if hyp.startswith(base_id)]
    if matching_hyp:
        print(f"📄 PSG: {psg_file}  <-->  Hypnogram: {matching_hyp[0]}")
        file_pairs.append((psg_file, matching_hyp[0]))

print(f"\n✅ Total matched pairs: {len(file_pairs)}\n")

# === Sleep Stages Mapping ===
label_map = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4
}

# === PSD Feature Extraction ===
def compute_psd_features(signal, sfreq):
    freqs, psd = welch(signal, sfreq, nperseg=sfreq*2)
    delta = np.mean(psd[(freqs >= 0.5) & (freqs < 4)])
    theta = np.mean(psd[(freqs >= 4) & (freqs < 8)])
    alpha = np.mean(psd[(freqs >= 8) & (freqs < 12)])
    beta  = np.mean(psd[(freqs >= 12) & (freqs < 30)])
    return np.array([delta, theta, alpha, beta])

def extract_psd_features(data_chunk, sfreq):
    num_channels = data_chunk.shape[0]
    psd_features = []
    for ch in range(num_channels):
        psd_feat = compute_psd_features(data_chunk[ch], sfreq)
        psd_features.append(psd_feat)
    return np.array(psd_features)  # shape: [channels, 4]

# === Closed Loop Edge Construction ===
def build_loop_graph(num_nodes):
    edge_list = []
    for i in range(num_nodes):
        next_node = (i + 1) % num_nodes
        edge_list.append([i, next_node])
        edge_list.append([next_node, i])  # undirected
    return torch.tensor(edge_list, dtype=torch.long).t().contiguous()

# === Main Graph Generation ===
graphs = []
total_skipped = 0
total_skipped_W = 0

for psg_file, hyp_file in file_pairs:
    print(f"🔄 Processing PSG: {psg_file} and Hypnogram: {hyp_file}")

    raw = mne.io.read_raw_edf(os.path.join(data_dir, psg_file), preload=True, verbose=False)
    annotations = mne.read_annotations(os.path.join(data_dir, hyp_file))
    raw.set_annotations(annotations)

    sampling_rate = int(raw.info['sfreq'])
    window_size_sec = 30
    window_size = sampling_rate * window_size_sec

    all_channels = raw.ch_names
    selected_channels = [ch for ch in all_channels if ch != 'Marker']

    skipped = 0
    skipped_W = 0

    for idx, (start, duration, label) in enumerate(zip(annotations.onset, annotations.duration, annotations.description)):
        if label not in label_map:
            skipped += 1
            continue

        mapped_label = label_map[label]
        if mapped_label == 0:  # Skip wake stage if you want
            skipped_W += 1
            continue

        n_windows = int(duration // window_size_sec)
        for w in range(n_windows):
            segment_start = start + w * window_size_sec
            segment_stop = segment_start + window_size_sec
            data_chunk = raw.copy().pick_channels(selected_channels).crop(
                tmin=segment_start, tmax=segment_stop).get_data()

            psd_features = extract_psd_features(data_chunk, sampling_rate)  # [channels, 4]
            x = torch.tensor(psd_features, dtype=torch.float32)  # node features

            edge_index = build_loop_graph(psd_features.shape[0])  # closed loop
            y = torch.tensor([mapped_label], dtype=torch.long)

            graphs.append(Data(x=x, edge_index=edge_index, y=y))

    print(f"✅ Extracted from {psg_file}: {len(graphs)} graphs so far. Skipped labels: {skipped}, Skipped 'W': {skipped_W}")
    total_skipped += skipped
    total_skipped_W += skipped_W

print("\n📊 Summary:")
print(f"Total graph segments extracted: {len(graphs)}")
print(f"Total skipped unknown labels: {total_skipped}")
print(f"Total skipped 'Sleep stage W': {total_skipped_W}")

save_path = os.path.join(save_dir, 'all_sleep_edf_graphs_PSD_loop.pkl')
with open(save_path, 'wb') as f:
    pickle.dump(graphs, f)

print(f"\n📦 Saved {len(graphs)} graphs to: {save_path}")
