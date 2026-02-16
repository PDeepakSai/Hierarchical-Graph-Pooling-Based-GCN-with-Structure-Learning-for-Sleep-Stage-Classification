import os
import torch

# Folder path
folder_path = r'C:\Users\P Deepak Sai\Downloads\HGP-SL-master\sleep_data\graphs_db_m_with_psd_loop-29-full-normalized'

# Counter
deleted = 0
total = 0

for file_name in os.listdir(folder_path):
    if file_name.endswith('.pt'):
        total += 1
        file_path = os.path.join(folder_path, file_name)
        
        # Load the graph
        data = torch.load(file_path)
        
        # Check label
        if data.y.item() == 1:
            os.remove(file_path)
            deleted += 1
            print(f"Deleted: {file_name}")

print(f"\nTotal files checked: {total}")
print(f"Total files deleted (label 0): {deleted}")
print("✔️ Done!")
