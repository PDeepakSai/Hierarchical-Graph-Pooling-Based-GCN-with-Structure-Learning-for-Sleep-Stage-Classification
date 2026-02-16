import matplotlib.pyplot as plt

# Complete label distribution (example values from Sleep-EDF dataset)
label_counts = {
    # 1: 3653,  # N1 (Lightest)
    2: 19851, # N2 (Light)
    3: 6415  # N3/N4 (Deep)
    # 4: 8349   # REM
}

label_names = {
    # 1: 'N1 (Lightest)',
    2: 'N2 (Light)',
    3: 'N3/N4 (Deep)',
    # 4: 'REM (Dreaming)'
}

labels = [label_names[k] for k in label_counts]
sizes = list(label_counts.values())
colors = ['#ff9999', '#66b3ff', '#99ff99', '#c2c2f0']

# Plot pie chart with 3D effect using shadow
plt.figure(figsize=(10, 10))
plt.pie(
    sizes, 
    labels=labels, 
    colors=colors, 
    autopct='%1.1f%%', 
    startangle=140,
    shadow=True
)
plt.title("Sleep Stage Distribution (3D-style Pie)", fontsize=16)
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()
