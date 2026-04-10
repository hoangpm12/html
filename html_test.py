import numpy as np
import pandas as pd
import plotly.express as px

# =========================
# 1) Tạo dữ liệu giả
# =========================
np.random.seed(42)

n1, n2, n3 = 120, 120, 120
n_anom = 25

cluster_0 = np.random.normal(loc=[0, 0, 0], scale=[0.8, 0.8, 0.8], size=(n1, 3))
cluster_1 = np.random.normal(loc=[5, 5, 4], scale=[0.9, 0.9, 0.9], size=(n2, 3))
cluster_2 = np.random.normal(loc=[-4, 4, -3], scale=[0.7, 0.7, 0.7], size=(n3, 3))

# Cụm bất thường nằm xa
anomaly_cluster = np.random.normal(
    loc=[12, -10, 11],
    scale=[0.5, 0.5, 0.5],
    size=(n_anom, 3)
)

X = np.vstack([cluster_0, cluster_1, cluster_2, anomaly_cluster])

labels = (
    ["Cluster 0"] * n1 +
    ["Cluster 1"] * n2 +
    ["Cluster 2"] * n3 +
    ["Anomalous Cluster"] * n_anom
)

df = pd.DataFrame(X, columns=["x", "y", "z"])
df["cluster"] = labels
df["type"] = df["cluster"].apply(lambda x: "Anomaly" if x == "Anomalous Cluster" else "Normal")

# =========================
# 2) Vẽ interactive 3D plot
# =========================
fig = px.scatter_3d(
    df,
    x="x",
    y="y",
    z="z",
    color="cluster",
    symbol="type",
    title="Interactive 3D Clustering Plot",
    hover_data=["cluster", "type"],
    opacity=0.85
)

fig.update_traces(marker=dict(size=5))

fig.update_layout(
    scene=dict(
        xaxis_title="Feature 1",
        yaxis_title="Feature 2",
        zaxis_title="Feature 3",
    ),
    legend_title="Group",
    margin=dict(l=0, r=0, b=0, t=50)
)

# =========================
# 3) Xuất HTML standalone
# =========================
output_file = "interactive_3d_clustering.html"

fig.write_html(
    output_file,
    full_html=True,
    include_plotlyjs=True
)

print(f"Saved HTML to: {output_file}")
print("Bạn có thể mở file này trên trình duyệt hoặc upload lên GitHub Pages.")