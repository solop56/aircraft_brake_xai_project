import json, uuid
from pathlib import Path

def src(text):
    lines = text.split("\n")
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line + "\n")
        else:
            if line:
                result.append(line)
    return result

def md(text):
    return {"cell_type":"markdown","id":str(uuid.uuid4())[:8],"metadata":{},"source":src(text)}

def code(text):
    return {"cell_type":"code","id":str(uuid.uuid4())[:8],"execution_count":None,"metadata":{},"outputs":[],"source":src(text)}

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name":"Python 3","language":"python","name":"python3"},
        "language_info": {"name":"python","version":"3.10.11"},
    },
    "cells": []
}
C = nb["cells"].append

# Title
C(md(
    "# Aircraft Maintenance Effectiveness — Model Performance & Evaluation\n"
    "### Core Performance Metrics: Accuracy · Precision · Recall · F1-Score · Mean Absolute Error (MAE)\n\n"
    "---\n\n"
    "This notebook focuses strictly on the 5 developed models across the required performance metrics:\n"
    "- **Models**: Random Forest, XGBoost, Support Vector Machine (SVM), Neural Network (MLP), LSTM (Sequential)\n"
    "- **Metrics**: Accuracy, Precision, Recall, F1-Score, and Mean Absolute Error (MAE)\n"
    "- **Visualisations**:\n"
    "  1. **Confusion Matrix** (per model)\n"
    "  2. **Feature Importance** (per model)\n"
    "  3. **Line Chart** (multi-metric comparison)\n"
    "  4. **Area Chart** (multi-metric comparison)\n\n"
    "*(All other comparisons and metrics have been removed).*"
))

# 1. Setup
C(md("## 1. Environment & Setup"))
C(code(
    "from pathlib import Path\n"
    "import sys, time, warnings\n"
    "warnings.filterwarnings('ignore')\n"
    "\n"
    "PROJECT_ROOT = Path.cwd()\n"
    "if PROJECT_ROOT.name in ('notebooks', 'docs'):\n"
    "    PROJECT_ROOT = PROJECT_ROOT.parent\n"
    "sys.path.insert(0, str(PROJECT_ROOT))\n"
    "\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "from IPython.display import Image, display\n"
    "\n"
    "plots_dir = PROJECT_ROOT / 'outputs' / 'plots'\n"
    "reports_dir = PROJECT_ROOT / 'outputs' / 'reports'\n"
    "print('Project root:', PROJECT_ROOT)\n"
    "print('Outputs plots dir:', plots_dir.resolve())"
))

# 2. ETL
C(md("## 2. ETL Pipeline (Collect, Clean, Transform, Validate)"))
C(code(
    "from src.etl.pipeline import run_etl_pipeline\n"
    "\n"
    "df = run_etl_pipeline()\n"
    "print(f'Clean operational dataset: {df.shape[0]:,} rows x {df.shape[1]} columns')\n"
    "df.head()"
))

# 3. Train all models
C(md("## 3. Model Training & Evaluation (5 Models)"))
C(code(
    "from src.modeling.compare import run_all_models\n"
    "\n"
    "t0 = time.time()\n"
    "results = run_all_models()\n"
    "print(f'\\nAll 5 models trained and evaluated in {time.time()-t0:.1f}s')"
))

# 4. Results table
C(md("## 4. Model Performance Metrics Table\nAccuracy, Precision, Recall, F1-Score, and Mean Absolute Error (MAE)"))
C(code(
    "comp_csv = reports_dir / 'model_comparison.csv'\n"
    "if comp_csv.exists():\n"
    "    df_metrics = pd.read_csv(comp_csv).set_index('Model')\n"
    "else:\n"
    "    rows = []\n"
    "    for r in results:\n"
    "        rows.append({\n"
    "            'Model':     r.name,\n"
    "            'Accuracy':  round(r.accuracy,  4),\n"
    "            'Precision': round(r.precision, 4),\n"
    "            'Recall':    round(r.recall,    4),\n"
    "            'F1-Score':  round(r.f1,        4),\n"
    "            'MAE':       round(r.mae,        4),\n"
    "        })\n"
    "    df_metrics = pd.DataFrame(rows).set_index('Model')\n"
    "\n"
    "display(df_metrics.style\n"
    "        .background_gradient(cmap='RdYlGn',   subset=['Accuracy','Precision','Recall','F1-Score'])\n"
    "        .background_gradient(cmap='RdYlGn_r', subset=['MAE'])\n"
    "        .format(precision=4))"
))

# 5. Confusion Matrices
C(md("## 5. Visualisation 1: Confusion Matrix\nPer-model normalised confusion matrices with row-level percentages and count annotations."))
C(code(
    "models = [\n"
    "    ('Random Forest',     'confusion_matrix_random_forest.png'),\n"
    "    ('XGBoost',           'confusion_matrix_xgboost.png'),\n"
    "    ('SVM',               'confusion_matrix_svm.png'),\n"
    "    ('Neural Network',    'confusion_matrix_neural_network.png'),\n"
    "    ('LSTM (Sequential)', 'confusion_matrix_lstm_(sequential).png'),\n"
    "]\n"
    "\n"
    "for label, fname in models:\n"
    "    p = plots_dir / fname\n"
    "    print(f'\\n' + '='*50)\n"
    "    print(f'  Confusion Matrix: {label}')\n"
    "    print('='*50)\n"
    "    if p.exists():\n"
    "        display(Image(str(p), width=520))\n"
    "    else:\n"
    "        print(f'Plot not found: {fname}')"
))

# 6. Feature Importance
C(md("## 6. Visualisation 2: Feature Importance\nRanking of key predictive features across all models."))
C(code(
    "fi_models = [\n"
    "    ('Random Forest',     'feature_importance_random_forest.png'),\n"
    "    ('XGBoost',           'feature_importance_xgboost.png'),\n"
    "    ('SVM',               'feature_importance_svm.png'),\n"
    "    ('Neural Network',    'feature_importance_neural_network.png'),\n"
    "    ('LSTM (Sequential)', 'feature_importance_lstm_(sequential).png'),\n"
    "]\n"
    "\n"
    "for label, fname in fi_models:\n"
    "    p = plots_dir / fname\n"
    "    print(f'\\n' + '='*50)\n"
    "    print(f'  Feature Importance: {label}')\n"
    "    print('='*50)\n"
    "    if p.exists():\n"
    "        display(Image(str(p), width=560))\n"
    "    else:\n"
    "        print(f'Plot not found: {fname}')"
))

# 7. Line Chart
C(md("## 7. Visualisation 3: Line Chart\nMulti-metric comparison line chart displaying Accuracy, Precision, Recall, F1-Score, and MAE across all 5 models."))
C(code(
    "line_path = plots_dir / 'model_comparison_line.png'\n"
    "if line_path.exists():\n"
    "    display(Image(str(line_path), width=900))\n"
    "\n"
    "# Interactive inline render\n"
    "metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'MAE']\n"
    "colours = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F']\n"
    "markers = ['o', 's', 'D', '^', 'v']\n"
    "x = np.arange(len(df_metrics))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(13, 6))\n"
    "fig.patch.set_facecolor('#1C1C2E')\n"
    "ax.set_facecolor('#1C1C2E')\n"
    "\n"
    "for m, c, mk in zip(metrics, colours, markers):\n"
    "    vals = df_metrics[m].values\n"
    "    ax.plot(x, vals, marker=mk, linewidth=3.0, markersize=10,\n"
    "            label=m, color=c, markerfacecolor='white', markeredgewidth=2.0, zorder=3)\n"
    "    for xi, v in zip(x, vals):\n"
    "        ax.annotate(f'{v:.4f}', xy=(xi, v), xytext=(0, 10),\n"
    "                    textcoords='offset points', ha='center', fontsize=8.5, color=c, fontweight='bold')\n"
    "\n"
    "ax.set_xticks(x)\n"
    "ax.set_xticklabels(df_metrics.index, fontsize=11, color='#EAEAEA', fontweight='bold')\n"
    "ax.set_ylabel('Score / Error Value', fontsize=12, color='#EAEAEA')\n"
    "ax.set_ylim(-0.05, 1.25)\n"
    "ax.tick_params(colors='#EAEAEA')\n"
    "ax.set_title('Model Performance Comparison — Line Chart\\n(Accuracy · Precision · Recall · F1-Score · MAE)',\n"
    "             fontsize=13, color='#EAEAEA', fontweight='bold', pad=12)\n"
    "ax.legend(loc='upper right', fontsize=9.5, facecolor='#1C1C2E', edgecolor='#444466', labelcolor='#EAEAEA')\n"
    "ax.grid(axis='both', linestyle='--', alpha=0.3, color='#444466')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

# 8. Area Chart
C(md("## 8. Visualisation 4: Area Chart\nMulti-metric comparison area chart displaying Accuracy, Precision, Recall, F1-Score, and MAE across all 5 models."))
C(code(
    "area_path = plots_dir / 'model_comparison_area.png'\n"
    "if area_path.exists():\n"
    "    display(Image(str(area_path), width=900))\n"
    "\n"
    "# Interactive inline render\n"
    "fig, ax = plt.subplots(figsize=(13, 6))\n"
    "fig.patch.set_facecolor('#1C1C2E')\n"
    "ax.set_facecolor('#1C1C2E')\n"
    "\n"
    "for m, c, mk in zip(metrics, colours, markers):\n"
    "    vals = df_metrics[m].values\n"
    "    ax.fill_between(x, vals, alpha=0.18, color=c)\n"
    "    ax.plot(x, vals, linewidth=3.0, color=c, marker=mk, markersize=10,\n"
    "            markerfacecolor='white', markeredgewidth=2.0, label=m, zorder=4)\n"
    "    for xi, v in zip(x, vals):\n"
    "        ax.annotate(f'{v:.4f}', xy=(xi, v), xytext=(0, 10),\n"
    "                    textcoords='offset points', ha='center', fontsize=8.5, color=c, fontweight='bold')\n"
    "\n"
    "ax.set_xticks(x)\n"
    "ax.set_xticklabels(df_metrics.index, fontsize=11, color='#EAEAEA', fontweight='bold')\n"
    "ax.set_ylabel('Score / Error Value', fontsize=12, color='#EAEAEA')\n"
    "ax.set_ylim(0, 1.25)\n"
    "ax.tick_params(colors='#EAEAEA')\n"
    "ax.set_title('Model Performance Comparison — Area Chart\\n(Accuracy · Precision · Recall · F1-Score · MAE)',\n"
    "             fontsize=13, color='#EAEAEA', fontweight='bold', pad=12)\n"
    "ax.legend(loc='upper right', fontsize=9.5, facecolor='#1C1C2E', edgecolor='#444466', labelcolor='#EAEAEA')\n"
    "ax.grid(axis='y', linestyle='--', alpha=0.3, color='#444466')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

out_path = Path("notebooks") / "pipeline_run.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"Written -> {out_path.resolve()}")
print(f"Cells: {len(nb['cells'])}")
