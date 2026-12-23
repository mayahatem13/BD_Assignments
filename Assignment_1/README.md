# CSCI461 Introduction to Big Data — Assignment #1
## End-to-End SMS Spam Collection Analysis, NLP Pipeline & Machine Learning in Docker

---

## 1. Project Overview

This repository contains the complete reproducible Big Data & Machine Learning engineering pipeline for **CSCI461 Introduction to Big Data (Assignment #1)** using **Option 1: SMS Spam Collection Dataset** (Almeida et al., 2011).

The pipeline is packaged inside a containerized **Jupyter/SciPy Docker environment** (`quay.io/jupyter/scipy-notebook:latest`) and performs:
- **Section A — Data Analysis & Preprocessing**: Dataset schema inspection, duplicate & missing value resolution (preventing train/test data leakage), feature engineering (5 numerical features: `char_count`, `word_count`, `unique_word_count`, `avg_word_length`, `digit_count`), 3 feature transformations (Label Encoding, `pd.cut` Length Binning, and `MinMaxScaler`/`StandardScaler` normalization), `.loc`/`.iloc`/`np.r_` slicing, multi-strategy sampling comparisons (Simple Random, Stratified, and Cluster Sampling), and Pearson correlation analysis.
- **Section B — Natural Language Processing & Text Analysis**: Non-destructive regex text normalization (`cleaned_text` preserving original `message`), corpus tokenization statistics, Top-20 most frequent words before and after English stop-word removal, group-level statistical & visual comparison (`spam` vs. `ham`), and 5 structured analytical insights (`Observation`, `Evidence`, `Interpretation`).
- **Section C — Supervised & Unsupervised Machine Learning (+ Bonus Extension)**:
  - **Supervised Classification & Bonus Comparison**: Stratified 80/20 train-test split, TF-IDF vectorization with unigrams and bigrams (`ngram_range=(1, 2)`, `max_features=5000`), and head-to-head comparison between **Multinomial Naive Bayes (`MultinomialNB`)** and **Logistic Regression (`LogisticRegression`)** evaluated via Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
  - **Unsupervised Clustering**: Latent Semantic Analysis (`TruncatedSVD(n_components=100)` + `Normalizer`) on the TF-IDF matrix followed by systematic $k \in \{2, 3, 4, 5, 6\}$ evaluation using **Inertia (WCSS)** and **Silhouette Score**, final K-Means clustering, top representative terms per cluster, and cross-tabulation against ground-truth `ham`/`spam` labels.

---

## 2. Project Directory Structure

```text
bd-a1/
├── Dockerfile                        # Container specification built on quay.io/jupyter/scipy-notebook:latest
├── requirements.txt                  # Python dependencies (pandas, numpy, matplotlib, seaborn, scikit-learn, nltk, wordcloud, scipy)
├── README.md                         # Project documentation, Docker concepts, and execution guide
├── data/
│   └── dataset.csv                   # Standardized comma-separated SMS Spam Collection dataset (headers: label,message)
├── notebook/
│   └── analysis.ipynb                # Self-contained, fully executed Jupyter Notebook (Sections A, B, C + Bonus)
├── output/
│   ├── cleaned_data.csv              # Processed dataset with engineered features, transformations, and cleaned_text
│   ├── model_metrics.txt             # Supervised ML evaluation metrics, classification reports, and limitations
│   ├── cluster_summary.txt           # K-Means hyperparameter evaluation (k=2..6), Silhouette scores, cluster terms & cross-tab
│   └── figures/
│       ├── correlation_heatmap.png   # Heatmap of numerical text features & encoded target
│       ├── word_frequency_chart.png  # Side-by-side Top 20 words before vs. after stop-word removal
│       ├── group_comparison.png      # Multi-panel comparison of spam vs. ham distributions and top class words
│       ├── confusion_matrix.png      # Side-by-side confusion matrices for MultinomialNB and LogisticRegression
│       └── kmeans_evaluation.png     # Elbow (Inertia) and Silhouette Score curves across k in {2,3,4,5,6}
└── screenshots/                      # Directory for Docker & Jupyter execution screenshots
```

---

## 3. Core Docker Concepts

### Docker Image vs. Docker Container
| Concept | Definition | Role in This Project |
| :--- | :--- | :--- |
| **Docker Image** | An immutable, read-only template composed of layered filesystem snapshots, OS libraries, Python runtime, packages (`requirements.txt`), and project code defined by the `Dockerfile`. | Built once via `docker build -t bd-a1-sms .`. Guarantees identical software versions (`pandas`, `scikit-learn`, `nltk`, etc.) on any machine. |
| **Docker Container** | A runnable, isolated live instance of a Docker Image with its own writable top layer, process namespace, and virtual network interface. | Created and started via `docker run ... bd-a1-sms`. Executes the Jupyter Server and runs `notebook/analysis.ipynb`. Multiple containers can be spun up from the same image. |

### Port Mapping (`HOST_PORT:CONTAINER_PORT` via `-p 8888:8888`)
By default, a Docker container runs inside an isolated virtual network namespace; processes listening inside the container cannot be reached directly from the host browser.
- The flag `-p 8888:8888` follows the syntax `-p <HOST_PORT>:<CONTAINER_PORT>`:
  - **Left side (`8888` — `HOST_PORT`)**: The TCP port exposed on your local host machine (`http://localhost:8888`).
  - **Right side (`8888` — `CONTAINER_PORT`)**: The internal TCP port inside the container where the Jupyter Notebook server listens.
- Docker forwards incoming traffic from `localhost:8888` on the host directly to port `8888` inside the running container. (If port `8888` is busy on your host, you could map `-p 8889:8888` and access `http://localhost:8889` while Jupyter still listens on `8888` internally.)

### Bind Mounts (`-v "${PWD}/output:/home/jovyan/bd-a1/output"`)
Container filesystems are ephemeral—any files written inside a container are lost if the container is removed. Using a **Bind Mount** (`-v HOST_PATH:CONTAINER_PATH`) mounts the host's `./output` directory directly into `/home/jovyan/bd-a1/output` inside the container so that `cleaned_data.csv`, `model_metrics.txt`, `cluster_summary.txt`, and all figures in `output/figures/` persist immediately on the host disk.

---

## 4. Step-by-Step Docker Commands

### Step 1: Build the Docker Image
Navigate to the `bd-a1/` root directory and build the image:
```bash
cd bd-a1
docker build -t bd-a1-sms .
```

### Step 2: Run the Container with a Bind Mount
Run the container with port forwarding (`8888:8888`) and a bind mount linking the host `output/` folder to `/home/jovyan/bd-a1/output`:

**Linux / macOS / PowerShell:**
```bash
docker run -p 8888:8888 -v "${PWD}/output:/home/jovyan/bd-a1/output" --name bd-a1-container bd-a1-sms
```

**Windows Command Prompt (CMD):**
```cmd
docker run -p 8888:8888 -v "%cd%/output:/home/jovyan/bd-a1/output" --name bd-a1-container bd-a1-sms
```

> **Accessing JupyterLab / Notebook**: Copy the URL printed in the terminal logs containing the token (e.g., `http://127.0.0.1:8888/lab?token=<YOUR_TOKEN>`), open `notebook/analysis.ipynb`, and select **Kernel -> Restart Kernel and Run All Cells**.

#### Optional: Headless Batch Execution Inside the Container
To re-execute the entire notebook non-interactively and regenerate all artifacts in `output/`:
```bash
docker run --rm -v "${PWD}/output:/home/jovyan/bd-a1/output" bd-a1-sms \
  jupyter nbconvert --to notebook --execute --inplace /home/jovyan/bd-a1/notebook/analysis.ipynb
```

---

## 5. Container Lifecycle & Inspection Commands

Use the following commands in a separate terminal to verify and inspect the image and container lifecycle:

```bash
# 1. List local Docker images and verify bd-a1-sms exists
docker images

# 2. List currently running containers
docker ps

# 3. List all containers (including stopped/exited containers)
docker ps -a

# 4. View stdout/stderr logs and retrieve the Jupyter access token
docker logs bd-a1-container

# 5. Inspect low-level container metadata, network settings, and bind mounts
docker inspect bd-a1-container

# 6. Stop and restart the named container
docker stop bd-a1-container
docker start bd-a1-container

# 7. Remove the stopped container when finished
docker rm bd-a1-container
```

---

## 6. Tagging, Pushing, and Pulling with Docker Hub

Replace `<dockerhub-username>` with your actual Docker Hub account username:

```bash
# 1. Authenticate with Docker Hub
docker login

# 2. Tag the local image with your Docker Hub repository and version tag
docker tag bd-a1-sms <dockerhub-username>/bd-a1-sms:latest
docker tag bd-a1-sms <dockerhub-username>/bd-a1-sms:v1.0

# 3. Push the tagged image to Docker Hub
docker push <dockerhub-username>/bd-a1-sms:latest
docker push <dockerhub-username>/bd-a1-sms:v1.0

# 4. Pull the image on any machine to verify reproducibility
docker pull <dockerhub-username>/bd-a1-sms:latest
```

---

## 7. Summary of Generated Artifacts (`output/`)

| Artifact Path | Description |
| :--- | :--- |
| `output/cleaned_data.csv` | Deduplicated SMS dataset with engineered numerical columns, binned categories, scaled features, and normalized `cleaned_text`. |
| `output/model_metrics.txt` | Full evaluation report comparing `MultinomialNB` and `LogisticRegression` on TF-IDF `(1, 2)` n-grams (Accuracy, Precision, Recall, F1, Confusion Matrix, and model limitations). |
| `output/cluster_summary.txt` | Unsupervised LSA + K-Means evaluation table across $k \in \{2..6\}$ (Inertia & Silhouette Score), cluster sizes, top representative terms per cluster, and ground-truth cross-tabulation. |
| `output/figures/correlation_heatmap.png` | Annotated Pearson correlation matrix heatmap across numerical text features and encoded target. |
| `output/figures/word_frequency_chart.png` | Horizontal bar charts comparing the Top 20 corpus tokens before vs. after stop-word removal. |
| `output/figures/group_comparison.png` | Multi-panel visual comparison of `spam` vs. `ham` message length/word/digit distributions and class-specific Top 10 words. |
| `output/figures/confusion_matrix.png` | Side-by-side Confusion Matrices for `MultinomialNB` and `LogisticRegression` on the 20% stratified test split. |
| `output/figures/kmeans_evaluation.png` | Elbow Curve (Inertia) and Silhouette Score plot justifying the optimal cluster count $k$. |
