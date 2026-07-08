# ☄️ NASA Asteroid Hazard Predictor

Planetary defense machine learning classification model built on NASA telemetry observations to identify potentially hazardous Near-Earth Objects (NEOs).

---

## 📌 Project Overview
Near-Earth Objects (NEOs), primarily asteroids, are monitored continuously by NASA's Jet Propulsion Laboratory (JPL) because a small fraction of them pass close enough to Earth, and are large and fast enough, to pose a genuine collision risk. 

This project, **"NASA Asteroid Hazard Predictor Using Machine Learning,"** was undertaken during a 45-day summer internship program with **YBI Foundation**. It builds a supervised classification pipeline to predict whether an asteroid is potentially hazardous (`hazardous`: 1/0) based on physical and orbital characteristics exposed by NASA's Near-Earth Object Web Service (NeoWs) API.

---

## 📊 Dataset Profile
* **Source**: NASA Jet Propulsion Laboratory (JPL) NeoWs API
* **Total Observations**: 90,836 asteroid records
* **Class Distribution (Class Imbalance)**:
  * **Safe Asteroids (0)**: 90.27% (82,012 records)
  * **Hazardous Asteroids (1)**: 9.73% (8,824 records)

### Feature Descriptions
| Feature | Data Type | Description |
| :--- | :--- | :--- |
| `est_diameter_min` | float | Minimum estimated diameter of the asteroid (km) |
| `est_diameter_max` | float | Maximum estimated diameter of the asteroid (km) |
| `relative_velocity`| float | Velocity of the asteroid relative to Earth (km/h) |
| `miss_distance` | float | Distance by which the asteroid is predicted to miss Earth (km) |
| `absolute_magnitude`| float | Intrinsic brightness of the asteroid (lower = larger size) |
| `hazardous` (Target) | integer | Binary label: 1 if classified as Potentially Hazardous, 0 otherwise |

---

## ⚙️ Methodology & Pipeline
The project follows a structured data science pipeline:
1. **Data Collection**: Loaded directly from a GitHub-hosted clean snapshot of NASA telemetry.
2. **Preprocessing**: Dropped identifier columns (`id`, `name`, `orbiting_body`, `sentry_object`) and cast target to binary (1/0).
3. **Exploratory Data Analysis (EDA)**: Analyzed feature distributions (histograms with KDE curves), bivariate boxplots, and Pearson correlation coefficients.
4. **Clustering & PCA (Exploration)**: Scaled all features, performed **Principal Component Analysis (PCA)** to project the data in 2D, and applied **K-Means clustering** ($K=3$).
5. **Data Splitting**: Stratified 70:30 train-test partition (`random_state=2529`).
6. **Feature Scaling**: Scaled all numerical features using `StandardScaler` (fit on train split only).
7. **Model Training & Evaluation**: Trained five classification algorithms in parallel and compared performance metrics.

---

## 📈 Model Performance & Results
Because the dataset is heavily imbalanced (~90% vs ~10%), models were compared primarily on **Recall** (to minimize false negatives where a threat is missed) and **F1-Score**:

| Model | Accuracy | Recall | F1-Score | Best At |
| :--- | :--- | :--- | :--- | :--- |
| **Balanced Logistic Regression** | **0.7867** | **0.9204** | **0.4565** | **Highest Recall (Best for Planetary Defense)** |
| **Random Forest (100 trees)** | 0.9166 | 0.3967 | 0.4806 | Highest Overall Accuracy |
| **KNN (k=9)** | 0.9036 | 0.2515 | 0.3369 | Simplicity |
| **Decision Tree (depth 4)** | 0.9121 | 0.1184 | 0.2077 | Interpretability / Split Visualization |
| **Standard Logistic Regression** | 0.9023 | 0.0720 | 0.1255 | Probability Calibration |

### Key Findings
* **The Accuracy Trap**: Random Forest and Standard Logistic Regression exceed 90% accuracy but suffer from extremely poor Recall, missing up to 92% of actual hazardous asteroids.
* **Recall Optimization**: The **Balanced Logistic Regression** model (using `class_weight='balanced'`) successfully flags **92.04%** of hazardous asteroids, making it the most suitable model for a screening task where missing a real threat is highly critical.

---

## 📁 Repository Structure
```bash
├── YBI_NASA_PROJECT.ipynb  # Main Jupyter notebook containing code & plots
└── README.md               # Project documentation (this file)
```

---

## 🚀 How to Run the Notebook
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/nasa-asteroid-hazard-predictor.git
   ```
2. Navigate to the project folder:
   ```bash
   cd nasa-asteroid-hazard-predictor
   ```
3. Open the notebook in Jupyter or upload it to [Google Colab](https://colab.research.google.com/).
4. Run all cells to execute the pipeline and render the visualizations.
