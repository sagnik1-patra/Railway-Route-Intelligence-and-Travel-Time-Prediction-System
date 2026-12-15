# AI-Based Railway Route Intelligence and Travel Time Prediction System

## Project Overview

The Railway Route Intelligence and Travel Time Prediction System is an Artificial Intelligence and Machine Learning-based project designed to analyse railway schedules, station connectivity, route distances and journey durations.

The system uses historical Indian railway timetable data to predict scheduled journey durations using Machine Learning, Deep Learning and nature-inspired optimisation algorithms.

The project integrates Artificial Immune System (AIS) and Particle Swarm Optimisation (PSO) to optimise model hyperparameters, minimise prediction errors and investigate improvements in predictive performance.

---

## Project Visualisation

### Machine Learning Model Performance

![Accuracy Graph](accuracy_graph.png)

The above graph represents the comparative R² performance of the implemented machine learning and deep learning regression models.

---

## Project Objectives

- Analyse historical railway timetable data.
- Predict scheduled railway journey durations.
- Analyse railway route characteristics.
- Understand station-wise travel patterns.
- Identify relationships between distance and journey duration.
- Handle overnight and multi-day railway journeys.
- Compare multiple machine learning regression algorithms.
- Develop an Artificial Neural Network for travel time prediction.
- Optimise model hyperparameters using AIS.
- Optimise model hyperparameters using PSO.
- Minimise railway journey prediction errors.
- Generate automated analytical reports and visualisations.
- Save trained models for future predictions.
- Compare standard and optimised machine learning models.

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Primary programming language |
| Pandas | Dataset processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning implementation |
| TensorFlow | Deep learning framework |
| Keras | Artificial Neural Network development |
| XGBoost | Gradient-boosted regression |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Joblib | Model serialisation |
| HDF5 | Neural network model storage |
| JSON | Configuration management |
| YAML | Model configuration storage |
| Jupyter Notebook | Model development and experimentation |
| AIS | Bio-inspired hyperparameter optimisation |
| PSO | Swarm intelligence optimisation |

---

## Dataset Description

### Dataset Name

Train_details_22122017.csv

### Dataset Information

- Total original records: 186,124
- Total original attributes: 12
- Dataset type: Railway timetable data
- Domain: Transportation and Railway Analytics
- Problem type: Supervised Machine Learning
- Prediction task: Regression
- Target unit: Minutes

### Dataset Attributes

| Attribute | Description |
|-----------|-------------|
| Train No | Unique train identification number |
| Train Name | Name of the railway service |
| SEQ | Sequential position of a station |
| Station Code | Railway station identification code |
| Station Name | Name of the railway station |
| Arrival time | Scheduled station arrival time |
| Departure Time | Scheduled station departure time |
| Distance | Cumulative route distance in kilometres |
| Source Station | Source station code |
| Source Station Name | Name of the originating station |
| Destination Station | Destination station code |
| Destination Station Name | Name of the final destination |

---

## Problem Statement

Railway networks consist of numerous trains, stations and interconnected routes.

Understanding journey durations and railway travel patterns is important for transportation planning, passenger information systems and railway schedule analysis.

Traditional timetable analysis provides scheduled arrival and departure information but does not automatically learn relationships between railway route characteristics and journey duration.

This project develops an intelligent predictive system that uses historical railway timetable information to estimate scheduled journey durations.

Machine learning models are further optimised using Artificial Immune System and Particle Swarm Optimisation to investigate improved predictive performance.

---

## Proposed Solution

The proposed system integrates three computational approaches:

### 1. Standard Machine Learning

Multiple regression algorithms are trained using engineered railway route features.

### 2. Artificial Immune System

A Clonal Selection Algorithm optimises machine learning and neural network hyperparameters using antibody selection, cloning and hypermutation.

### 3. Particle Swarm Optimisation

A population of particles explores the hyperparameter search space using personal best and global best solutions.

The performance of these approaches is evaluated using independent test data.

---

## System Architecture

```mermaid
flowchart TD
    A[Railway Timetable Dataset] --> B[Data Cleaning]
    B --> C[Route Reconstruction]
    C --> D[Time Conversion]
    D --> E[Feature Engineering]
    E --> F[Group-Based Data Splitting]
    F --> G[Data Preprocessing]

    G --> H[Standard Machine Learning]
    G --> I[Artificial Immune System]
    G --> J[Particle Swarm Optimisation]

    H --> K[Model Training]
    I --> L[AIS Hyperparameter Optimisation]
    J --> M[PSO Hyperparameter Optimisation]

    L --> K
    M --> K

    K --> N[Model Evaluation]
    N --> O[Performance Comparison]
    O --> P[Journey Duration Prediction]
    P --> Q[Reports and Visualisations]
    P --> R[Model Storage]
```

---

## Project Workflow

1. Import the railway timetable dataset.
2. Validate the dataset structure.
3. Remove duplicate and invalid records.
4. Convert arrival and departure times into minutes.
5. Group railway records according to train routes.
6. Arrange stations according to their sequence.
7. Handle midnight rollover.
8. Calculate scheduled journey durations.
9. Generate additional railway route features.
10. Separate numerical and categorical attributes.
11. Divide data into training, validation and testing sets.
12. Perform data preprocessing.
13. Train standard machine learning models.
14. Train an Artificial Neural Network.
15. Optimise hyperparameters using AIS.
16. Optimise hyperparameters using PSO.
17. Evaluate model performance.
18. Generate predictions.
19. Save trained models.
20. Generate graphs and analytical reports.

---

## Data Preprocessing

The following preprocessing techniques are implemented:

- Missing value handling.
- Duplicate record removal.
- Invalid distance removal.
- Station sequence validation.
- Railway route consistency checking.
- Arrival and departure time conversion.
- Source and destination time correction.
- Midnight rollover handling.
- Numerical feature scaling.
- Categorical feature encoding.
- Median imputation.
- Most frequent value imputation.
- Independent training and testing partitions.

### Group-Based Data Splitting

The system uses GroupShuffleSplit with train numbers as groups.

This prevents records belonging to the same train from appearing across training, validation and testing partitions.

Approximate group-level distribution:

| Partition | Percentage |
|-----------|------------|
| Training | 64% |
| Validation | 16% |
| Testing | 20% |

Actual record-level percentages may vary depending on the number of stations associated with each train.

---

## Feature Engineering

The system generates additional features from railway timetable information.

| Feature | Description |
|---------|-------------|
| SEQ | Station sequence number |
| Distance | Distance travelled from the source |
| Segment_Distance | Distance between consecutive stations |
| Total_Route_Distance | Complete railway route distance |
| Total_Stations | Number of stations in the route |
| Remaining_Distance | Distance remaining to the destination |
| Route_Progress | Proportion of the route completed |
| Source_Departure_Minutes | Source departure time in minutes |
| Departure_Hour | Hour of departure from the source |
| Station Code | Current railway station |
| Source Station | Originating railway station |
| Destination Station | Final railway station |

### Additional Analytical Features

- Absolute arrival time.
- Absolute departure time.
- Station halt duration.
- Scheduled journey duration.

Arrival times and halt durations are not directly supplied as predictive features when they could reveal the target information.

---

## Target Variable

The target variable is:

Journey_Duration_Minutes

It represents the scheduled elapsed time between departure from the source station and arrival at a particular station.

### Journey Duration Calculation

$$
JourneyDuration = AbsoluteArrivalTime - SourceDepartureTime
$$

### Segment Distance

$$
SegmentDistance_i = Distance_i - Distance_{i-1}
$$

### Remaining Distance

$$
RemainingDistance = TotalRouteDistance - Distance
$$

### Route Progress

$$
RouteProgress = \frac{Distance}{TotalRouteDistance}
$$

### Halt Duration

$$
HaltDuration = AbsoluteDepartureTime - AbsoluteArrivalTime
$$

---

## Overnight Journey Handling

Railway journeys frequently extend beyond midnight.

The system handles midnight rollover by adding 1,440 minutes whenever the next scheduled arrival or departure time falls before the preceding absolute timestamp.

For example:

- Source departure: 22:00
- Next station arrival: 02:00
- Scheduled journey duration: 240 minutes

This approach supports the reconstruction of overnight and multi-day railway schedules, subject to the available timetable information.

---

## Machine Learning Algorithms

### 1. Linear Regression

Linear Regression establishes a reference relationship between railway route features and scheduled journey duration.

It serves as an interpretable baseline model.

### 2. Decision Tree Regressor

Decision Tree Regression divides the feature space into decision regions to capture nonlinear relationships.

### 3. Random Forest Regressor

Random Forest combines multiple decision trees to improve prediction stability and reduce overfitting.

### 4. Extra Trees Regressor

Extra Trees introduces additional randomness during tree construction to improve model diversity.

### 5. Gradient Boosting Regressor

Gradient Boosting sequentially develops regression trees that attempt to correct the errors of previous models.

### 6. XGBoost Regressor

XGBoost implements an optimised gradient boosting framework for structured data regression.

### 7. Artificial Neural Network

The Artificial Neural Network learns complex nonlinear relationships between railway route features and journey duration.

---

## Deep Learning Architecture

The ANN architecture consists of:

- Input layer.
- First fully connected hidden layer.
- Dropout layer.
- Second fully connected hidden layer.
- Dropout layer.
- Third fully connected hidden layer.
- Regression output layer.

### Neural Network Structure

```mermaid
flowchart TD
    A[Railway Input Features] --> B[Dense Hidden Layer 1]
    B --> C[Dropout Layer]
    C --> D[Dense Hidden Layer 2]
    D --> E[Dropout Layer]
    E --> F[Dense Hidden Layer 3]
    F --> G[Softplus Output Layer]
    G --> H[Predicted Journey Duration]
```

### ANN Configuration

| Parameter | Configuration |
|-----------|---------------|
| Hidden activation | ReLU |
| Output activation | Softplus |
| Optimiser | Adam |
| Loss function | Mean Squared Error |
| Evaluation metric | Mean Absolute Error |
| Regularisation | Dropout |
| Maximum final training epochs | 100 |
| Early stopping | Enabled |
| Batch size | Optimised |
| Learning rate | Optimised |

The exact number of neurons, dropout rate, learning rate and batch size are determined through hyperparameter optimisation in the AIS and PSO implementations.

---

## Artificial Immune System (AIS)

Artificial Immune System is a bio-inspired computational optimisation technique based on principles of the biological immune system.

The project implements the Clonal Selection Algorithm to identify suitable machine learning hyperparameters.

### AIS Operations

1. Generate an initial antibody population.
2. Evaluate antibody affinity.
3. Select high-affinity antibodies.
4. Clone selected antibodies.
5. Apply hypermutation.
6. Evaluate mutated antibodies.
7. Preserve high-performing solutions.
8. Introduce new antibodies.
9. Repeat until the stopping condition is reached.
10. Train final models using the selected hyperparameters.

### AIS Architecture

```mermaid
flowchart TD
    A[Initial Antibody Population] --> B[Affinity Evaluation]
    B --> C[Select Best Antibodies]
    C --> D[Cloning]
    D --> E[Hypermutation]
    E --> F[Evaluate New Antibodies]
    F --> G[Immune Memory]
    G --> H{Maximum Generations Reached?}
    H -->|No| I[Receptor Editing]
    I --> B
    H -->|Yes| J[Optimised Hyperparameters]
    J --> K[Final Model Training]
```

### AIS Fitness Function

The objective is to minimise validation RMSE.

$$
Fitness = RMSE
$$

### Antibody Affinity

$$
Affinity = \frac{1}{1 + RMSE}
$$

A lower RMSE produces a higher antibody affinity.

### AIS Configuration

| Parameter | Value |
|-----------|-------|
| Population size | 6 |
| Generations | 4 |
| Selected antibodies | 3 |
| Base clones per antibody | 2 |
| Mutation rate | 0.35 |
| Search samples | Up to 25,000 |
| Objective | Minimise validation RMSE |
| Random seed | 42 |

### AIS Model Performance

![AIS Accuracy Graph](ais_accuracy_graph.png)

### AIS Optimisation Convergence

![AIS Convergence Graph](ais_convergence_graph.png)

### AIS Affinity Improvement

![AIS Affinity Graph](ais_affinity_graph.png)

---

## Particle Swarm Optimisation (PSO)

Particle Swarm Optimisation is a nature-inspired optimisation algorithm based on the collective behaviour of bird flocks and fish schools.

Each particle represents a candidate set of model hyperparameters.

Particles explore the search space by updating their positions according to personal experience and the best solution identified by the swarm.

### PSO Operations

1. Initialise particle positions.
2. Initialise particle velocities.
3. Decode particle positions into model hyperparameters.
4. Evaluate validation RMSE.
5. Update personal best positions.
6. Update the global best position.
7. Update particle velocities.
8. Update particle positions.
9. Repeat until the maximum iteration count.
10. Train final models using optimised hyperparameters.

### PSO Architecture

```mermaid
flowchart TD
    A[Initial Particle Swarm] --> B[Decode Hyperparameters]
    B --> C[Fitness Evaluation]
    C --> D[Update Personal Best]
    D --> E[Update Global Best]
    E --> F[Update Particle Velocity]
    F --> G[Update Particle Position]
    G --> H{Maximum Iterations Reached?}
    H -->|No| B
    H -->|Yes| I[Best Hyperparameters]
    I --> J[Final Model Training]
```

### Velocity Update Equation

$$
v_i^{t+1} =
wv_i^t +
c_1r_1(p_i-x_i^t) +
c_2r_2(g-x_i^t)
$$

### Position Update Equation

$$
x_i^{t+1} = x_i^t + v_i^{t+1}
$$

Where:

- w represents the inertia weight.
- c1 represents the cognitive coefficient.
- c2 represents the social coefficient.
- r1 and r2 represent random coefficients.
- pi represents the personal best position.
- g represents the global best position.
- vi represents particle velocity.
- xi represents particle position.

### PSO Configuration

| Parameter | Value |
|-----------|-------|
| Number of particles | 6 |
| Number of iterations | 6 |
| Maximum inertia | 0.9 |
| Minimum inertia | 0.4 |
| Cognitive coefficient | 1.5 |
| Social coefficient | 1.5 |
| Maximum velocity | 0.25 |
| Search samples | Up to 25,000 |
| Objective | Minimise validation RMSE |
| Random seed | 42 |

### PSO Model Performance

![PSO Accuracy Graph](pso_accuracy_graph.png)

### PSO Convergence Analysis

![PSO Convergence Graph](pso_convergence_graph.png)

### PSO Fitness Improvement

![PSO Fitness Graph](pso_fitness_graph.png)

### PSO Inertia Weight Analysis

![PSO Inertia Graph](pso_inertia_graph.png)

---

## Hyperparameter Optimisation

AIS and PSO optimise model-specific hyperparameters.

| Model | Optimised Parameters |
|-------|----------------------|
| Decision Tree | Maximum depth, minimum samples split, minimum samples leaf |
| Random Forest | Number of estimators, maximum depth, maximum features, minimum samples |
| Extra Trees | Number of estimators, maximum depth, maximum features, minimum samples |
| Gradient Boosting | Number of estimators, learning rate, maximum depth, subsample |
| XGBoost | Number of estimators, maximum depth, learning rate, subsample, regularisation |
| ANN | Hidden layer units, dropout, learning rate, batch size |

Linear Regression remains an unoptimised reference model.

---

## Performance Evaluation Metrics

Since the project implements a regression task, the following evaluation metrics are used.

### R² Score

The coefficient of determination measures how well a model explains the variability of the target variable.

$$
R^2 =
1 -
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

Higher values generally indicate better predictive performance.

R² can also be negative when a model performs worse than the mean-value baseline.

### Mean Absolute Error (MAE)

$$
MAE =
\frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE represents the average absolute prediction error in minutes.

### Mean Squared Error (MSE)

$$
MSE =
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

MSE penalises larger prediction errors.

### Root Mean Squared Error (RMSE)

$$
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

RMSE represents the magnitude of prediction errors in minutes.

### Evaluation Criteria

| Metric | Preferred Value |
|--------|-----------------|
| R² Score | Higher |
| R² Percentage | Higher |
| MAE | Lower |
| MSE | Lower |
| RMSE | Lower |

R² Percentage is calculated as R² multiplied by 100. It is not classification accuracy.

---

## Results and Visualisations

### 1. Standard Model Performance

![Accuracy Graph](accuracy_graph.png)

This graph compares the R² scores of the standard machine learning and deep learning models.

### 2. Feature Correlation Heatmap

![Correlation Heatmap](heatmap.png)

The heatmap illustrates relationships between numerical railway route features and scheduled journey duration.

### 3. Model Comparison

![Model Comparison](comparison_graph.png)

The comparison graph evaluates the relative prediction errors of the implemented models.

### 4. Detailed Evaluation Results

![Results Graph](results_graph.png)

This graph provides a visual representation of model evaluation metrics.

### 5. Actual vs Predicted Journey Duration

![Predictions Graph](predictions_graph.png)

This visualisation compares timetable-derived journey durations against model predictions.

### 6. AIS Feature Correlation

![AIS Heatmap](ais_heatmap.png)

### 7. AIS Model Comparison

![AIS Comparison](ais_comparison_graph.png)

### 8. AIS Evaluation Results

![AIS Results](ais_results_graph.png)

### 9. AIS Journey Duration Predictions

![AIS Predictions](ais_predictions_graph.png)

### 10. AIS Neural Network Training

![AIS Training](ais_training_graph.png)

### 11. AIS Residual Analysis

![AIS Residual Analysis](ais_residual_graph.png)

### 12. AIS Feature Importance

![AIS Feature Importance](ais_feature_importance.png)

### 13. PSO Feature Correlation

![PSO Heatmap](pso_heatmap.png)

### 14. PSO Model Comparison

![PSO Comparison](pso_comparison_graph.png)

### 15. PSO Evaluation Results

![PSO Results](pso_results_graph.png)

### 16. PSO Journey Duration Predictions

![PSO Predictions](pso_predictions_graph.png)

### 17. PSO Neural Network Training

![PSO Training](pso_training_graph.png)

### 18. PSO Residual Analysis

![PSO Residual Analysis](pso_residual_graph.png)

### 19. PSO Feature Importance

![PSO Feature Importance](pso_feature_importance.png)

### 20. Distance and Journey Duration Analysis

![Distance Duration Graph](pso_distance_duration_graph.png)

---

## Standard ML vs AIS vs PSO

| Characteristic | Standard ML | AIS | PSO |
|----------------|-------------|-----|-----|
| Hyperparameter selection | Predefined | Adaptive | Adaptive |
| Population-based search | No | Yes | Yes |
| Search strategy | Fixed configuration | Clonal selection | Swarm intelligence |
| Biological inspiration | None | Immune system | Collective behaviour |
| Memory mechanism | None | Immune memory | Personal and global best |
| Mutation mechanism | No | Yes | No |
| Velocity updates | No | No | Yes |
| Convergence analysis | Not applicable | Yes | Yes |
| Computational cost | Generally lower | Higher | Higher |
| Output prefix | None | ais_ | pso_ |

### Optional Overall Performance Comparison

![Overall Comparison](pso_baseline_comparison_graph.png)

![Overall R2 Comparison](pso_overall_accuracy_comparison.png)

These comparison graphs are generated when compatible previous experimental results are available.

Meaningful comparisons require identical test records, consistent target definitions and comparable experimental conditions.

---

## Model Results

The evaluation results are stored in the following CSV files:

- [Standard ML Results](results.csv)
- [AIS Results](ais_results.csv)
- [PSO Results](pso_results.csv)

Each result file contains regression evaluation metrics for the implemented models.

The best optimised model is selected using validation RMSE rather than test performance.

Actual numerical results depend on the completed training experiments.

---

## Prediction Results

The prediction files contain timetable-derived journey durations and predicted journey durations.

- [Standard Predictions](predictions.csv)
- [AIS Predictions](ais_predictions.csv)
- [PSO Predictions](pso_predictions.csv)

### Prediction Attributes

| Attribute | Description |
|-----------|-------------|
| Sample_ID | Unique prediction record |
| Train No | Train identification number |
| Train Name | Railway service name |
| Station Code | Current station code |
| Station Name | Current railway station |
| Source Station Name | Originating railway station |
| Destination Station Name | Final destination |
| Distance | Cumulative distance travelled |
| SEQ | Station sequence number |
| Actual_Duration_Minutes | Timetable-derived journey duration |
| Predicted_Duration_Minutes | Estimated journey duration |
| Actual_Duration_Hours | Scheduled duration in hours |
| Predicted_Duration_Hours | Predicted duration in hours |
| Prediction_Error_Minutes | Difference between actual and predicted values |
| Absolute_Error_Minutes | Absolute prediction error |
| Percentage_Error | Relative prediction error |
| Selected_Model | Model used for prediction |
| Optimisation | Optimisation approach |

The AIS and PSO prediction files also include individual predictions from all evaluated models.

---

## Project Directory Structure

```text
Railway Route Intelligence and Travel Time Prediction System/
│
├── Train_details_22122017.csv
├── README.md
│
├── railway_model.h5
├── railway_model.pkl
├── config.yaml
├── config.json
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── results.csv
├── results_graph.png
├── predictions.csv
├── predictions_graph.png
│
├── ais_railway_model.h5
├── ais_railway_model.pkl
├── ais_all_models.pkl
├── ais_config.yaml
├── ais_config.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_results.csv
├── ais_results_graph.png
├── ais_predictions.csv
├── ais_predictions_graph.png
├── ais_validation_results.csv
├── ais_convergence.csv
├── ais_convergence_graph.png
├── ais_affinity_graph.png
├── ais_optimisation_results.csv
├── ais_training_graph.png
├── ais_training_history.csv
├── ais_residual_graph.png
├── ais_prediction_scatter.png
├── ais_feature_importance.png
├── ais_feature_importance.csv
├── ais_distance_duration_graph.png
├── ais_baseline_comparison.csv
├── ais_baseline_comparison_graph.png
│
├── pso_railway_model.h5
├── pso_railway_model.pkl
├── pso_all_models.pkl
├── pso_config.yaml
├── pso_config.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_results.csv
├── pso_results_graph.png
├── pso_predictions.csv
├── pso_predictions_graph.png
├── pso_validation_results.csv
├── pso_convergence.csv
├── pso_convergence_graph.png
├── pso_fitness_graph.png
├── pso_inertia_graph.png
├── pso_optimisation_results.csv
├── pso_training_graph.png
├── pso_training_history.csv
├── pso_residual_graph.png
├── pso_prediction_scatter.png
├── pso_feature_importance.png
├── pso_feature_importance.csv
├── pso_distance_duration_graph.png
├── pso_baseline_comparison.csv
├── pso_baseline_comparison_graph.png
└── pso_overall_accuracy_comparison.png
```

Baseline comparison files are optional and depend on the availability and compatibility of previous results.

---

## Model Storage Formats

### H5 Model

The H5 file stores the trained Artificial Neural Network.

```text
railway_model.h5
ais_railway_model.h5
pso_railway_model.h5
```

### PKL Model

The PKL file stores the selected machine learning model.

The AIS and PSO PKL files contain a preprocessing pipeline and the selected regression model.

```text
railway_model.pkl
ais_railway_model.pkl
pso_railway_model.pkl
```

### JSON Configuration

JSON files contain model metadata, feature information, evaluation results and optimisation parameters.

```text
config.json
ais_config.json
pso_config.json
```

### YAML Configuration

YAML files provide human-readable model configuration information.

```text
config.yaml
ais_config.yaml
pso_config.yaml
```

---

## Installation

### Step 1: Install Python

Install a Python version compatible with TensorFlow and the required machine learning libraries.

Python 3.11 is a suitable starting environment.

### Step 2: Install Dependencies

```bash
pip install pandas numpy scikit-learn tensorflow xgboost matplotlib seaborn joblib pyyaml h5py
```

### Step 3: Install Jupyter Notebook

```bash
pip install notebook
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Configure Dataset Path

```python
BASE_DIR = r"C:\Users\sagni\Downloads\Railway Route Intelligence and Travel Time Prediction System"

DATA_PATH = BASE_DIR + r"\Train_details_22122017.csv"
```

Update the path according to the location of the project on your system.

### Step 6: Execute Standard Machine Learning Code

Run the standard machine learning implementation to generate the original trained models, evaluation metrics and visualisations.

### Step 7: Execute AIS Implementation

Run the standalone Artificial Immune System implementation.

All generated files use the ais_ prefix.

### Step 8: Execute PSO Implementation

Run the standalone Particle Swarm Optimisation implementation.

All generated files use the pso_ prefix.

---

## Loading a Saved Machine Learning Model

```python
import joblib
import pandas as pd
import numpy as np

model = joblib.load("pso_railway_model.pkl")

sample = pd.DataFrame([{
    "SEQ": 5,
    "Distance": 150,
    "Segment_Distance": 35,
    "Total_Route_Distance": 500,
    "Total_Stations": 15,
    "Remaining_Distance": 350,
    "Route_Progress": 0.30,
    "Source_Departure_Minutes": 480,
    "Departure_Hour": 8,
    "Station Code": "NDLS",
    "Source Station": "GZB",
    "Destination Station": "CNB"
}])

prediction = np.maximum(model.predict(sample), 0)

print("Predicted Journey Duration:")
print(round(float(prediction[0]), 2), "minutes")
```

The input above is illustrative. Use valid and internally consistent railway route information for meaningful predictions.

---

## Loading an AIS Model

```python
import joblib

ais_model = joblib.load("ais_railway_model.pkl")

prediction = ais_model.predict(sample)

print("AIS Prediction:", max(float(prediction[0]), 0))
```

---

## Loading a PSO Neural Network

```python
import joblib
import tensorflow as tf

pipeline = joblib.load("pso_railway_model.pkl")

preprocessor = pipeline.named_steps["preprocessor"]

processed_sample = preprocessor.transform(sample)

processed_sample = processed_sample.astype("float32")

ann_model = tf.keras.models.load_model(
    "pso_railway_model.h5",
    compile=False
)

prediction = ann_model.predict(
    processed_sample,
    verbose=0
)

print(
    "PSO ANN Prediction:",
    float(prediction[0][0]),
    "minutes"
)
```

The neural network must receive input transformed using the corresponding fitted preprocessor.

Only load PKL and H5 files from trusted sources.

---

## Applications

### Railway Schedule Analysis

Analyse scheduled railway journey durations and station-wise travel patterns.

### Transportation Planning

Support exploratory analysis of railway routes and travel distances.

### Passenger Information Systems

Provide model-based estimates of scheduled journey durations.

### Railway Route Intelligence

Identify relationships between route characteristics and journey duration.

### Station Performance Analysis

Investigate scheduled station halt durations and route progression.

### Transportation Research

Support research in artificial intelligence, transportation analytics and predictive modelling.

### Decision Support Systems

Provide analytical insights that may assist transportation planning when combined with relevant operational information.

### Smart Transportation Systems

Serve as a foundation for future intelligent railway applications.

---

## Key Features

- Automated railway dataset preprocessing.
- Railway route reconstruction.
- Station-wise feature engineering.
- Overnight journey handling.
- Group-based data splitting.
- Multiple machine learning regression models.
- Artificial Neural Network implementation.
- Artificial Immune System optimisation.
- Particle Swarm Optimisation.
- Automated hyperparameter selection.
- Independent test evaluation.
- Model performance comparison.
- Prediction error analysis.
- Feature importance analysis.
- Optimisation convergence visualisation.
- Automated CSV report generation.
- H5 and PKL model storage.
- JSON and YAML configuration generation.
- Reproducible experimental configuration.
- Separate output files for each optimisation approach.

---

## Advantages

- Supports automated railway timetable analysis.
- Captures nonlinear relationships between railway route features.
- Enables comparative evaluation of multiple regression models.
- Reduces manual hyperparameter selection.
- Supports nature-inspired optimisation experiments.
- Preserves separate standard, AIS and PSO results.
- Generates reusable trained models.
- Provides interpretable analytical visualisations.
- Supports reproducible machine learning research.
- Provides a foundation for more advanced transportation prediction systems.

---

## Research Contribution

This project investigates the integration of traditional machine learning, deep learning and nature-inspired optimisation for railway scheduled journey duration prediction.

The primary contributions include:

1. Railway-specific feature engineering.
2. Reconstruction of overnight railway journeys.
3. Group-based evaluation to reduce train-level data leakage.
4. Comparative evaluation of multiple regression algorithms.
5. AIS-based hyperparameter optimisation.
6. PSO-based hyperparameter optimisation.
7. Automated convergence and prediction error analysis.
8. Reusable model serialisation.
9. Structured experimental result generation.

The project provides an experimental framework for investigating whether bio-inspired and swarm intelligence optimisation techniques improve railway journey duration prediction.

Performance improvements must be established using the generated experimental results.

---

## Limitations

- The dataset represents historical railway timetable information.
- The system predicts scheduled journey duration rather than real-time arrival time.
- Actual train delays are not available in the supplied dataset.
- Weather conditions are not included.
- Railway traffic congestion is not included.
- Track maintenance information is unavailable.
- Real-time operational disruptions are not considered.
- Midnight rollover is inferred from station time sequences.
- Timetable inconsistencies may affect reconstructed journey durations.
- Some incomplete or inconsistent railway routes may be excluded.
- AIS and PSO require additional computational resources.
- Optimisation does not guarantee improved test performance.
- Historical timetable patterns may not represent current railway operations.

---

## Future Enhancements

- Real-time railway tracking integration.
- Live railway delay prediction.
- Weather-aware travel time forecasting.
- Railway traffic congestion prediction.
- Graph Neural Networks for railway connectivity analysis.
- Dijkstra-based shortest route recommendations.
- A* search-based railway route planning.
- LSTM-based temporal prediction.
- Transformer-based railway forecasting.
- Hybrid AIS-PSO optimisation.
- Genetic Algorithm-based hyperparameter optimisation.
- Multi-objective railway route optimisation.
- Passenger demand forecasting.
- Railway energy consumption prediction.
- Explainable AI using SHAP and LIME.
- Interactive Streamlit dashboard.
- Flask or FastAPI-based prediction service.
- Cloud-based model deployment.
- Mobile railway prediction application.
- Integration with live transportation information systems.

---

## Proposed Research Title

A Comparative Artificial Immune System and Particle Swarm Optimisation Framework for Railway Route Intelligence and Scheduled Travel Time Prediction Using Machine Learning

---

## Research Keywords

Artificial Intelligence, Machine Learning, Deep Learning,
Railway Route Intelligence, Travel Time Prediction,
Railway Analytics, Transportation Analytics,
Artificial Immune System, Particle Swarm Optimisation,
Clonal Selection Algorithm, Random Forest, XGBoost,
Artificial Neural Network, Hyperparameter Optimisation,
Predictive Analytics, Intelligent Transportation Systems,
Regression Analysis, Swarm Intelligence.

---

## Reproducibility

The AIS and PSO implementations use a fixed random seed of 42.

For reproducible experiments:

- Use the same dataset.
- Use identical preprocessing procedures.
- Use identical training, validation and testing records.
- Maintain consistent feature definitions.
- Record all hyperparameter configurations.
- Record library versions.
- Compare models using identical evaluation metrics.
- Avoid selecting hyperparameters using test data.

Minor numerical differences may occur across hardware platforms, library versions and deep learning execution environments.

---

## Conclusion

The AI-Based Railway Route Intelligence and Travel Time Prediction System demonstrates the application of machine learning, deep learning and nature-inspired optimisation techniques to railway timetable analysis.

The system processes historical railway information, generates route-specific features, trains regression models and predicts scheduled journey durations.

Artificial Immune System and Particle Swarm Optimisation provide alternative approaches to automated hyperparameter selection.

Through performance evaluation, convergence analysis, feature importance analysis and prediction visualisation, the project establishes a structured framework for comparing standard and optimised machine learning models.

The proposed system can serve as a foundation for future railway analytics, transportation intelligence and real-time journey prediction research.

---

## Author

**Sagnik Patra**

Assistant Professor

Department of Computer Science and Engineering

KIET Group of Institutions

Ghaziabad, Uttar Pradesh, India

---

## Acknowledgements

This project acknowledges the contributions of the open-source machine learning and scientific computing communities, including Python, Scikit-learn, TensorFlow, Keras, XGBoost, Pandas, NumPy, Matplotlib and Seaborn.

The railway timetable dataset provides the foundation for the analytical and predictive experiments conducted in this project.

---

## License

A software licence has not yet been specified.

Add an appropriate LICENSE file before distributing or publishing the project under an open-source licence.

The original dataset remains subject to its applicable usage and distribution terms.

---

## Disclaimer

This project is intended for educational, academic and research purposes.

The generated predictions represent estimates of scheduled journey duration based on historical timetable data. They should not be treated as official railway schedules, real-time train arrival predictions or operational railway instructions.

---

## Project Status

- Machine Learning Implementation
- Deep Learning Implementation
- Artificial Immune System Optimisation
- Particle Swarm Optimisation
- Model Evaluation
- Data Visualisation
- Prediction Report Generation
- Model Serialisation
- Configuration Management
- Research Documentation

---

### Artificial Intelligence for Intelligent Transportation Systems

**Machine Learning | Deep Learning | AIS | PSO | Railway Analytics**

If you find this project useful, consider giving the repository a star.
