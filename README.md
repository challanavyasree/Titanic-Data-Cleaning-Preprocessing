# Titanic Dataset – Data Cleaning & Preprocessing

**Internship:** Elevate Labs – AI & ML Internship  
**Task:** Task 1 – Data Cleaning & Preprocessing  
**Dataset:** Titanic Dataset (891 rows, 12 columns)

## Objective
Clean and prepare the Titanic passenger dataset for a basic machine-learning workflow using Python, Pandas, NumPy, Matplotlib, Seaborn and scikit-learn.

## Project structure
```text
Titanic-Data-Cleaning-Preprocessing/
├── Titanic-Dataset.csv
├── data_preprocessing.py
├── README.md
├── requirements.txt
└── outputs/
    ├── titanic_cleaned.csv
    ├── preprocessing_summary.txt
    └── visualizations/
        ├── missing_values_before.png
        ├── fare_boxplot_before.png
        └── fare_boxplot_after.png
```

## Steps performed
1. **Load and explore:** Read the CSV and inspect the first rows, shape, data types, summary statistics and missing-value counts.
2. **Handle missing values:** Fill `Age` with its median and `Embarked` with its mode. Drop `Cabin` because it has a large number of missing values.
3. **Remove unused text/identifier columns:** Drop `PassengerId`, `Name` and `Ticket` for this basic model-ready dataset.
4. **Encode categories:** Map `Sex` (`male=0`, `female=1`) and one-hot encode `Embarked`.
5. **Detect and remove outliers:** Use a boxplot to inspect `Fare`, calculate IQR bounds, and remove rows outside those bounds. The before/after boxplots are saved in `outputs/visualizations/`.
6. **Scale features:** Apply Min-Max scaling to the input features. Keep `Survived` unchanged because it is the target label.

## Initial dataset observations
- 891 rows and 12 columns.
- `Age`: 177 missing values.
- `Cabin`: 687 missing values.
- `Embarked`: 2 missing values.
- Other columns have no missing values in the supplied CSV.

## How to run
1. Install Python 3.
2. Open a terminal in this project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run:
   ```bash
   python data_preprocessing.py
   ```

The script creates the cleaned CSV, preprocessing summary and plots inside `outputs/`.

## Important note
The IQR rule removes high/low `Fare` records identified as outliers. Some extreme fares may be genuine passenger fares, so outlier removal is a preprocessing choice and should be reconsidered for a real predictive model. For a production ML evaluation, split the data first and fit imputation/scaling steps only on the training set to avoid data leakage.

## Tools used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
