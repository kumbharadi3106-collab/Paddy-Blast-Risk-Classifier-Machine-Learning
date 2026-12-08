# Paddy Blast Risk Classifier

## Project Objective
An end-to-end Machine Learning classification system (Case Study No. 138) that predicts the risk of Paddy Blast disease in rice crops (`Low`, `Medium`, `High`) based on weekly weather conditions and rice variety, and provides farm advisory guidance through a Streamlit web application.

## Technologies Used
- Python
- NumPy & Pandas
- Matplotlib & Seaborn
- Scikit-Learn (`RandomForestClassifier`, `Pipeline`, `ColumnTransformer`, `OneHotEncoder`)
- Joblib
- Streamlit

## Dataset Description
The project uses a synthetic dataset (`dataset.csv`) of 700 field-week records generated with a fixed random seed (`42`). Each record includes:
- `Humidity` (%)
- `Leaf_Wetness_Hours` (hours/day)
- `Temperature` (°C)
- `Rainfall_Days` (days/week)
- `Variety` (`Basmati-370`, `Swarna`, `IR-64`, `Sahbhagi Dhan`)
- `Risk_Level` (`Low`, `Medium`, `High`)

> Note: The dataset is simulated using illustrative agricultural assumptions for educational purposes.

## Machine Learning Algorithm
- **Algorithm:** `RandomForestClassifier` (Scikit-Learn)
- **Preprocessing:** `OneHotEncoder` for `Variety` inside a Scikit-Learn `Pipeline`
- **Split:** 80% training, 20% testing (`random_state=42`, stratified)

## How to Run the Jupyter Notebook
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `model_training.ipynb` in Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook model_training.ipynb
   ```
   Running all cells generates `dataset.csv`, performs EDA, trains and evaluates the Random Forest model, saves `model.pkl`, and runs the 8-profile test table.

## How to Launch the Streamlit Application
Run the following command inside the `Paddy_Blast_Classifier` directory:
```bash
streamlit run app.py
```
