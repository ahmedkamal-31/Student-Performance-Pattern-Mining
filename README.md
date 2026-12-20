# Student Performance Pattern Mining

## Project structure
- `app.py`: dataset-independent Streamlit application.
- `Student_Performance_Mining.ipynb`: guided notebook using the selected student dataset.
- `requirements.txt`: Python dependencies.
- `dataset/`: place the selected CSV file here.

## Install
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Run Streamlit
```bash
streamlit run app.py
```

## Open the notebook
```bash
jupyter notebook Student_Performance_Mining.ipynb
```

## Important notes
1. The Streamlit application does not assume fixed column names. It detects column types and asks the user to choose columns for Association Mining and the ML target.
2. Generic automatic correction of every wrong value is impossible without knowing the meaning and valid range of each column. The Cleaning page therefore lets the user define valid numeric limits and choose whether to mark invalid values as missing, clip them, or remove affected rows.
3. Clipping or dividing values is only justified when the selected limits or unit conversion are supported by the dataset documentation or domain knowledge.
4. For ML, preprocessing is inside a scikit-learn Pipeline and is fitted on training data only to reduce data leakage.
5. The new-data prediction test requires the uploaded test file to contain the same feature columns used during training.
6. Association rules describe co-occurrence, not causation.
7. The selected Hugging Face dataset has 40,000 rows and 7 columns. Its dataset card/README provides limited provenance detail, so do not claim it is verified real-world institutional student records unless you independently establish that.
