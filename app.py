# ============================================================
# Student Performance Pattern Mining - Streamlit Application
# This application accepts different CSV and Excel datasets.
# It does not depend on fixed column names.
# ============================================================

import io
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, BaggingClassifier, AdaBoostClassifier, VotingClassifier)

st.set_page_config(page_title="Student Performance Mining", layout="wide")
st.title("Student Performance Pattern Mining")
st.caption("A dataset-independent application for data exploration, cleaning, mining and machine learning.")

# ----------------------- Helper functions -----------------------

def load_dataset(uploaded_file):
    """Read CSV or Excel files and return a Pandas DataFrame."""
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        # sep=None asks Pandas to detect common delimiters.
        return pd.read_csv(uploaded_file, sep=None, engine="python")
    if file_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    raise ValueError("Unsupported file format. Upload CSV or Excel.")


def detect_column_types(data):
    """Classify columns using data types and simple, explainable heuristics."""
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = data.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    datetime_cols = []

    # Try parsing text columns as dates only when most non-empty values parse.
    for col in categorical_cols.copy():
        sample = data[col].dropna()
        if len(sample) > 0:
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() >= 0.80:
                datetime_cols.append(col)
                categorical_cols.remove(col)

    # A numeric column with very few unique values may represent categories.
    for col in numeric_cols.copy():
        non_null = data[col].dropna()
        if len(non_null) and non_null.nunique() <= 10:
            numeric_cols.remove(col)
            categorical_cols.append(col)

    return numeric_cols, categorical_cols, datetime_cols


def clean_text_values(data):
    """Remove leading/trailing spaces from text cells without changing their meaning."""
    result = data.copy()
    for col in result.select_dtypes(include=["object"]).columns:
        result[col] = result[col].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        result[col] = result[col].replace("", np.nan)
    return result


def bin_numeric_series(series):
    """Convert numeric values into up to three quantile groups safely.

    The labels are created only after qcut determines how many distinct
    intervals are possible, avoiding a labels/bins length mismatch.
    Missing values remain missing and are omitted from transactions later.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    unique_count = numeric.nunique(dropna=True)
    result = pd.Series(index=series.index, dtype="object")

    if unique_count == 0:
        return result
    if unique_count == 1:
        result.loc[numeric.notna()] = "Single value"
        return result

    # qcut may drop duplicate boundaries when many values are tied.
    binned = pd.qcut(
        numeric,
        q=min(3, unique_count),
        duplicates="drop"
    )
    interval_count = len(binned.cat.categories)

    if interval_count == 1:
        labels = ["Single group"]
    elif interval_count == 2:
        labels = ["Low", "High"]
    else:
        labels = ["Low", "Medium", "High"]

    result.loc[numeric.notna()] = binned.cat.rename_categories(labels).astype(str).loc[numeric.notna()]
    return result


def make_download_csv(data):
    """Convert a DataFrame to downloadable UTF-8 CSV bytes."""
    return data.to_csv(index=False).encode("utf-8-sig")


def make_download_png(figure):
    """Convert a Matplotlib figure to downloadable PNG bytes."""
    image_buffer = io.BytesIO()
    figure.savefig(image_buffer, format="png", bbox_inches="tight")
    image_buffer.seek(0)
    return image_buffer.getvalue()


def build_preprocessor(X):
    """Create preprocessing steps based on the selected feature types."""
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers)


def is_classification_target(y):
    """Use classification for text/boolean targets or numeric targets with few classes."""
    if (
        pd.api.types.is_object_dtype(y)
        or pd.api.types.is_bool_dtype(y)
        or isinstance(y.dtype, pd.CategoricalDtype)
    ):
        return True
    return y.nunique(dropna=True) <= 15


# ----------------------- File upload -----------------------

uploaded_file = st.sidebar.file_uploader(
    "Upload a dataset",
    type=["csv", "xlsx", "xls"],
    help="The application uses the uploaded column names dynamically."
)

if uploaded_file is None:
    st.info("Upload a CSV or Excel file from the left sidebar to start.")
    st.stop()

try:
    original_df = load_dataset(uploaded_file)
except Exception as error:
    st.error(f"Could not read this file: {error}")
    st.stop()

if original_df.empty:
    st.error("The uploaded dataset has no rows.")
    st.stop()

# Keep a working copy so the original uploaded data is not modified.
# Reset stored results when the user uploads a different file.
current_upload_id = (uploaded_file.name, uploaded_file.size)
if st.session_state.get("current_upload_id") != current_upload_id:
    for key in ["cleaned_df", "trained_model", "model_features", "model_target",
                "model_type", "model_results"]:
        st.session_state.pop(key, None)
    st.session_state["current_upload_id"] = current_upload_id

# Use the cleaned version in later sections when the user has created one.
base_df = st.session_state.get("cleaned_df", original_df)
df = clean_text_values(base_df.copy())
df = df.replace([np.inf, -np.inf], np.nan)

# ----------------------- Navigation -----------------------

page = st.sidebar.radio(
    "Application sections",
    [
        "Dashboard & Explorer",
        "Data Cleaning",
        "EDA & Visualization",
        "Data Preprocessing",
        "Association Mining",
        "Machine Learning",
        "Predict & Load Model",
        "Export"
    ]
)

# ----------------------- 1. Dashboard & Exploration -----------------------

if page == "Dashboard & Explorer":
    st.header("1. Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.subheader("First records")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Last records")
    st.dataframe(df.tail(10), use_container_width=True)

    st.subheader("Column information")
    info = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(df[col].dtype) for col in df.columns],
        "Missing values": [int(df[col].isna().sum()) for col in df.columns],
        "Unique values": [int(df[col].nunique(dropna=True)) for col in df.columns]
    })
    st.dataframe(info, use_container_width=True)

    numeric_cols, categorical_cols, datetime_cols = detect_column_types(df)
    st.write("**Numerical columns:**", numeric_cols)
    st.write("**Categorical columns:**", categorical_cols)
    st.write("**Possible date columns:**", datetime_cols)

    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

# ----------------------- 2. Data Cleaning -----------------------

elif page == "Data Cleaning":
    st.header("2. Data Cleaning")
    st.write("Cleaning operations are applied to a working copy. The uploaded original remains unchanged.")

    st.subheader("Data quality report")
    quality = pd.DataFrame({
        "Missing": df.isna().sum(),
        "Missing %": (df.isna().mean() * 100).round(2),
        "Unique values": df.nunique(dropna=True)
    })
    st.dataframe(quality, use_container_width=True)

    remove_duplicates = st.checkbox("Remove duplicate rows", value=True)
    trim_text = st.checkbox("Trim spaces in text values", value=True)

    st.subheader("Check and correct invalid numeric ranges")
    # Use the actual numeric dtypes here; low-cardinality numeric columns
    # (for example, ratings from 1 to 5) may still need range validation.
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if numeric_cols:
        selected_col = st.selectbox("Choose a numerical column", numeric_cols)
        col_values = pd.to_numeric(df[selected_col], errors="coerce")
        default_min = float(col_values.min()) if col_values.notna().any() else 0.0
        default_max = float(col_values.max()) if col_values.notna().any() else 100.0

        lower = st.number_input("Valid minimum", value=default_min)
        upper = st.number_input("Valid maximum", value=max(default_max, lower))
        action = st.selectbox(
            "How should values outside this range be handled?",
            [
                "Set invalid values to missing",
                "Clip values to the selected limits",
                "Remove rows containing invalid values"
            ]
        )
    else:
        selected_col = None
        st.info("No numerical columns were detected.")

    st.subheader("Missing-value handling")
    missing_strategy = st.selectbox(
        "Choose a general strategy",
        [
            "Keep missing values",
            "Fill numerical with median and categorical with mode",
            "Remove rows containing missing values"
        ]
    )

    if st.button("Apply selected cleaning operations", type="primary"):
        cleaned = original_df.copy()

        if trim_text:
            cleaned = clean_text_values(cleaned)

        cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

        if remove_duplicates:
            cleaned = cleaned.drop_duplicates()

        if selected_col is not None:
            numeric_values = pd.to_numeric(cleaned[selected_col], errors="coerce")
            invalid_mask = (numeric_values < lower) | (numeric_values > upper)

            if action == "Set invalid values to missing":
                cleaned.loc[invalid_mask, selected_col] = np.nan
            elif action == "Clip values to the selected limits":
                # Clipping is appropriate only when the selected limits are justified.
                cleaned[selected_col] = numeric_values.clip(lower=lower, upper=upper)
            else:
                cleaned = cleaned.loc[~invalid_mask].copy()

        if missing_strategy == "Remove rows containing missing values":
            cleaned = cleaned.dropna()
        elif missing_strategy == "Fill numerical with median and categorical with mode":
            for col in cleaned.columns:
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    if cleaned[col].notna().any():
                        cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                else:
                    modes = cleaned[col].mode(dropna=True)
                    if not modes.empty:
                        cleaned[col] = cleaned[col].fillna(modes.iloc[0])

        st.session_state["cleaned_df"] = cleaned
        st.success("Cleaning operations completed.")

    if "cleaned_df" in st.session_state:
        cleaned = st.session_state["cleaned_df"]
        st.subheader("Cleaned dataset preview")
        st.dataframe(cleaned.head(20), use_container_width=True)
        st.write(f"Rows after cleaning: {len(cleaned):,}")
        st.download_button(
            "Download cleaned CSV",
            make_download_csv(cleaned),
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

# ----------------------- 3. EDA & Visualization -----------------------

elif page == "EDA & Visualization":
    st.header("3. Exploratory Data Analysis")
    numeric_cols, categorical_cols, datetime_cols = detect_column_types(df)

    st.subheader("Numerical analysis")
    if numeric_cols:
        selected_num = st.selectbox("Select a numerical column", numeric_cols)
        st.write(df[selected_num].describe())
        fig, ax = plt.subplots()
        df[selected_num].dropna().hist(bins=20, ax=ax)
        ax.set_title(f"Distribution of {selected_num}")
        ax.set_xlabel(selected_num)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        st.download_button(
            "Download histogram", make_download_png(fig),
            file_name="histogram.png", mime="image/png"
        )
        plt.close(fig)

        fig, ax = plt.subplots()
        df.boxplot(column=selected_num, ax=ax)
        ax.set_title(f"Boxplot of {selected_num}")
        st.pyplot(fig)
        st.download_button(
            "Download boxplot", make_download_png(fig),
            file_name="boxplot.png", mime="image/png"
        )
        plt.close(fig)
    else:
        st.info("No numerical columns are available.")

    st.subheader("Categorical analysis")
    if categorical_cols:
        selected_cat = st.selectbox("Select a categorical column", categorical_cols)
        counts = df[selected_cat].astype("string").fillna("Missing").value_counts().head(20)
        st.bar_chart(counts)
        st.dataframe(counts.rename("Count"))
        categorical_figure, categorical_axis = plt.subplots()
        counts.plot(kind="bar", ax=categorical_axis)
        categorical_axis.set_title(f"Frequency of {selected_cat}")
        categorical_axis.set_xlabel(selected_cat)
        categorical_axis.set_ylabel("Count")
        st.download_button(
            "Download category chart", make_download_png(categorical_figure),
            file_name="category_chart.png", mime="image/png"
        )
        plt.close(categorical_figure)
    else:
        st.info("No categorical columns are available.")

    st.subheader("Relationship between two numerical columns")
    if len(numeric_cols) >= 2:
        x_col = st.selectbox("X-axis", numeric_cols, index=0)
        y_options = [col for col in numeric_cols if col != x_col]
        y_col = st.selectbox("Y-axis", y_options)
        scatter_figure, scatter_axis = plt.subplots()
        scatter_axis.scatter(df[x_col], df[y_col], alpha=0.6)
        scatter_axis.set_xlabel(x_col)
        scatter_axis.set_ylabel(y_col)
        scatter_axis.set_title(f"{x_col} vs {y_col}")
        st.pyplot(scatter_figure)
        st.download_button(
            "Download scatter plot", make_download_png(scatter_figure),
            file_name="scatter_plot.png", mime="image/png"
        )
        plt.close(scatter_figure)
        st.write("Correlation:", round(df[x_col].corr(df[y_col]), 3))
    else:
        st.info("At least two numerical columns are needed for a scatter plot.")

    st.subheader("Correlation matrix")
    if len(numeric_cols) >= 2:
        correlation_matrix = df[numeric_cols].corr()
        st.dataframe(correlation_matrix.round(2), use_container_width=True)
        heatmap_figure, heatmap_axis = plt.subplots(figsize=(8, 6))
        heatmap = heatmap_axis.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        heatmap_axis.set_xticks(range(len(numeric_cols)), numeric_cols, rotation=45, ha="right")
        heatmap_axis.set_yticks(range(len(numeric_cols)), numeric_cols)
        heatmap_figure.colorbar(heatmap, ax=heatmap_axis)
        heatmap_axis.set_title("Correlation Heatmap")
        heatmap_figure.tight_layout()
        st.pyplot(heatmap_figure)
        st.download_button(
            "Download correlation heatmap", make_download_png(heatmap_figure),
            file_name="correlation_heatmap.png", mime="image/png"
        )
        plt.close(heatmap_figure)

# ----------------------- 4. Data Preprocessing -----------------------

elif page == "Data Preprocessing":
    st.header("4. Data Preprocessing")
    st.write(
        "Preview common preprocessing operations. These transformations are "
        "applied to a copy and can be downloaded; model training also builds "
        "its own fitted preprocessing pipeline using training data only."
    )

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    st.subheader("Missing-value summary")
    missing_summary = pd.DataFrame({
        "Missing count": df.isna().sum(),
        "Missing percentage": (df.isna().mean() * 100).round(2)
    })
    st.dataframe(missing_summary, use_container_width=True)

    preview = df.copy()
    if numeric_cols:
        st.subheader("Scale numerical features")
        scale_choice = st.selectbox(
            "Scaling method",
            ["No scaling", "StandardScaler", "MinMax scaling"]
        )
        if scale_choice != "No scaling":
            from sklearn.preprocessing import MinMaxScaler
            scaler = StandardScaler() if scale_choice == "StandardScaler" else MinMaxScaler()
            valid_numeric = preview[numeric_cols].copy()
            preview[numeric_cols] = scaler.fit_transform(valid_numeric)

    if categorical_cols:
        st.subheader("Encode categorical features")
        encode_choice = st.selectbox(
            "Categorical encoding preview",
            ["Keep original values", "One-Hot Encoding"]
        )
        if encode_choice == "One-Hot Encoding":
            preview = pd.get_dummies(
                preview, columns=categorical_cols, dummy_na=True, dtype=int
            )

    if st.button("Prepare preprocessing preview", type="primary"):
        for col in preview.columns:
            if pd.api.types.is_numeric_dtype(preview[col]):
                if preview[col].isna().any() and preview[col].notna().any():
                    preview[col] = preview[col].fillna(preview[col].median())
            elif preview[col].isna().any():
                modes = preview[col].mode(dropna=True)
                if not modes.empty:
                    preview[col] = preview[col].fillna(modes.iloc[0])

        st.session_state["preprocessed_preview"] = preview
        st.success("Preprocessing preview created.")

    if "preprocessed_preview" in st.session_state:
        processed = st.session_state["preprocessed_preview"]
        st.subheader("Processed data preview")
        st.dataframe(processed.head(20), use_container_width=True)
        st.download_button(
            "Download preprocessed CSV",
            make_download_csv(processed),
            file_name="preprocessed_dataset.csv",
            mime="text/csv"
        )

# ----------------------- 4. Association Rule Mining -----------------------

elif page == "Association Mining":
    st.header("4. Association Rule Mining")
    st.write("Select columns that describe each record. Numeric columns are converted into Low, Medium and High groups.")

    numeric_cols, categorical_cols, _ = detect_column_types(df)
    possible_cols = numeric_cols + categorical_cols

    if len(possible_cols) < 2:
        st.warning("At least two usable columns are required.")
    else:
        selected_cols = st.multiselect(
            "Select transaction columns",
            possible_cols,
            default=possible_cols[:min(5, len(possible_cols))]
        )
        algorithm = st.selectbox("Algorithm", ["Apriori", "FP-Growth"])
        min_support = st.slider("Minimum support", 0.01, 0.50, 0.05, 0.01)
        min_confidence = st.slider("Minimum confidence", 0.10, 1.00, 0.60, 0.05)

        if st.button("Find association rules", type="primary"):
            if len(selected_cols) < 2:
                st.error("Select at least two columns.")
            else:
                transactions = []
                selected_data = df[selected_cols].copy()

                for col in selected_cols:
                    if col in numeric_cols:
                        # Create up to three quantile groups without assuming
                        # that the dataset can produce exactly three bins.
                        selected_data[col] = bin_numeric_series(selected_data[col])
                    else:
                        selected_data[col] = selected_data[col].astype("string")

                for _, row in selected_data.iterrows():
                    items = []
                    for col in selected_cols:
                        if pd.notna(row[col]):
                            items.append(f"{col}={row[col]}")
                    transactions.append(items)

                # An entirely empty transaction set cannot produce itemsets.
                if not any(transactions):
                    st.warning("No usable values were found in the selected columns.")
                else:
                    from mlxtend.preprocessing import TransactionEncoder
                    encoder = TransactionEncoder()
                    encoded = encoder.fit(transactions).transform(transactions)
                    basket = pd.DataFrame(encoded, columns=encoder.columns_)

                    if algorithm == "Apriori":
                        frequent = apriori(
                            basket, min_support=min_support, use_colnames=True
                        )
                    else:
                        frequent = fpgrowth(
                            basket, min_support=min_support, use_colnames=True
                        )

                    # IMPORTANT: pass ALL frequent itemsets to association_rules.
                    # It needs the support of single-item subsets to calculate
                    # confidence and lift. Do not filter them out beforehand.
                    has_pairs = (
                        not frequent.empty
                        and frequent["itemsets"].apply(len).max() >= 2
                    )

                    if not has_pairs:
                        st.warning(
                            "No frequent combinations with two or more items were found. "
                            "Try lowering minimum support or selecting other columns."
                        )
                    else:
                        rules = association_rules(
                            frequent,
                            metric="confidence",
                            min_threshold=min_confidence
                        )
                        if rules.empty:
                            st.warning("No rules found. Try lowering minimum confidence.")
                        else:
                            # Convert frozensets to readable text only after rule generation.
                            rules["antecedents"] = rules["antecedents"].apply(
                                lambda values: ", ".join(sorted(values))
                            )
                            rules["consequents"] = rules["consequents"].apply(
                                lambda values: ", ".join(sorted(values))
                            )
                            display_cols = [
                                "antecedents", "consequents", "support",
                                "confidence", "lift"
                            ]
                            st.dataframe(
                                rules[display_cols].sort_values(
                                    "lift", ascending=False
                                ),
                                use_container_width=True
                            )
                            st.download_button(
                                "Download association rules",
                                make_download_csv(rules[display_cols]),
                                file_name="association_rules.csv",
                                mime="text/csv"
                            )

# ----------------------- 5. Machine Learning -----------------------

elif page == "Machine Learning":
    st.header("5. Machine Learning")
    st.write("Choose a target column. The application selects classification or regression using a simple target-type rule.")

    all_cols = df.columns.tolist()
    target = st.selectbox("Target column", all_cols)
    feature_options = [col for col in all_cols if col != target]
    default_features = [
        col for col in feature_options
        if not re.search(r"(^id$|_id$|^id_|identifier)", str(col).lower())
    ]
    features = st.multiselect(
        "Feature columns",
        feature_options,
        default=default_features
    )
    test_size = st.slider("Test data percentage", 10, 40, 20, 5) / 100

    if st.button("Train and compare models", type="primary"):
        if not features:
            st.error("Select at least one feature.")
        else:
            model_data = df[features + [target]].dropna(subset=[target]).copy()
            X = model_data[features].copy()
            y = model_data[target]

            # Convert date/time columns to text so OneHotEncoder can process them.
            for col in X.select_dtypes(include=["datetime", "datetimetz"]).columns:
                X[col] = X[col].astype("string")

            if y.nunique() < 2:
                st.error("The target must contain at least two different values.")
            elif pd.api.types.is_datetime64_any_dtype(y):
                st.error(
                    "Date/time columns cannot currently be used directly as the target. "
                    "Choose a categorical or numerical target instead."
                )
            else:
                classification = is_classification_target(y)

                if classification:
                    models = {
                        "Logistic Regression": LogisticRegression(max_iter=1000),
                        "Decision Tree": DecisionTreeClassifier(random_state=42),
                        "Random Forest (Bagging-based Ensemble)": RandomForestClassifier(
                            n_estimators=100, random_state=42
                        ),
                        "Bagging Classifier": BaggingClassifier(
                            n_estimators=50, random_state=42
                        ),
                        "AdaBoost Classifier": AdaBoostClassifier(
                            n_estimators=50, random_state=42
                        )
                    }
                    stratify_values = y if y.value_counts().min() >= 2 else None
                else:
                    models = {
                        "Decision Tree": DecisionTreeRegressor(random_state=42),
                        "Random Forest (Ensemble)": RandomForestRegressor(
                            n_estimators=100, random_state=42
                        )
                    }
                    stratify_values = None

                try:
                    # Show clear progress while the training workflow runs.
                    progress_bar = st.progress(0, text="Preparing training data...")
                    progress_status = st.status(
                        "Training workflow started",
                        expanded=True
                    )

                    progress_status.write("Step 1/3: Splitting data into training and testing sets.")
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42,
                        stratify=stratify_values
                    )
                    progress_bar.progress(10, text="Data split completed.")

                    progress_status.write("Step 2/3: Building preprocessing pipeline.")
                    preprocessor = build_preprocessor(X_train)
                    results = []
                    trained_models = {}
                    total_models = len(models)

                    for model_index, (model_name, estimator) in enumerate(models.items(), start=1):
                        progress_status.write(
                            f"Training model {model_index}/{total_models}: {model_name}"
                        )
                        model_pipeline = Pipeline(steps=[
                            ("preprocessing", build_preprocessor(X_train)),
                            ("model", estimator)
                        ])
                        model_pipeline.fit(X_train, y_train)
                        predictions = model_pipeline.predict(X_test)
                        trained_models[model_name] = model_pipeline
                        progress_value = 10 + int((model_index / total_models) * 75)
                        progress_bar.progress(
                            progress_value,
                            text=f"Completed {model_index}/{total_models} models: {model_name}"
                        )

                        if classification:
                            results.append({
                                "Model": model_name,
                                "Accuracy": accuracy_score(y_test, predictions),
                                "Precision": precision_score(
                                    y_test, predictions, average="weighted",
                                    zero_division=0
                                ),
                                "Recall": recall_score(
                                    y_test, predictions, average="weighted",
                                    zero_division=0
                                ),
                                "F1": f1_score(
                                    y_test, predictions, average="weighted",
                                    zero_division=0
                                )
                            })
                        else:
                            mse = mean_squared_error(y_test, predictions)
                            results.append({
                                "Model": model_name,
                                "MAE": mean_absolute_error(y_test, predictions),
                                "MSE": mse,
                                "RMSE": np.sqrt(mse),
                                "R2": r2_score(y_test, predictions)
                            })

                    progress_status.write("Step 3/3: Comparing model performance and selecting the best model.")
                    progress_bar.progress(92, text="Comparing model results...")
                    results_df = pd.DataFrame(results)
                    st.subheader("Model comparison")
                    st.dataframe(results_df, use_container_width=True)

                    # Select the best model using F1 for classification or R2 for regression.
                    if classification:
                        best_name = results_df.sort_values(
                            "F1", ascending=False
                        ).iloc[0]["Model"]
                    else:
                        best_name = results_df.sort_values(
                            "R2", ascending=False
                        ).iloc[0]["Model"]

                    best_model = trained_models[best_name]
                    st.success(f"Best model by the selected metric: {best_name}")

                    if classification:
                        st.subheader("Confusion matrix")
                        labels = best_model.named_steps["model"].classes_
                        matrix = confusion_matrix(y_test, best_model.predict(X_test), labels=labels)
                        st.dataframe(
                            pd.DataFrame(
                                matrix,
                                index=[f"Actual {label}" for label in labels],
                                columns=[f"Predicted {label}" for label in labels]
                            )
                        )

                    # Save the model and the exact feature order for later prediction.
                    st.session_state["trained_model"] = best_model
                    st.session_state["model_features"] = features
                    st.session_state["model_target"] = target
                    st.session_state["model_type"] = "classification" if classification else "regression"
                    st.session_state["model_results"] = results_df
                    st.session_state["model_bundle"] = {
                        "model": best_model,
                        "features": list(features),
                        "target": target,
                        "model_type": "classification" if classification else "regression",
                        "model_name": best_name
                    }

                    progress_bar.progress(100, text="Training and comparison completed.")
                    progress_status.update(
                        label="Training completed successfully",
                        state="complete",
                        expanded=False
                    )

                    st.download_button(
                        "Download model comparison CSV",
                        make_download_csv(results_df),
                        file_name="model_comparison.csv",
                        mime="text/csv"
                    )

                except Exception as error:
                    if "progress_status" in locals():
                        progress_status.update(
                            label="Training stopped because an error occurred",
                            state="error",
                            expanded=True
                        )
                    st.error(f"Model training failed: {error}")

    if "trained_model" in st.session_state:
        st.divider()
        st.subheader("Test the model with new data")
        st.write("Upload a separate file containing the same feature columns used during training.")
        new_file = st.file_uploader(
            "Upload new data for prediction",
            type=["csv", "xlsx", "xls"],
            key="new_prediction_file"
        )
        if new_file is not None:
            try:
                new_data = load_dataset(new_file)
                required_features = st.session_state["model_features"]
                missing_features = [c for c in required_features if c not in new_data.columns]

                if missing_features:
                    st.error(f"Missing required feature columns: {missing_features}")
                else:
                    prediction_progress = st.progress(10, text="Preparing new records...")
                    with st.status("Running predictions...", expanded=True) as prediction_status:
                        prediction_status.write("Checking required feature columns.")
                        prediction_progress.progress(35, text="Feature validation completed.")
                        prediction_status.write("Applying the saved preprocessing pipeline and model.")
                        predictions = st.session_state["trained_model"].predict(
                            new_data[required_features]
                        )
                        prediction_progress.progress(85, text="Generating predictions...")
                    prediction_output = new_data.copy()
                    prediction_progress.progress(100, text="Predictions completed.")
                    prediction_status.update(
                        label="Prediction completed successfully",
                        state="complete",
                        expanded=False
                    )
                    prediction_output["Predicted_" + str(st.session_state["model_target"])] = predictions
                    st.dataframe(prediction_output.head(20), use_container_width=True)
                    st.download_button(
                        "Download predictions",
                        make_download_csv(prediction_output),
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
            except Exception as error:
                st.error(f"Could not predict on the new file: {error}")

# ----------------------- 7. Prediction & External Model Loading -----------------------

elif page == "Predict & Load Model":
    st.header("7. Predict with a Trained or Downloaded Model")
    st.write(
        "Use the model trained in this application, or upload a previously "
        "downloaded Joblib model bundle. The prediction form follows the "
        "target and feature columns saved with the model."
    )

    uploaded_model = st.file_uploader(
        "Upload a saved model (.joblib)",
        type=["joblib"],
        key="external_model_upload"
    )

    if uploaded_model is not None:
        try:
            loaded_object = joblib.load(uploaded_model)
            if isinstance(loaded_object, dict) and "model" in loaded_object and "features" in loaded_object:
                st.session_state["external_model_bundle"] = loaded_object
                st.success("Model bundle loaded successfully.")
            else:
                st.error(
                    "This file contains a model without feature/target metadata. "
                    "Upload a model bundle exported by this application."
                )
        except Exception as error:
            st.error(f"Could not load model: {error}")

    model_source = st.radio(
        "Choose model source",
        ["Model trained in this session", "Uploaded model"],
        horizontal=True
    )

    bundle = None
    if model_source == "Model trained in this session":
        bundle = st.session_state.get("model_bundle")
    else:
        bundle = st.session_state.get("external_model_bundle")

    if bundle is None:
        st.info("Train a model first or upload a compatible .joblib model bundle.")
    else:
        model = bundle["model"]
        required_features = bundle["features"]
        target_name = bundle.get("target", "target")
        st.write(f"**Target:** {target_name}")
        st.write(f"**Required features:** {required_features}")

        st.subheader("Predict from a CSV/Excel file")
        prediction_file = st.file_uploader(
            "Upload records without the target column",
            type=["csv", "xlsx", "xls"],
            key="prediction_dataset_upload"
        )
        if prediction_file is not None:
            try:
                prediction_data = load_dataset(prediction_file)
                missing_features = [
                    col for col in required_features if col not in prediction_data.columns
                ]
                if missing_features:
                    st.error(f"Missing feature columns: {missing_features}")
                else:
                    predicted = model.predict(prediction_data[required_features])
                    output = prediction_data.copy()
                    output[f"Predicted_{target_name}"] = predicted
                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(prediction_data[required_features])
                        output["Prediction_Confidence"] = probabilities.max(axis=1)
                    st.dataframe(output.head(50), use_container_width=True)
                    st.download_button(
                        "Download predictions",
                        make_download_csv(output),
                        file_name="model_predictions.csv",
                        mime="text/csv"
                    )
            except Exception as error:
                st.error(f"Prediction failed: {error}")

        st.subheader("Predict one record manually")
        st.caption(
            "Enter one value for every feature. Numeric inputs use a numeric field; "
            "categorical inputs use text. Use the same units and category spelling as training data."
        )
        with st.form("single_record_prediction"):
            record = {}
            for feature in required_features:
                if feature in df.columns and pd.api.types.is_numeric_dtype(df[feature]):
                    non_null = pd.to_numeric(df[feature], errors="coerce").dropna()
                    default_value = float(non_null.median()) if not non_null.empty else 0.0
                    record[feature] = st.number_input(
                        str(feature), value=default_value, key=f"manual_{feature}"
                    )
                else:
                    choices = []
                    if feature in df.columns:
                        choices = df[feature].dropna().astype(str).unique().tolist()[:100]
                    if choices:
                        record[feature] = st.selectbox(
                            str(feature), choices, key=f"manual_{feature}"
                        )
                    else:
                        record[feature] = st.text_input(
                            str(feature), key=f"manual_{feature}"
                        )
            submitted = st.form_submit_button("Predict")
        if submitted:
            try:
                one_record = pd.DataFrame([record], columns=required_features)
                with st.spinner("The model is processing the student's data..."):
                    prediction = model.predict(one_record)[0]
                st.success(f"Predicted {target_name}: {prediction}")
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(one_record)[0]
                    classes = getattr(model, "classes_", [])
                    probability_table = pd.DataFrame({
                        "Class": classes,
                        "Probability": probabilities
                    })
                    st.dataframe(probability_table, use_container_width=True)
            except Exception as error:
                st.error(f"Could not predict this record: {error}")

# ----------------------- 6. Export -----------------------

elif page == "Export":
    st.header("6. Export")
    st.write("Download the current uploaded dataset or the cleaned dataset if cleaning was applied.")

    st.download_button(
        "Download current dataset as CSV",
        make_download_csv(df),
        file_name="dataset.csv",
        mime="text/csv"
    )

    # Excel export uses an in-memory buffer so no temporary file is needed.
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Dataset")
    st.download_button(
        "Download current dataset as Excel",
        excel_buffer.getvalue(),
        file_name="dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    if "cleaned_df" in st.session_state:
        cleaned = st.session_state["cleaned_df"]
        st.download_button(
            "Download cleaned dataset as CSV",
            make_download_csv(cleaned),
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )
        cleaned_excel_buffer = io.BytesIO()
        with pd.ExcelWriter(cleaned_excel_buffer, engine="openpyxl") as writer:
            cleaned.to_excel(writer, index=False, sheet_name="Cleaned Data")
        st.download_button(
            "Download cleaned dataset as Excel",
            cleaned_excel_buffer.getvalue(),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    report = [
        "DATASET ANALYSIS REPORT",
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Missing cells: {int(df.isna().sum().sum())}",
        f"Duplicate rows: {int(df.duplicated().sum())}",
        "",
        "COLUMN TYPES:",
        df.dtypes.to_string(),
        "",
        "DESCRIPTIVE STATISTICS:",
        df.describe(include="all").to_string()
    ]
    report_text = "\n".join(report)

    st.download_button(
        "Download basic analysis report",
        report_text,
        file_name="analysis_report.txt",
        mime="text/plain"
    )

    statistics_csv = df.describe(include="all").T.to_csv().encode("utf-8-sig")
    st.download_button(
        "Download descriptive statistics",
        statistics_csv,
        file_name="descriptive_statistics.csv",
        mime="text/csv"
    )

    if "trained_model" in st.session_state:
        model_bytes = io.BytesIO()
        bundle_to_save = st.session_state.get("model_bundle")
        if bundle_to_save is None:
            bundle_to_save = {
                "model": st.session_state["trained_model"],
                "features": st.session_state.get("model_features", []),
                "target": st.session_state.get("model_target", "target"),
                "model_type": st.session_state.get("model_type", "unknown")
            }
        joblib.dump(bundle_to_save, model_bytes)
        st.download_button(
            "Download trained model",
            model_bytes.getvalue(),
            file_name="trained_model.joblib",
            mime="application/octet-stream"
        )
