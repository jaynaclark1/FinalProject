from pyspark.ml import Estimator, Model, Pipeline, Transformer
from pyspark.ml.feature import StringIndexer, VectorAssembler, IndexToString, StringIndexerModel
from pyspark.sql.functions import when, col, lit, row_number
from pyspark.sql import DataFrame
from pyspark.sql.window import Window

def safe_set(model, setter, *args):
    """Call a Spark setter only if the estimator supports it."""
    if hasattr(model, setter):
        getattr(model, setter)(*args)


def normalize_xgb_outputs(df, prefix):
    """
    XGBoost always outputs prediction/probability/rawPrediction.
    Rename them to match standard stageX_* naming.
    """
    renames = {
        "prediction": f"{prefix}_prediction",
        "probability": f"{prefix}_probability",
        "rawPrediction": f"{prefix}_rawPrediction"
    }

    for old, new in renames.items():
        if old in df.columns and new not in df.columns:
            df = df.withColumnRenamed(old, new)

    return df


class NumericCleaner(Transformer):

    def __init__(self, fill_value=0.0):
        super().__init__()
        self.fill_value = fill_value

    def _transform(self, df: DataFrame) -> DataFrame:
        out_df = df
        for col_name, dtype in df.dtypes:
            if dtype in ("double", "float", "int", "bigint"):
                out_df = out_df.withColumn(
                    col_name,
                    when(~col(col_name).isNull() & ~col(col_name).isin(float('inf'), float('-inf')), col(col_name))
                    .otherwise(lit(self.fill_value))
                )
        return out_df

class TwoStageClassifier(Estimator):

    def __init__(self, 
                 stage1_model, 
                 stage2_model,
                 label_col="label", 
                 benign_label="BENIGN",
                 exclude_cols=None):
        super().__init__()
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.label_col = label_col
        self.benign_label = benign_label
        self.exclude_cols = exclude_cols or []

        # Stage 1 label & output columns
        safe_set(self.stage1_model, "setLabelCol", "binary_label")
        safe_set(self.stage1_model, "setPredictionCol", "stage1_prediction")
        safe_set(self.stage1_model, "setProbabilityCol", "stage1_probability")
        safe_set(self.stage1_model, "setRawPredictionCol", "stage1_rawPrediction")

        # Stage 2 label & output columns
        safe_set(self.stage2_model, "setLabelCol", "stage2_idx")
        safe_set(self.stage2_model, "setPredictionCol", "stage2_prediction")
        safe_set(self.stage2_model, "setProbabilityCol", "stage2_probability")
        safe_set(self.stage2_model, "setRawPredictionCol", "stage2_rawPrediction")

    def _fit(self, df):

        # ---------- Preprocessing Pipeline ----------
        prep = self.build_preprocessing_pipeline(df, self.label_col, self.exclude_cols)
        prep_model = prep.fit(df)
        processed = prep_model.transform(df)

        # Create binary label
        processed = processed.withColumn(
            "binary_label",
            (col(self.label_col) != self.benign_label).cast("int")
        )

        # Drop old Label column
        processed = processed.drop(self.label_col)

        # ---------------- Stage 1 -------------------
        # If the user passed a classifier, wrap in pipeline
        if isinstance(self.stage1_model, Pipeline):
            stage1_pipeline = self.stage1_model
        else:
            stage1_pipeline = Pipeline(stages=[self.stage1_model])

        stage1_fitted = stage1_pipeline.fit(processed)

        # ---------------- Stage 2 -------------------
        malicious = processed.filter(col("binary_label") == 1)

        w = Window.orderBy("label_idx")
        distinct = malicious.select("label_idx").distinct().orderBy("label_idx")

        mapping = distinct.withColumn("stage2_idx", row_number().over(w) - 1)

        attack_df = malicious.join(mapping, "label_idx")

        mapping = mapping.withColumnRenamed("label_idx", "original_label_idx") # Rename before passing to the trained model

        if attack_df.count() == 0:
            raise ValueError("Stage 2 received no malicious samples - cannot train Stage 2 Model.")


        if isinstance(self.stage2_model, Pipeline):
            stage2_pipeline = self.stage2_model
        else:
            stage2_pipeline = Pipeline(stages=[self.stage2_model])

        stage2_fitted = stage2_pipeline.fit(attack_df)

        return TwoStageClassificationModel(
            prep_model=prep_model,
            stage1_model=stage1_fitted,
            stage2_model=stage2_fitted,
            stage2_mapping=mapping,
            benign_label=self.benign_label
        )


    def build_preprocessing_pipeline(self, df, label_col, ignore_cols=None):

        # To ensure none of these columns are accidentally included
        excluded_columns = [label_col, "Label", "label_idx", "binary_label"]

        ignore_cols = excluded_columns + (ignore_cols or [])
        indexers = []
        feature_cols = []

        # Remove NaN / Inf values and replace with fill_value
        cleaner = NumericCleaner(fill_value=0.0)

        # Identify categorical/string columns
        for col_name, dtype in df.dtypes:
            if col_name in ignore_cols:
                continue
            if dtype == "string":
                indexer = StringIndexer(
                    inputCol=col_name,
                    outputCol=f"{col_name}_idx",
                    handleInvalid="keep"
                )
                indexers.append(indexer)
                feature_cols.append(f"{col_name}_idx")
            elif col_name != label_col:
                feature_cols.append(col_name)

        # Label indexer
        label_indexer = StringIndexer(
            inputCol=label_col, outputCol="label_idx", handleInvalid="keep"
        )

        assembler = VectorAssembler(
            inputCols=feature_cols, outputCol="features", handleInvalid="skip"
        )

        pipeline = Pipeline(stages=[cleaner] + indexers + [label_indexer, assembler])
        return pipeline


class TwoStageClassificationModel(Model):

    def __init__(self, 
                 prep_model, 
                 stage1_model, 
                 stage2_model,
                 stage2_mapping,
                 benign_label="benign"):
        super().__init__()
        self.prep_model = prep_model
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.stage2_mapping = stage2_mapping
        self.benign_label = benign_label

    def _transform(self, df):

        # Apply preprocessing
        processed = self.prep_model.transform(df)

        stage1_out = self.stage1_model.transform(processed)

        # If this is XGBoost, normalize columns to stage1_* names
        stage1_out = normalize_xgb_outputs(stage1_out, "stage1")

        binary_pred = self.stage1_model.stages[-1].getPredictionCol()

        # Split based on binary decision
        benign_df = stage1_out.filter(col(binary_pred) == 0)
        malicious_df = stage1_out.filter(col(binary_pred) == 1)
        # malicious_df = stage1_out.filter(col(binary_pred) == 1).withColumnRenamed("prediction", "stage1_prediction")

        # Stage 2 → attack type classifier
        if malicious_df.count() > 0:
            stage2_out = self.stage2_model.transform(malicious_df)
            stage2_out = normalize_xgb_outputs(stage2_out, "stage2")
        else:
            stage2_out = malicious_df.limit(0)

        # Undo Stage 2 Mapping
        stage2_out = stage2_out.join(
            self.stage2_mapping,
            stage2_out["stage2_prediction"] == self.stage2_mapping["stage2_idx"],
            how="left"
        )

        # Decode stage2
        label_decoder = IndexToString(
            inputCol = "original_label_idx",
            outputCol = "stage2_prediction_label",
            labels = self.prep_model.stages[-2].labels
        )
        stage2_out = label_decoder.transform(stage2_out)

        # Add final label column and combine
        benign_df = benign_df.withColumn("final_prediction_label", lit(self.benign_label))
        stage2_out = stage2_out.withColumn("final_prediction_label", col("stage2_prediction_label"))
            
        combined_df = benign_df.unionByName(stage2_out, allowMissingColumns=True)

        # Re index prediction column for evaluators
        label_encoder = StringIndexerModel.from_labels(
            labels=self.prep_model.stages[-2].labels,
            inputCol="final_prediction_label",
            outputCol="final_prediction_idx"
        )

        final_df = label_encoder.transform(combined_df)
        
        return final_df




if __name__ == "__main__":
    from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression

    df = spark.read.csv('/FileStore/tables/JaynaRileyProject/df_small_combined.csv', header=True, inferSchema=True)

    # Reduce dataset size for testing
    df = df.limit(100)

    train, test = df.randomSplit([0.8, 0.2], seed=42)

    stage1 = RandomForestClassifier(labelCol="label_idx")                                       # binary
    stage2 = LogisticRegression(maxIter=50, regParam=0.01, family="multinomial")            # multiclass

    model = TwoStageClassifier(stage1, stage2, label_col="Label").fit(train)
    predictions = model.transform(test)

    display(predictions)







