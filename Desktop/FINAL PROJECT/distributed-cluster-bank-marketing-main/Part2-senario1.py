
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from concurrent.futures import ThreadPoolExecutor
import time

from urllib.request import urlopen

urls = [
    "http://worker1:8000/bank_worker1.csv",
    "http://worker2:8000/bank_worker2.csv"
]

def read_file(url):
    with urlopen(url) as response:
        return response.read().decode("utf-8").splitlines()


# Initialize Spark session
spark = SparkSession.builder \
    .appName("Part2_Scenario1_Concurrent_Execution") \
    .config("spark.scheduler.mode", "FAIR") \
    .getOrCreate()

print("Spark session started.")
spark.sparkContext.setLogLevel("ERROR")

rdds = spark.sparkContext.parallelize(urls, 2).flatMap(read_file)

with open("/opt/spark/data/bank_master.csv", "r", encoding="utf-8") as file:
    master_rdd = spark.sparkContext.parallelize(file.read().splitlines())

# Combine both RDDs
combined_rdd = rdds.union(master_rdd)

# Convert RDD into a DataFrame
df = spark.read.csv(
    combined_rdd,
    header=True,
    inferSchema=True,
    sep=";"
)

print("Total rows:", df.count())


# Convert categorical columns to numeric
df_indexed = df

df_indexed = StringIndexer(inputCol="job", outputCol="job_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="marital", outputCol="marital_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="education", outputCol="education_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="default", outputCol="default_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="housing", outputCol="housing_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="loan", outputCol="loan_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="contact", outputCol="contact_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="month", outputCol="month_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)
df_indexed = StringIndexer(inputCol="poutcome", outputCol="poutcome_idx", handleInvalid="keep").fit(df_indexed).transform(df_indexed)

label_indexer = StringIndexer(inputCol="y", outputCol="label", handleInvalid="keep")
df_indexed = label_indexer.fit(df_indexed).transform(df_indexed)


# Select features and assemble into vector
numeric_cols = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
cat_cols = [
    'job_idx', 'marital_idx', 'education_idx', 'default_idx',
    'housing_idx', 'loan_idx', 'contact_idx', 'month_idx', 'poutcome_idx'
]

all_features = numeric_cols + cat_cols

assembler = VectorAssembler(inputCols=all_features, outputCol="features")
final_data = assembler.transform(df_indexed).select("features", "label")


# Split data into two separate 50% portions
dt_data, rf_data = final_data.randomSplit([0.5, 0.5], seed=42)

# Split each portion into training and testing data
dt_data_train, dt_data_test = dt_data.randomSplit([0.7, 0.3], seed=42)
rf_data_train, rf_data_test = rf_data.randomSplit([0.7, 0.3], seed=42)


# Function to train and evaluate a model
def train_and_evaluate(model, train_data, test_data, model_name):

    print(f"\nStarting {model_name} training...")

    start_time = time.time()

    model_fitted = model.fit(train_data)

    training_time = time.time() - start_time

    print(f"{model_name} Training Time (seconds):", training_time)

    predictions = model_fitted.transform(test_data)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    accuracy = evaluator.evaluate(predictions)

    print(f"{model_name} Accuracy:", accuracy * 100)

    return training_time, accuracy


# Define Decision Tree model
dt = DecisionTreeClassifier(
    labelCol="label",
    featuresCol="features",
    maxDepth=5
)

# Define Random Forest model
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=20,
    maxDepth=10
)


# Train both models concurrently
print("\nStarting Decision Tree and Random Forest concurrently...")

with ThreadPoolExecutor(max_workers=2) as executor:

    dt_future = executor.submit(
        train_and_evaluate,
        dt,
        dt_data_train,
        dt_data_test,
        "Decision Tree"
    )

    rf_future = executor.submit(
        train_and_evaluate,
        rf,
        rf_data_train,
        rf_data_test,
        "Random Forest"
    )

    dt_results = dt_future.result()
    rf_results = rf_future.result()


# Display final results
print("\n========== Final Results ==========")

print("Decision Tree Training Time:", dt_results[0])
print("Decision Tree Accuracy:", dt_results[1] * 100)

print("Random Forest Training Time:", rf_results[0])
print("Random Forest Accuracy:", rf_results[1] * 100)


spark.stop()
print("\nBoth models completed. Done!")
