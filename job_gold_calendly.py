import json
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("calendly_silver_to_gold").getOrCreate()

RAW_BUCKET = "calendly-marketing-insights-dshao"
SILVER_PATH = f"s3://{RAW_BUCKET}/silver/"
GOLD_PATH   = f"s3://{RAW_BUCKET}/gold/"
EXPORT_PARQUET = f"s3://{RAW_BUCKET}/gold_exports/"

SPEND_BUCKET = "dea-data-bucket"
SPEND_PREFIX = "calendly_spend_data/"
file_index_path = f"s3://{SPEND_BUCKET}/{SPEND_PREFIX}file_index.json"

# 1.1️⃣ Read file_index.json (single JSON object with "files" array)
file_index_df = (
    spark.read
    .option("multiLine", "true")  # required for non–JSON-lines format
    .json(file_index_path)
)

# 1.2️⃣ Explode the "files" array into individual filenames
files_df = file_index_df.select(F.explode(F.col("files")).alias("filename"))

# 1.3️⃣ Get the latest filename (alphabetical order works since dates are in YYYY-MM-DD)
latest_filename = (
    files_df.orderBy(F.col("filename").desc())
    .limit(1)
    .collect()[0]["filename"]
)

print(f"[GOLD] Latest spend file found: {latest_filename}")

# 1.4️⃣ Build full S3 path and load the latest spend file
spend_path = f"s3://{SPEND_BUCKET}/{SPEND_PREFIX}{latest_filename}"
spend = (
    spark.read
    .option("multiLine", "true")  # also allow multiline JSON payloads
    .json(spend_path)
)

# 1.5️⃣ Normalize and type-cast columns
# Expecting columns: date, channel, spend
spend = spend.withColumn("date", F.to_date("date"))

# 2) Read Silver
silver = spark.read.format("delta").load(SILVER_PATH)

# 3) Aggregate bookings by date+channel
bookings = (silver
    .filter(F.col("channel").isNotNull())
    .groupBy(F.col("booking_date").alias("date"), "channel")
    .agg(F.countDistinct("booking_id").alias("bookings"))
)

# 4) Join and compute CPB
gold = (bookings
    .join(spend, on=["date", "channel"], how="left")
    .withColumn("spend", F.coalesce(F.col("spend"), F.lit(0.0)))
    .withColumn("cpb", F.when(F.col("bookings") > 0, F.col("spend") / F.col("bookings")).otherwise(F.lit(None)))
)

# 5) Write Gold (Delta) partitioned by date
(gold
 .write
 .format("delta")
 .mode("overwrite")  # or "append" based on your cadence; for daily rebuild use overwrite partition
 .partitionBy("date")
 .save(GOLD_PATH)
)

# 6) Optional: Export Parquet for Redshift COPY (BI-friendly)
(gold
 .coalesce(1)  # adjust based on size
 .write
 .mode("overwrite")
 .partitionBy("date")
 .parquet(EXPORT_PARQUET)
)
