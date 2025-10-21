import json, datetime
from pyspark.sql import SparkSession, functions as F, types as T

spark = SparkSession.builder.appName("calendly_bronze_to_silver").getOrCreate()

# ---- Config (edit bucket name only) ----
RAW_BUCKET = "calendly-marketing-insights-dshao"
RAW_PREFIX = "webhook_raw/"  # where Lambda wrote files
SILVER_PATH = f"s3://{RAW_BUCKET}/silver/"

EVENT_TYPE_TO_CHANNEL = {
  "https://api.calendly.com/event_types/d639ecd3-8718-4068-955a-436b10d72c78": "facebook_paid_ads",
  "https://api.calendly.com/event_types/dbb4ec50-38cd-4bcd-bbff-efb7b5a6f098": "youtube_paid_ads",
  "https://api.calendly.com/event_types/bb339e98-7a67-4af2-b584-8dbf95564312": "tiktok_paid_ads"
}

# Read raw JSON (newline or single JSON per file)
df_raw = spark.read.option("multiLine", True).json(f"s3://{RAW_BUCKET}/{RAW_PREFIX}*")

# Expect Calendly payload shape; event type is nested:
# event == "invitee.created", payload.scheduled_event.event_type holds the URL
df = df_raw.withColumn("evt", F.col("event")) \
    .withColumn("payload", F.col("payload")) \
    .filter(F.col("evt") == F.lit("invitee.created"))

# Extract fields
df_flat = df.select(
    F.col("evt").alias("event_name"),
    F.col("created_at").alias("webhook_created_at"),
    F.col("payload.email").alias("email"),
    F.col("payload.name").alias("invitee_name"),
    F.col("payload.scheduled_event.uri").alias("scheduled_event_uri"),
    F.col("payload.scheduled_event.start_time").alias("start_time"),
    F.col("payload.scheduled_event.end_time").alias("end_time"),
    F.col("payload.scheduled_event.event_type").alias("event_type_url"),
    F.col("payload.timezone").alias("invitee_timezone"),
    F.col("payload.tracking.utm_source").alias("utm_source"),
    F.col("payload.tracking.utm_campaign").alias("utm_campaign"),
    F.col("payload.tracking.utm_medium").alias("utm_medium"),
)

# Map event_type_url -> channel
mapping_expr = F.create_map([F.lit(x) for kv in EVENT_TYPE_TO_CHANNEL.items() for x in kv])
df_flat = df_flat.withColumn("channel", mapping_expr[F.col("event_type_url")])

# Derive booking_date (UTC date from start_time)
df_flat = df_flat.withColumn("booking_ts", F.to_timestamp("start_time")) \
                 .withColumn("booking_date", F.to_date("booking_ts"))

# Optional: generate booking_id from scheduled_event_uri + email
df_flat = df_flat.withColumn(
    "booking_id",
    F.sha2(F.concat_ws("|", F.coalesce("scheduled_event_uri", F.lit("")),
                             F.coalesce("email", F.lit(""))), 256)
)

# Write Silver as Delta (overwrite or merge-into strategy if reprocessing)
(df_flat
 .dropDuplicates(["booking_id"])
 .write
 .format("delta")
 .mode("append")
 .partitionBy("booking_date")
 .save(SILVER_PATH)
)
