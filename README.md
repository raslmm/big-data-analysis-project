# GY Big Data Analysis Project: Text Mining on Mental Health

A PySpark prototype for Big Data analysis Project on mental health tweets and interaction networks. It answers two questions:

- **When** does distress rise in social-media posts? An MLlib emotion classifier, run on a live feed with Structured Streaming.
- **Where** should support content be posted to reach the most people? GraphFrames analysis of a Twitter (X) interaction network.

The two datasets share no keys, so they cannot be joined. Each one answers one of the two questions.

## Why Spark: the four V's

| V | The challenge here | What Spark does about it in this project |
|---|---|---|
| Volume | 42.5k posts and 549k interactions between 385k accounts today; a real feed adds millions of posts | Every step is a distributed DataFrame, MLlib or GraphFrames job, so the same code runs on a laptop or a cluster. PageRank, components and communities run over the whole network as Spark jobs |
| Velocity | Distress has to be caught within minutes, not in a daily report | Structured Streaming scored 9,633 posts in 24 micro-batches and raised alerts per 30-minute window; checkpoints mean no post is lost or counted twice after a restart |
| Variety | Free text, a who-talks-to-whom network, timestamps and profile fields | One engine for Spark SQL, MLlib, GraphFrames and Streaming, all reading the same bronze/silver/gold tables |
| Veracity | Twitter IDs lost precision in the export; emotion labels were set by keyword search | Each layer is saved and every step is counted in `gold.data_quality`. The ID repair took source-to-destination matches from 0% to 56.2%, and 1,333 suspect labels were removed from training |

## Data

| File | Contents |
|---|---|
| `Datasets/mental_health.csv` | ~42.5k posts, each labelled with one of six emotions (Anger, Anxiety, Depression, Neutral, Positive, Sadness) |
| `Datasets/twitter_graph.csv` | ~549k interactions between Twitter accounts, with follower counts and dates |

## Notebooks

Run them in this order:

| # | Notebook | What it does | Runs on |
|---|---|---|---|
| 1 | `GY_Preprocessing` | Bronze → Silver → Gold pipeline: text cleaning, label indexing, repair of the Twitter IDs, data-quality log | Databricks |
| 2 | `GY_EDA` | Class balance, text length and style, top terms, ID quality, network shape, Spark SQL queries | Databricks |
| 3 | `GY_MLlib` | TF-IDF + Logistic Regression pipeline with class weights, trained on the first 60 words of each post without suspect keyword labels; a baseline, tuning, a distress threshold and test-set evaluation; saves the model | Databricks |
| 4 | `GY_GraphFrames` | Degrees, PageRank, connected components, communities, motifs, triangles and an outreach simulation | Google Colab |
| 5 | `GY_Streaming` | Bonus: scores a simulated feed of posts, aggregates them into 30-minute windows and raises distress alerts | Databricks |

`Notebooks/GY_utils.py` holds the shared code (Spark session, storage paths, schemas, cleaning and graph-building functions). It works on Databricks, Colab and local PySpark.

## Running it

- **Databricks Free Edition:** clone the repo into the workspace and run notebooks 1, 2, 3 and 5 in order. The first run creates the `workspace.gy_project` schema and a volume, and copies the CSV files into it. Each notebook reads the tables written by the previous one.
- **Google Colab (GraphFrames only):** Free Edition's serverless compute cannot install the GraphFrames library. On Colab the notebook downloads this repository's `main` branch, installs GraphFrames and rebuilds the graph tables from the CSV file.

## Key results

- **Distress detection:** 96.5% of distress posts caught on unseen posts with the 0.3 distress threshold (93% of flagged posts are real distress posts); macro F1 0.932, or 0.952 on test posts without suspect labels. The labels appear to have been assigned by keyword matching, so real-world performance will be lower.
- **Short posts:** reading only the first 60 words raised the share of short Depression posts recognised from 54% to 67% (validation set). They remain the model's main blind spot.
- **Live monitor:** the injected distress spike was flagged in both of its 30-minute windows, with no false alarms in the other 22.
- **Outreach:** influence is not the same as audience size. The 20 accounts with the highest PageRank directly reach 5.8× more accounts than the 20 accounts with the most followers.
- **Data caveat:** the Twitter source IDs lost precision in the original export, so the graph figures are approximate.
