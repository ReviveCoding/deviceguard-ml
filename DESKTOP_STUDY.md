# Desktop Study

Fraud prediction ranks known labeled risk; anomaly detection asks whether an
event departs from learned legitimate behavior; novelty features measure new
entities or behavior; temporal drift describes changing input/label/score
distributions. These are related signals with different failure modes. The
project therefore evaluates supervised, clustering, Isolation Forest,
autoencoder, temporal GRU, and fusion models separately before combining them.

Fraud evaluation must respect delayed feedback and capacity. The Fraud
Detection Handbook describes a delay period between transaction time and
available annotations and treats it as a validation parameter rather than an
instant label assumption ([Handbook: baseline modeling](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html)).
It also motivates transaction P@K and customer-level CP@K when investigators
can review only a small daily set ([Handbook: top-k metrics](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_4_PerformanceMetrics/TopKBased.html)).
This study uses a friction frontier and review precision/count; its stable
synthetic customer IDs also permit customer-contribution bounding.

Calibration and decision policy are separate. A ranker can have useful AP but
bad probabilities, while a calibrated model can still cross an unacceptable
action threshold after distribution shift. The locked result demonstrates this
directly: Platt calibration passed its reliability gate, yet the frozen policy
produced 3.50% legitimate friction against a 1.10% maximum.

GPU use is model-specific. XGBoost uses `tree_method="hist", device="cuda"`;
CatBoost uses `task_type="GPU", devices="0"`; PyTorch workloads require CUDA.
CatBoost documents that GPU training is nondeterministic because floating-point
summation order varies ([CatBoost GPU training](https://catboost.ai/docs/en/features/training-on-gpu)).
Accordingly, two CatBoost fits are reported as replicates rather than asserted
bitwise reproductions.

On-device privacy begins with data minimization: raw local history is reduced
to bounded feature state and a risk output. Differential privacy is reserved
for aggregate telemetry. NIST SP 800-226 stresses explicit units of privacy,
contribution bounds, sensitivity, and mechanism accounting
([NIST SP 800-226](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-226.pdf)).
The study therefore claims Gaussian DP only for daily aggregate telemetry over
stable simulated customer identities.

Core ML Tools supports model conversion on Linux, but its prediction API needs
the Core ML framework on macOS ([Core ML quick start](https://apple.github.io/coremltools/docs-guides/source/introductory-quickstart.html)).
ML Programs can be structurally inspected on Linux
([ML Program guide](https://apple.github.io/coremltools/docs-guides/source/convert-to-ml-program.html)).
Export success here is evidence of conversion and structure only; Core ML
runtime, Neural Engine placement, and iPhone latency remain blocked.

The same-machine systems study compares vectorized batch paths. Ray documents
`map_batches` as the data preprocessing/inference primitive and cautions that
batch sizing controls memory and throughput
([Ray batch transforms](https://docs.ray.io/en/latest/data/transforming-data.html)).
Spark's `local[n]` master means n local cores, not a cluster
([Spark master API](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.SparkSession.builder.master.html)).
The reported Spark and Ray measurements are therefore local execution evidence,
not multi-node scaling.
