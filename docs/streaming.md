# Spark Structured Streaming

```mermaid
flowchart LR
    F["Replay directory: sealed JSON files"] --> RS["readStream with input schema"]
    RS --> FB["foreachBatch: count and optionally repartition"]
    CP1["Scoring checkpoint"] --- FB
    FB --> ML["AmandaML: mapInPandas"]
    FB --> DL["MorganaDL: driver_safe"]
    FB -.-> DX["MorganaDL: worker partitions (experimental)"]
    ML --> P["Shared contract"]
    DL --> P
    DX -.-> P
    P --> O["Parquet partitioned by event date"]
    FB --> M["Per-batch runtime CSV"]
    O --> AR["Separate Parquet stream"]
    CP2["Aggregation checkpoint"] --- AR
    AR --> D["Daily snapshot: Parquet and CSV"]
```

## Run and replay

From the repository root, with the environment and local weights configured:

```powershell
.\scripts\simulate_stream.ps1 -ChunkSize 4
.\scripts\run_streaming.ps1 -Model both -Master 'local[1]' -Device cpu -NumPartitions 1 -AvailableNow -RunId portfolio-demo
```

Start with a fresh replay directory for the two-file example. The simulator emits two complete files from the eight synthetic records. Repeat the streaming command without rerunning the simulator, using the same input directory, output, checkpoints and run ID to test an orderly restart. The second run should add zero scoring batches. To start another experiment, provide fresh directories through `-InputDir`, `-OutputDir` and `-CheckpointDir` and assign a new run ID. For continuous local operation, omit `-AvailableNow` and stop with Ctrl+C. Keep the run ID stable when resuming.

Bounded mode drains scoring and aggregation in sequence. For each model the output includes `predictions/`, `daily/` and `daily_csv/`. Runtime metrics include input and output counts, prediction time, write time and observed records per second. Metrics are diagnostic and depend on file size, startup overhead, model and host.

## Reliability and worker limitations

The file source remembers committed input offsets. An orderly restart reuses the scoring and aggregation offsets. Scoring uses an append sink. A crash after an append and before a checkpoint commit can repeat a micro-batch. Daily aggregation rebuilds a snapshot from accumulated predictions, with separate Parquet and CSV writes.

`driver_safe` loads MorganaDL in the driver and collects each micro-batch in memory before scoring. Size replay files conservatively. `partitioned` loads PyTorch on Spark workers and is experimental. The complete worker path failed on Windows even after disabling worker reuse. A traced worker successfully computed a prediction and then lost its connection to Spark. The precise cause remains unresolved. See the [validation record](validation.md) for what was tested.
