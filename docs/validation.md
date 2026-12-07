# Validation record

The portfolio was checked from its independent local directory on Windows with Python 3.10.11, JDK 17.0.12, PySpark 3.5.1, Transformers 5.2.0 and PyTorch 2.5.1+cu121 exercising CPU inference. The existing environment was validated with imports and `pip check`. The reference manifest matched all eight local artifacts.

| Check | Observed result |
| --- | --- |
| Contract tests | Three tests pass. They cover JSONL normalization, duplicate IDs, minimum text length, timestamp fallback, confidence, daily counts and replay file finalization. |
| Batch with both reference models | Eight predictions per model, two UTC daily rows per model, score distributions and daily count conservation checked. |
| Bounded replay | Two files of four records. AmandaML and MorganaDL `driver_safe` each wrote eight unique Parquet predictions and two daily rows. Per-ID labels matched batch for both models. Daily counts matched across Parquet and CSV. |
| Checkpoint restart | Reusing the same source, output, run ID and checkpoints added zero scoring batches. The unique prediction sets remained at eight records each. |
| Daily refresh | A local JSONL whose filename contained no date was parsed successfully. Both models completed inference and aggregation and the HTML summary was written. |
| Training checks | AmandaML training and outer evaluation command interfaces were checked. A tiny local RoBERTa fixture completed three short folds and a final export with weighted cross-entropy and label smoothing. Its output validates execution and serialization only. |
| Research results | Plots and pooled metrics were regenerated from archived aggregates. Full thesis training, a clean installation on a second machine and a cluster benchmark were outside these checks. |

## Experimental partitioned path

The full partitioned MorganaDL stream failed in the Windows Spark worker with `Python worker exited unexpectedly` and an `EOFException`. Disabling Python worker reuse and limiting Torch/OpenMP threads did not fix the full path. In a one-record diagnostic, the worker initialized PyTorch, loaded the local model and completed inference before Spark reported the connection loss. Minimal RDD work, small PyTorch operations and importing Pandas with PyTorch worked in separate probes. This narrows the failure to the full worker path around returning the computed result or terminating the task. The precise failure in the native runtime or worker protocol remains unresolved. The default remains `driver_safe`.

No live API pulls, GPU runs or fault-injection tests were executed. An orderly checkpoint restart offers evidence for the tested file replay. Crash consistency of the append sink remains a separate requirement.
