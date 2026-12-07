# Local setup

The tested stack used Windows, Python 3.10.11, JDK 17.0.12, PySpark 3.5.1 and Python libraries pinned in `requirements.txt`. PyTorch 2.5.1 was exercised on CPU using an existing CUDA 12.1 build. See the upstream installation table for CPU and CUDA wheels. [PyTorch versions](https://pytorch.org/get-started/previous-versions/)

1. Create a Python environment, install `requirements.txt` and then install PyTorch 2.5.1 from the index matching the intended CPU or CUDA environment.
2. On Windows, set `JAVA_HOME` to the JDK root and `HADOOP_HOME` to a trusted compatible local Hadoop installation with its native tools. Java is required for Spark. The Hadoop binaries are installed outside this repository. On other platforms configure Spark according to local installation guidance.
3. Put your authorized model files into the directories below. Training and evaluation also require permitted labeled inputs. The fingerprints refer to the author's historical artifacts. Newly trained weights will differ.

## Model artifacts

Batch and streaming inference require trained artifacts. To verify the original results, obtain the exact reference files through an authorized private transfer from the project owner. To train new artifacts on authorized inputs, follow the [model recipes](models.md). The CardiffNLP upstream checkpoint alone does not reproduce the thesis-trained MorganaDL model.

| Model | Directory | Required files |
| --- | --- | --- |
| AmandaML | `.local/models/ml/amanda_exp20_final/` | `sklearn_base_calibrated.joblib`, `fasttext_model.bin`, `catboost_model.cbm`, `meta_model_logreg.joblib` |
| MorganaDL | `.local/models/dl/final_twitter_roberta_ls005/` | `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json` |

For the reference artifacts run `python scripts/verify_models.py` and compare against [the manifest](../configs/reference_artifacts.json). Only load trusted AmandaML joblib files. Serialization can execute code on load. The local demo uses offline artifacts and keeps research data outside Git.

## Verification

The dependency and unit checks work without model files. Run the smoke commands after placing both models at the paths above. Full smoke execution also requires a working Spark/JDK setup.

```powershell
python -m pip check
python -m unittest discover -s tests -v
python scripts/smoke.py --batch-only
python scripts/smoke.py
```

The full smoke checks ID uniqueness, class probabilities, label parity, day-level Parquet and CSV counts, and checkpoint restart. The unit tests run without trained models. If NRCLex/TextBlob reports missing language data, install the required NLTK resources in that environment with `python -m textblob.download_corpora`. For Windows Spark, if temp paths cause Java startup issues, set `TEMP` and `TMP` to a writable Windows-native path and use a local master.
