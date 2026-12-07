import os
import sys
from pathlib import Path


DEFAULT_SPARK_MASTER = 'local[*]'


def configure_spark_environment(extra_python_paths: list[str | Path] | None = None) -> dict:
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
    os.environ.setdefault('PYSPARK_DRIVER_PYTHON', sys.executable)

    pythonpath_entries = []
    for path in extra_python_paths or []:
        if path is None:
            continue
        resolved = str(Path(path).resolve())
        if resolved not in pythonpath_entries:
            pythonpath_entries.append(resolved)

    existing_pythonpath = os.environ.get('PYTHONPATH', '')
    if existing_pythonpath:
        for entry in existing_pythonpath.split(os.pathsep):
            cleaned = entry.strip()
            if cleaned and cleaned not in pythonpath_entries:
                pythonpath_entries.append(cleaned)

    if pythonpath_entries:
        os.environ['PYTHONPATH'] = os.pathsep.join(pythonpath_entries)

    hadoop_home = os.environ.get('HADOOP_HOME', '').strip()
    hadoop_bin = ''
    if hadoop_home:
        candidate = Path(hadoop_home) / 'bin'
        if candidate.exists():
            hadoop_bin = str(candidate)
            path_value = os.environ.get('PATH', '')
            if hadoop_bin.lower() not in path_value.lower():
                os.environ['PATH'] = hadoop_bin + os.pathsep + path_value

    return {
        'hadoop_home': hadoop_home,
        'hadoop_bin': hadoop_bin,
        'pythonpath': os.environ.get('PYTHONPATH', ''),
    }


def apply_optional_hadoop_library_path(builder, spark_env: dict):
    hadoop_bin = spark_env.get('hadoop_bin', '')
    if hadoop_bin:
        builder = builder.config('spark.driver.extraJavaOptions', f'-Djava.library.path={hadoop_bin}')
    return builder


def resolve_spark_master(cli_master: str | None = None) -> str:
    if cli_master and cli_master.strip():
        return cli_master.strip()
    env_master = os.environ.get('SPARK_MASTER', '').strip()
    if env_master:
        return env_master
    return DEFAULT_SPARK_MASTER
