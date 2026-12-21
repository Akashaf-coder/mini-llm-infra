# Serving profiling

Engine accounting separates scheduler/prefill/decode/sampling from unaccounted Python
glue. `profile_top.csv`/`profile_functions.csv` are torch.profiler views over decode
steps; `components.csv` is a separate CUDA-event-instrumented decode pass (nested
components overlap and must not be summed blindly). See the script docstring for
method and limitations; this is diagnostic, not a benchmark replacement.
