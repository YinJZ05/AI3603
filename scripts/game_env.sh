#!/usr/bin/env bash
# Source this file before running the game CLI in bash.
if [[ -z "${VIRTUAL_ENV:-}" && -f "$HOME/ai3603-py38/bin/activate" ]]; then
    source "$HOME/ai3603-py38/bin/activate"
fi
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-8-openjdk-amd64}
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/jre/lib/amd64:$JAVA_HOME/jre/lib/amd64/server${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1 PYTHONUNBUFFERED=1
export _JAVA_OPTIONS="-Xmx1200m -XX:ActiveProcessorCount=3 -XX:+UseSerialGC"
