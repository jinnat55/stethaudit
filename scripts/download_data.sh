#!/usr/bin/env bash
# Downloads CirCor DigiScope v1.0.3 into data/circor and verifies every file against the official SHA256SUMS.
# Preferred: the official source. The Hugging Face mirror below carries the unmodified official ZIP.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data && cd data
if [ ! -d circor ]; then
  if command -v wget >/dev/null && wget -q --spider https://physionet.org/files/circor-heart-sound/1.0.3/training_data.csv 2>/dev/null; then
    wget -r -N -c -np -nH --cut-dirs=3 -P circor https://physionet.org/files/circor-heart-sound/1.0.3/
  else
    # Fallback: official ZIP mirrored on Hugging Face (dronefreak/CirCor-DigiScope-PCG, ODC-By)
    curl -L -o circor.zip "https://huggingface.co/datasets/dronefreak/CirCor-DigiScope-PCG/resolve/main/original/circor-heart-sound-1.0.3.zip"
    unzip -q circor.zip && mv the-circor-digiscope-phonocardiogram-dataset-1.0.3 circor && rm circor.zip
  fi
fi
cd circor && sha256sum -c SHA256SUMS.txt | grep -vc ': OK' | grep -qx 0 && echo "All files verified."
