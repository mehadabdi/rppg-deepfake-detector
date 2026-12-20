#!/bin/bash
# Downloads the first N real, Deepfakes and NeuralTextures videos of FaceForensics++ (c23). Default N=100.
# Run:  bash download_subset.sh   (or: bash download_subset.sh 300)
# Files already downloaded are skipped, so a larger N only fetches the new videos.
set -e
cd "$(dirname "$0")"
source venv/bin/activate
python -c "import tqdm" 2>/dev/null || pip install -q tqdm   # needed by the FaceForensics download script
if [ ! -f download.py ]; then
  echo "FaceForensics++ needs its own download script, which its authors email you once your access request"
  echo "is approved (the form is linked from https://github.com/ondyari/FaceForensics)."
  echo "Save that script here as download.py, then run this again."
  exit 1
fi
N=${1:-100}
echo ""
echo "FaceForensics++ terms of use: non-commercial research and education only, no redistribution."
echo "(These are the terms you agreed to on the access form.)"
read -r -p "Press Enter to confirm you agree and start the download, or Ctrl+C to cancel... "
for D in original Deepfakes NeuralTextures; do
  echo ""
  echo "=== Downloading $D ($N videos) ==="
  echo "" | python download.py ./data -d "$D" -c c23 -t videos -n "$N" --server EU2
done
echo ""
echo "Done. Videos are in ./data"
