#!/bin/bash
# Full run: job 2 (training; irreplaceable) first, then job 1. Results upload to HF as they go. Writes /content/run_core_status.txt.
cd /content
python core_train.py /content/many 190 /content/core_train > /content/core_train_stdout.txt 2>&1
echo "core_train exit $?" >> /content/run_core_status.txt
python core_fs.py /content/many 190 /content/core_fs > /content/core_fs_stdout.txt 2>&1
echo "core_fs exit $?" >> /content/run_core_status.txt
echo "ALL JOBS DONE" >> /content/run_core_status.txt
