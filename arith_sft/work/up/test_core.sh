#!/bin/bash
# Quick GPU tests of both jobs on 12 LoRAs (no HF upload). Writes /content/test_status.txt.
cd /content; rm -rf /content/t_core_fs /content/t_core_train /content/test_status.txt
QUICK_GPU=1 python core_train.py /content/many 12 /content/t_core_train --quick > /content/t_core_train_stdout.txt 2>&1
echo "core_train quick exit $?" >> /content/test_status.txt
QUICK_GPU=1 python core_fs.py /content/many 12 /content/t_core_fs --quick --hfcheck > /content/t_core_fs_stdout.txt 2>&1
echo "core_fs quick exit $?" >> /content/test_status.txt
echo "TESTS DONE" >> /content/test_status.txt
