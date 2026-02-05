#!/bin/bash
# Quick run: train for a few epochs (uses synthetic data if voc_root is not set in config)
python -m src.train --epochs 5 --batch_size 8
