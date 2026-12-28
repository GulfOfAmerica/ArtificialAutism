#!/usr/bin/env python3
import os
import sys

# Add current directory to sys.path
sys.path.append(os.getcwd())

from mythos_glasseye.pipeline_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
