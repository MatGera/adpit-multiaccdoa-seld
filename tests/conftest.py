# The programs live in the top directory and import each other by name:
# make them importable from the tests too.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
