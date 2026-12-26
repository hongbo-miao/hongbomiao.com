#!/bin/sh
set -e

exec uvicorn app:app --app-dir=src --host=0.0.0.0 --port=35903
