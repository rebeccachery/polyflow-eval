"""Real-audio speech data: conversion, quality checks, leakage-safe splits.

- ``audio``: canonical WAV conversion (ffmpeg), hashing, quality flags
- ``splitting``: train/dev/test with no shared speakers or sentences
- ``ingest``: corpus utterances -> ``speech_transcription`` tasks + manifest
- ``cmu``: reader for the CMU Haitian Creole corpus

Heavy optional dependencies (pyarrow, numpy) are imported only where needed.
"""
