"""Thin clients for the managed cloud services.

Every module here degrades gracefully when its service is not configured, so
the CLI still runs on a laptop with only GROQ_API_KEY and HF_TOKEN set.
"""
