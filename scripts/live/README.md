# Live checks

These scripts call Amazon Bedrock or the web and cost money. They used to sit in the
repository root as `test_*.py`, so a plain `pytest` run called AWS while collecting tests.

Run one at a time, from the repository root, with your keys in `.env`:

    python -m scripts.live.check_bedrock
