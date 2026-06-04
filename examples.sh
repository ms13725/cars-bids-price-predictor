#!/bin/bash
# Quick-start guide for CarsAndBids scraper

# Install dependencies
pip install -r requirements.txt
playwright install chromium

# Example 1: Basic scrape of Dodge Vipers
python scraper.py dodge viper

# Example 2: Scrape with custom output file and longer rate limit
python scraper.py dodge viper \
  --output dodge_vipers.jsonl \
  --delay 3.0

# Example 3: Scrape with checkpoint (only new auctions since 2026-01-01)
python scraper.py dodge viper \
  --output dodge_vipers.jsonl \
  --since "2026-01-01T00:00:00Z"

# Example 4: View results
head -5 auctions.jsonl | python -m json.tool

# Example 5: Count total auctions scraped
wc -l auctions.jsonl
