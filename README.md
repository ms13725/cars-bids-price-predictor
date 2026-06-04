# CarsAndBids Web Scraper

A high-performance asynchronous web scraper for carsandbids.com using Playwright's network interception layer.

## Features

- **Async/Await Architecture**: Built on `asyncio` and `async_playwright` for non-blocking I/O
- **Network Interception**: Captures `/v2/autos/auctions` API responses directly instead of DOM parsing
- **Sold-Only Filtering**: Automatically filters for `status == "sold"` listings
- **Pagination Support**: Programmatically detects and clicks next-page navigation
- **Checkpoint System**: Optional `--since` flag for idempotent, incremental updates
- **Rate Limiting**: Configurable delays between pagination requests
- **JSONL Output**: Line-delimited JSON for streaming and incremental storage
- **Comprehensive Logging**: Detailed debug and error reporting

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Playwright Browsers

```bash
playwright install chromium
```

## Usage

### Basic Usage

Scrape Dodge Viper auctions:

```bash
python scraper.py dodge viper
```

### Advanced Options

```bash
python scraper.py dodge viper \
  --output auctions.jsonl \
  --delay 3.0 \
  --since "2026-01-01T00:00:00Z"
```

### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `make` | Vehicle make (e.g., 'dodge') | Required |
| `model` | Vehicle model (e.g., 'viper') | Required |
| `-o, --output` | Output JSONL file path | `auctions.jsonl` |
| `-d, --delay` | Rate limit delay in seconds | `2.0` |
| `--since` | ISO timestamp checkpoint (skip older auctions) | None |

## Output Format

The scraper outputs line-delimited JSON (JSONL) with the following fields for each sold auction:

```json
{
  "id": "12345",
  "title": "2009 Dodge Viper ACR",
  "sub_title": "Premium Condition",
  "mileage": 15000,
  "sale_amount": 75000,
  "auction_end": "2026-02-15T18:30:00Z"
}
```

Each line is a complete JSON object representing one auction.

## Checkpoint Feature

The `--since` flag enables idempotent scraping. When provided with an ISO timestamp:

1. Auctions with `auction_end` older than the checkpoint are skipped
2. Once all auctions in a page batch are older than the checkpoint, scraping stops
3. Prevents duplicate entries and redundant processing

### Example: Incremental Updates

```bash
# Initial full scrape
python scraper.py dodge viper --output auctions.jsonl

# Increment from last checkpoint (append only new auctions)
python scraper.py dodge viper --output auctions.jsonl --since "2026-02-01T00:00:00Z"
```

## Architecture

### Network Interception

Instead of parsing DOM trees, the scraper:
1. Attaches a response listener to the Playwright page
2. Filters for `/v2/autos/auctions` API endpoints
3. Extracts JSON payloads directly

This is significantly more reliable than DOM parsing, as it bypasses JavaScript rendering complexity.

### Pagination

The scraper:
1. Loads the initial search page
2. Waits for network responses
3. Extracts sold auctions from all responses
4. Looks for a "Next" button in the UI
5. Clicks it and repeats until no more pages exist

### Error Handling

- **Connection Timeouts**: Caught and logged; scraping halts gracefully
- **Missing JSON Fields**: Auctions with missing required fields are skipped with warnings
- **Element Selection Failures**: Multiple selector patterns tried; pagination stops if all fail
- **Invalid Timestamps**: Malformed dates are logged and skipped

## Logging

Output level defaults to INFO. To increase verbosity:

```bash
# In the script, modify:
logging.basicConfig(level=logging.DEBUG)
```

## Example Output

```bash
$ python scraper.py dodge viper
2026-02-15 14:22:00 - INFO - Starting scrape for dodge/viper
2026-02-15 14:22:01 - INFO - Launching browser...
2026-02-15 14:22:03 - INFO - Navigating to https://carsandbids.com/search/dodge/viper
2026-02-15 14:22:05 - INFO - Total auctions available: 245
2026-02-15 14:22:06 - INFO - Page 1: Collected 15 auctions so far
2026-02-15 14:22:09 - INFO - Clicked next page button
2026-02-15 14:22:10 - INFO - Page 2: Collected 8 auctions, total: 23
...
2026-02-15 14:25:30 - INFO - Scraping complete: 245 auctions collected
2026-02-15 14:25:30 - INFO - Saved 245 auctions to auctions.jsonl
```

## Dependencies

- **playwright**: Browser automation with async support
- **python-dateutil**: ISO timestamp parsing (optional, using Python's built-in `datetime` module)

## Troubleshooting

### "playwright not installed" Error
```bash
pip install playwright
playwright install chromium
```

### Script hangs on pagination
- Increase `--delay` (default 2.0 seconds)
- Check network connectivity
- Verify carsandbids.com is accessible

### Empty output file
- Check logs for connection errors
- Verify make/model spelling (lowercase)
- Ensure Playwright browsers are installed

### No auctions collected
- The search may have no sold listings
- Try a different make/model combination
- Check if carsandbids.com UI has changed

## Future Enhancements

- Database backend for JSONL data
- Batch multi-make/model scraping
- Automated scheduling with cron/APScheduler
- Price history tracking and trend analysis
- ML-based valuation prediction
