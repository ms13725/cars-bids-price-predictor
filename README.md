# Exotic Car Auction Price Predictor

An end-to-end pipeline that scrapes sold auction data from carsandbids.com and predicts a vehicle's sale price from its make, model, year, mileage, and transmission — built on a high-performance asynchronous scraper using Playwright's network interception layer.

## Features

- **Async/Await Architecture**: Built on `asyncio` and `async_playwright` for non-blocking I/O
- **Network Interception**: Captures `/v2/autos/auctions` API responses directly instead of DOM parsing
- **Sold-Only Filtering**: Automatically filters for `status == "sold"` / `"sold_after"` listings
- **Direct URL Pagination**: Calculates total pages from the reported auction count and navigates page-by-page via URL, rather than clicking a "Next" button
- **Checkpoint System**: Optional `--since` flag for idempotent, incremental updates (accepts a full ISO timestamp or a date-only `YYYY-MM-DD` value)
- **Rate Limiting**: Configurable delays between pagination requests, with optional jitter
- **JSONL Output**: Line-delimited JSON for streaming and incremental storage
- **Comprehensive Logging**: Detailed debug and error reporting
- **Price Prediction Pipeline**: `modeling/` turns scraped data into a trained model, with a reproducible train/validation/test split, per-family hyperparameter tuning, and both MAE/R² and threshold-based accuracy reporting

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

Model is optional — omit it to search across all models for a make:

```bash
python scraper.py dodge
```

### Advanced Options

```bash
python scraper.py dodge viper \
  --output auctions.jsonl \
  --delay 3.0 \
  --jitter \
  --since "2026-01-01"
```

### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `make` | Vehicle make (e.g., 'dodge' or 'aston martin') | Required |
| `model` | Vehicle model (e.g., 'viper') | None (searches all models for the make) |
| `-o, --output` | Output JSONL file path (written under `data/`) | `auctions.jsonl` |
| `-d, --delay` | Rate limit delay in seconds between pages | `2.0` |
| `--jitter` | Add random jitter (0.5x-1.5x) to the delay between pages | Off |
| `--since` | Checkpoint — skip auctions older than this. Accepts a full ISO timestamp (`2026-01-01T00:00:00Z`) or a date (`2026-01-01`) | None |

Output is always written to `data/<output_file>`, so `--output auctions.jsonl` produces `data/auctions.jsonl`.

## Output Format

The scraper outputs line-delimited JSON (JSONL) with the following fields for each sold auction:

```json
{
  "id": "12345",
  "title": "2009 Dodge Viper ACR",
  "sub_title": "Premium Condition, 6-Speed Manual",
  "transmission": 2,
  "mileage": "15,100 Miles",
  "sale_amount": 75000,
  "auction_end": "2026-02-15T18:30:00Z",
  "location": "Gilbert, AZ 85297",
  "no_reserve": false,
  "has_inspection": false,
  "queried_make": "dodge",
  "queried_model": "viper"
}
```

Each line is a complete JSON object representing one auction. `transmission` is a numeric code from the site's API (`1` and `2` observed, inferred to mean automatic/DCT and manual respectively - not officially documented). `queried_make`/`queried_model` are the normalized search terms used for this scrape run (`queried_model` is `null` when the scrape covered a whole make with no specific model). `location`, `no_reserve`, and `has_inspection` are best-effort - a missing/`null` value here never causes the record to be dropped.

## Checkpoint Feature

The `--since` flag enables idempotent scraping. When provided with a timestamp (ISO format or a plain `YYYY-MM-DD` date):

1. Auctions are assumed to arrive newest-first within each page batch
2. As soon as an auction's `auction_end` is older than the checkpoint, extraction stops for that batch and pagination halts after the current page
3. Prevents duplicate entries and redundant processing

### Example: Incremental Updates

```bash
# Initial full scrape
python scraper.py dodge viper --output auctions.jsonl

# Increment from last checkpoint (append only new auctions)
python scraper.py dodge viper --output auctions.jsonl --since "2026-02-01"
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
1. Loads the initial search page and reads the `total` auction count from the first intercepted response
2. Computes the total number of pages as `ceil(total_auctions / 30)`
3. Reads the query parameters (including the search session id) from the current page URL
4. Navigates directly to each subsequent page by rewriting the `page` query parameter and calling `page.goto()` — no button-clicking involved
5. Waits for that page's network payload, extracts sold auctions, and repeats until all pages are fetched or a checkpoint stops it

### Error Handling

- **Connection Timeouts**: Caught and logged; scraping halts gracefully
- **Missing JSON Fields**: Auctions with missing required fields are skipped, with the specific missing fields logged
- **Page Navigation Failures**: If a page's network payload doesn't arrive within the timeout, pagination stops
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
2026-02-15 14:22:06 - INFO - Total calculated pages to fetch: 9
2026-02-15 14:22:09 - INFO - Navigating directly to page 2/9...
2026-02-15 14:22:10 - INFO - Page 2: Collected 8 auctions, total: 23
...
2026-02-15 14:25:30 - INFO - Scraping complete: 245 auctions collected
2026-02-15 14:25:30 - INFO - Saved 245 auctions to data/auctions.jsonl
```

## Price Prediction

The `modeling/` package turns scraped JSONL into a trained, evaluated price-prediction pipeline, with a proper train/validation/test split so reported accuracy isn't overstated by tuning against the same data it's measured on.

### 1. Expand the dataset (optional)

`modeling/config.py` lists every make/model this project scrapes: the original 7 (BMW, Chevrolet Corvette, Mazda, Porsche, Volvo, Dodge Viper, Audi R8) plus 17 exotic/luxury makes (Ferrari, Lamborghini, McLaren, Aston Martin, Bentley, Rolls-Royce, Maserati, Mercedes-Benz, Jaguar, Lotus, Acura NSX, Nissan GT-R, Lexus, Alfa Romeo, Tesla, Land Rover, Cadillac). To scrape makes not yet in `data/`:

```bash
python scrape_exotic_makes.py                              # scrapes only what's missing
python scrape_exotic_makes.py --force                       # re-scrape everything
python scrape_exotic_makes.py --makes ferrari lamborghini    # just these
```

Each make is scraped to a temp file and only promoted over `data/<file>` on success, so a rate-limited or empty run can never overwrite good data with nothing; failures are retried once and logged to `data/scrape_run_log.json` instead of aborting the whole batch.

### 2. Build features and a reproducible split

```bash
python -m modeling.features    # writes data/processed/auctions.csv
python -m modeling.dataset     # writes data/processed/{train,val,test}.csv + split_manifest.json
```

The split is stratified by make (default 70/15/15, seed 42), so every make is proportionally represented across all three sets, and re-running produces an identical split.

### 3. Tune, train, and evaluate

```bash
python -m modeling.tune        # hyperparameter search per model family (train split only) -> models/tuning_results.json
python -m modeling.train       # fits tuned models, picks a winner on val, refits on train+val -> models/best_pipeline.joblib
python -m modeling.evaluate    # scores the winner on the untouched test split -> models/evaluation_report.json, models/test_predictions.csv
```

`train.py` compares linear regression (untuned baseline), ridge, random forest, and gradient boosting, all scikit-learn, selecting a winner by validation MAE. The test split is read only by `evaluate.py`, and only once — every earlier stage sees train/val exclusively, so the final numbers aren't the product of indirectly fitting to the same data they're measured on. `evaluate.py` reports MAE/RMSE/R² alongside threshold-based accuracy ("X% of predictions within 10% of actual price"), both overall and per make.

### 4. Predict a price

```bash
python predict.py --make porsche --model 911 --year 2015 --mileage 30000 --transmission manual
```

Warns rather than silently guessing if the given make/model wasn't present in the training data (checked against `models/categories.json`).

## Dependencies

- **playwright**: Browser automation with async support
- **python-dateutil**: ISO timestamp parsing (optional, using Python's built-in `datetime` module)
- **pandas / numpy / scikit-learn / joblib**: Feature engineering, model training, and prediction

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
- Automated scheduling with cron/APScheduler
- Price history tracking and trend analysis
- Detail-page scraping for VIN, color, drivetrain, and options (not available from the search API)
- xgboost/lightgbm as additional model options in `modeling/tune.py`
