import asyncio
import json
import argparse
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging
import sys
import random
import math
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

try:
    from playwright.async_api import async_playwright, Page, Browser, BrowserContext
except ImportError:
    print("Error: playwright not installed. Run: pip install playwright")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

HEADLESS_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"
)

# Fields that must be present for an auction record to be kept.
CORE_REQUIRED_FIELDS = (
    "id", "title", "sub_title", "transmission", "mileage", "sale_amount", "auction_end"
)


def normalize_url_param(param: str) -> str:
    return param.strip().lower().replace(" ", "-")


def parse_since_checkpoint(since: str) -> datetime:
    """Parse a checkpoint string as an aware UTC datetime.

    Accepts either a full ISO timestamp or a date-only value like YYYY-MM-DD.
    Date-only values are normalized to midnight UTC.
    """
    if len(since) == 10:
        return datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    parsed_since = datetime.fromisoformat(since.replace("Z", "+00:00"))
    if parsed_since.tzinfo is None:
        return parsed_since.replace(tzinfo=timezone.utc)
    return parsed_since


class CarsAndBidsScraper:
    """Asynchronous scraper for CarsAndBids auction listings."""
    
    def __init__(
        self,
        make: str,
        model: Optional[str] = None,
        jitter: bool = False,
        output_file: str = "auctions.jsonl",
        rate_limit_delay: float = 2.0,
        since: Optional[str] = None
    ):
        """
        Initialize scraper configuration.
        
        Args:
            make: Vehicle make (e.g., 'dodge')
            model: Vehicle model (e.g., 'viper'). Optional — when omitted,
                the scraper will search across all models for the given make.
            output_file: Path to output JSONL file
            rate_limit_delay: Delay in seconds between pagination requests
            jitter: If True, add random jitter to `rate_limit_delay` when waiting
                between page requests (default: False)
            since: ISO timestamp to checkpoint from (skip auctions older than this)
        """
        self.make = make
        self.model = model
        self.jitter = jitter
        self.output_file = Path(f'data/{output_file}')
        self.rate_limit_delay = rate_limit_delay
        self.since = since
        
        # Parse since checkpoint if provided
        self.checkpoint_time = None
        if since:
            try:
                self.checkpoint_time = parse_since_checkpoint(since)
                logger.info(f"Checkpoint set to: {self.checkpoint_time}")
            except ValueError:
                logger.error(f"Invalid ISO timestamp format: {since}")
                raise
        
        # State tracking
        self.total_auctions = 0
        self.collected_auctions = []
        self.page_count = 0
        self.should_stop = False
        self.intercepted_responses = []
        self.queried_make = None
        self.queried_model = None
    
    async def intercept_network_response(self, response) -> None:
        """Capture and parse /v2/autos/auctions network responses."""
        try:
            url = response.url
            # The site fires two /v2/autos/auctions?status=closed requests per
            # page: a "notable"/featured subset (is_notable=true, limit=20)
            # and the full result set (limit=30) used for pagination. Only
            # the latter should be captured - mixing in the notable endpoint
            # would both duplicate/skew records and corrupt total_auctions
            # (whichever response's "total" arrives first wins, per the
            # total_auctions == 0 check below).
            if (
                "/v2/autos/auctions" in url
                and "status=closed" in url
                and "is_notable=true" not in url
            ):
                try:
                    payload = await response.json()
                    self.intercepted_responses.append(payload)
                    logger.debug(f"Intercepted response from {url}")
                except Exception as e:
                    logger.warning(f"Failed to parse JSON from {url}: {e}")
        except Exception as e:
            logger.warning(f"Error intercepting response: {e}")
    
    def extract_sold_auctions(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract sold auctions from API response payload.
        
        Args:
            payload: JSON response from /v2/autos/auctions endpoint
            
        Returns:
            List of extracted auction records
        """
        auctions = []
        
        try:
            # Set total on first page fetch
            if "total" in payload and self.total_auctions == 0:
                self.total_auctions = payload.get("total", 0)
                logger.info(f"Total auctions available: {self.total_auctions}")
            
            # Process auctions array
            auction_list = payload.get("auctions", [])
            if not isinstance(auction_list, list):
                logger.warning("'auctions' field is not a list")
                return auctions
            
            for item in auction_list:
                # Filter for sale statuses we care about
                if item.get("status") not in {"sold", "sold_after"}:
                    continue
                
                # Check checkpoint - stop if all auctions in batch are older
                auction_end_str = item.get("auction_end")
                if auction_end_str:
                    try:
                        auction_end = datetime.fromisoformat(
                            auction_end_str.replace('Z', '+00:00')
                        )
                        if self.checkpoint_time and auction_end < self.checkpoint_time:
                            self.should_stop = True
                            logger.info(
                                f"Checkpoint reached: {auction_end} < {self.checkpoint_time}"
                            )
                            break
                    except ValueError:
                        logger.warning(f"Invalid auction_end format: {auction_end_str}")
                
                # Extract fields. `transmission` is a numeric code from the API
                # (values 1, 2 observed). Empirically: sub_title mentions of
                # "Manual" correlate with transmission=2, and its absence
                # correlates with transmission=1, suggesting
                # 1=Automatic/DCT, 2=Manual. This is an INFERRED mapping, not
                # documented by carsandbids.com - verify against a larger
                # sample before treating as ground truth (see
                # modeling/features.py TRANSMISSION_MAP).
                auction_record = {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "sub_title": item.get("sub_title"),
                    "transmission": item.get("transmission"),
                    "mileage": item.get("mileage"),
                    "sale_amount": item.get("sale_amount"),
                    "auction_end": item.get("auction_end"),
                    # Best-effort fields: kept even when absent/falsy, never
                    # cause a record to be dropped (see CORE_REQUIRED_FIELDS).
                    "location": item.get("location"),
                    "no_reserve": item.get("no_reserve"),
                    "has_inspection": item.get("has_inspection"),
                    "queried_make": self.queried_make,
                    "queried_model": self.queried_model,
                }

                # Validate only the core fields. Using auction_record.items()
                # here would incorrectly flag no_reserve/has_inspection as
                # "missing" whenever they're legitimately False.
                missing_fields = [
                    key for key in CORE_REQUIRED_FIELDS if not auction_record.get(key)
                ]

                if missing_fields:
                    # Safely grab the ID and Title for logging (falling back to "Unknown" just in case they are the missing ones)
                    a_id = auction_record.get("id") or "Unknown ID"
                    a_title = auction_record.get("title") or "Unknown Title"
                    
                    logger.warning(
                        f"Skipping auction '{a_title}' (ID: {a_id}) - Missing fields: {', '.join(missing_fields)}"
                    )
                    continue
                
                auctions.append(auction_record)
        
        except Exception as e:
            logger.error(f"Error extracting auctions from payload: {e}")
        
        return auctions

    async def wait_for_intercepted_responses(self, timeout: float = 10.0) -> bool:
        """Wait until the response listener captures at least one new payload."""
        deadline = asyncio.get_event_loop().time() + timeout

        while asyncio.get_event_loop().time() < deadline:
            if self.intercepted_responses:
                return True
            await asyncio.sleep(0.2)

        return False
    
    async def scrape(self, make: Optional[str] = None, model: Optional[str] = None) -> None:
        """
        Main scraping orchestration using network interception.
        
        Args:
            make: Override vehicle make (accepts multi-word, e.g., "aston martin")
            model: Override vehicle model (accepts multi-word)
        """
        make = make or self.make
        model = model or self.model

        # Normalize make (and model if provided) for URL compatibility
        make_normalized = normalize_url_param(make)
        model_normalized = normalize_url_param(model) if model else None

        # Stash the queried make/model so extract_sold_auctions can tag
        # records with the reliably-known search terms (avoids having to
        # regex-parse them back out of free-text titles downstream).
        self.queried_make = make_normalized
        self.queried_model = model_normalized

        if model_normalized:
            url = f"https://carsandbids.com/search/{make_normalized}/{model_normalized}"
        else:
            url = f"https://carsandbids.com/search/{make_normalized}"
        
        browser = None
        context = None
        page = None
        
        try:
            async with async_playwright() as playwright:
                logger.info("Launching browser...")
                browser = await playwright.chromium.launch(
                    headless=True,
                    args=["--disable-blink-features=AutomationControlled"],
                )
                context = await browser.new_context(user_agent=HEADLESS_USER_AGENT)
                page = await context.new_page()
                
                # Attach network response listener
                page.on("response", self.intercept_network_response)
                
                logger.info(f"Navigating to {url}")
                await page.goto(url, wait_until="domcontentloaded", timeout=60000)

                # The site keeps background requests alive in headless mode, so
                # we only wait briefly for late responses instead of requiring
                # the page to become completely idle.
                with suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=10000)
                
                # Initial page load - collect first batch
                await asyncio.sleep(1)
                
                if not self.intercepted_responses:
                    logger.warning("No network responses intercepted on first page")
                
                # Process first batch of intercepted responses
                for response_payload in self.intercepted_responses:
                    auctions = self.extract_sold_auctions(response_payload)
                    self.collected_auctions.extend(auctions)
                
                self.page_count += 1
                logger.info(
                    f"Page {self.page_count}: Collected {len(self.collected_auctions)} "
                    f"auctions so far"
                )
                
                # Pagination logic
                if self.total_auctions == 0:
                    logger.warning("Total auctions is 0. Stopping.")
                    return
                    
                total_pages = math.ceil(self.total_auctions / 30)
                logger.info(f"Total calculated pages to fetch: {total_pages}")
                
                if total_pages <= 1:
                    logger.info("Only one page of results available.")
                    return
                
                # Extract the base URL and parameters from the first page load
                # This ensures we capture the active ss_id (Search Session ID)
                current_url = page.url
                parsed_url = urlparse(current_url)
                query_params = parse_qs(parsed_url.query)
                
                # Direct URL Navigation Loop
                for current_page in range(2, total_pages + 1):
                    if self.should_stop:
                        logger.info("Checkpoint reached, stopping pagination")
                        break
                        
                    # reconstruct the URL with the new page parameter
                    query_params['page'] = [str(current_page)]
                    new_query = urlencode(query_params, doseq=True)
                    next_page_url = urlunparse((
                        parsed_url.scheme,
                        parsed_url.netloc,
                        parsed_url.path,
                        parsed_url.params,
                        new_query,
                        parsed_url.fragment
                    ))
                    
                    logger.info(f"Navigating directly to page {current_page}/{total_pages}...")
                    
                    # Clear previous network responses before moving
                    self.intercepted_responses.clear()                    
                    await page.goto(next_page_url, wait_until="domcontentloaded")                    
                    if not await self.wait_for_intercepted_responses(timeout=10):
                        logger.warning(f"Timed out waiting for data on page {current_page}")
                        break
                        
                    # Process the new batch of auctions
                    page_auctions_count = 0
                    for response_payload in self.intercepted_responses:
                        auctions = self.extract_sold_auctions(response_payload)
                        self.collected_auctions.extend(auctions)
                        page_auctions_count += len(auctions)
                    
                    self.page_count = current_page
                    logger.info(
                        f"Page {self.page_count}: Collected {page_auctions_count} auctions, "
                        f"total: {len(self.collected_auctions)}"
                    )
                    
                    # Apply delay with optional jitter before next page load
                    delay = self.rate_limit_delay
                    if getattr(self, 'jitter', False):
                        delay = self.rate_limit_delay * random.uniform(0.5, 1.5)
                        logger.debug(f"Using jittered delay: {delay:.2f}s")
                    await asyncio.sleep(delay)
                    
        except Exception as e:
            logger.error(f"Scraping error: {e}", exc_info=True)
            raise
            
        finally:
            if page:
                with suppress(Exception):
                    await page.close()
            if context:
                with suppress(Exception):
                    await context.close()
            if browser:
                with suppress(Exception):
                    await browser.close()
    
    async def save_to_jsonl(self) -> None:
        """Save collected auctions to JSONL format."""
        try:
            with open(self.output_file, 'w') as f:
                for auction in self.collected_auctions:
                    f.write(json.dumps(auction) + '\n')
            
            logger.info(
                f"Saved {len(self.collected_auctions)} auctions to {self.output_file}"
            )
        except Exception as e:
            logger.error(f"Error saving to JSONL: {e}", exc_info=True)
            raise
    
    async def run(self) -> None:
        """Execute full scraping pipeline."""
        try:
            target_desc = f"{self.make}" + (f" {self.model}" if self.model else "")
            logger.info(f"Starting scrape for {target_desc}")
            await self.scrape()
            await self.save_to_jsonl()
            logger.info(
                f"Scraping complete: {len(self.collected_auctions)} auctions collected"
            )
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            raise


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Scrape sold vehicle auctions from CarsAndBids"
    )
    parser.add_argument(
        "make",
        help="Vehicle make (e.g., 'dodge' or 'aston martin')"
    )
    parser.add_argument(
        "model",
        nargs='?',
        default=None,
        help="Vehicle model (e.g., 'viper'). Optional - omit to search all models for the make"
    )
    parser.add_argument(
        "--jitter",
        action="store_true",
        default=False,
        help="Enable random jitter on delays between page requests (default: off)"
    )
    parser.add_argument(
        "-o", "--output",
        default="auctions.jsonl",
        help="Output JSONL file (default: auctions.jsonl)"
    )
    parser.add_argument(
        "-d", "--delay",
        type=float,
        default=2.0,
        help="Rate limit delay in seconds between pagination (default: 2.0)"
    )
    parser.add_argument(
        "--since",
        help="ISO timestamp checkpoint - skip auctions older than this"
    )
    
    args = parser.parse_args()
    
    scraper = CarsAndBidsScraper(
        make=args.make,
        model=args.model,
        jitter=args.jitter,
        output_file=args.output,
        rate_limit_delay=args.delay,
        since=args.since
    )
    
    asyncio.run(scraper.run())


if __name__ == "__main__":
    main()
