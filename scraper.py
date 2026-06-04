#!/usr/bin/env python3
"""
CarsAndBids Web Scraper - Async Playwright-based Network Interception
Scrapes sold vehicle auction data from carsandbids.com with pagination support.
"""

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

try:
    from playwright.async_api import async_playwright, Page, Browser, BrowserContext
except ImportError:
    print("Error: playwright not installed. Run: pip install playwright")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

HEADLESS_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"
)


def normalize_url_param(param: str) -> str:
    """
    Normalize make/model names for URL usage.
    
    Converts spaces to hyphens and lowercases the parameter.
    E.g., "Aston Martin" → "aston-martin"
    
    Args:
        param: Raw make or model name
        
    Returns:
        Normalized URL-safe parameter
    """
    return param.strip().lower().replace(" ", "-")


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
                self.checkpoint_time = datetime.fromisoformat(since.replace('Z', '+00:00'))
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
    
    async def intercept_network_response(self, response) -> None:
        """Capture and parse /v2/autos/auctions network responses."""
        try:
            url = response.url
            if "/v2/autos/auctions" in url and "status=closed" in url:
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
                            continue
                    except ValueError:
                        logger.warning(f"Invalid auction_end format: {auction_end_str}")
                
                # Extract required fields
                auction_record = {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "sub_title": item.get("sub_title"),
                    "mileage": item.get("mileage"),
                    "sale_amount": item.get("sale_amount"),
                    "auction_end": item.get("auction_end")
                }
                
                # Validate required fields present
                if not all(auction_record.values()):
                    logger.warning(
                        f"Skipping auction with missing fields: {auction_record}"
                    )
                    continue
                
                auctions.append(auction_record)
        
        except Exception as e:
            logger.error(f"Error extracting auctions from payload: {e}")
        
        return auctions
    
    async def wait_for_next_page_button(self, page: Page, timeout: int = 10000) -> bool:
        """
        Wait for and locate the next page button.
        
        Args:
            page: Playwright page object
            timeout: Timeout in milliseconds
            
        Returns:
            True if next page button found and clickable, False otherwise
        """
        try:
            # Common selectors for pagination buttons
            selectors = [
                'button:has-text("Next")',
                'button[aria-label*="Next"]',
                'a:has-text("Next")',
                '[data-testid="pagination-next"]',
                '.pagination button:last-child'
            ]
            
            for selector in selectors:
                try:
                    elements = page.locator(selector)
                    for index in range(await elements.count()):
                        element = elements.nth(index)
                        if await element.is_visible(timeout=2000):
                            if not await element.is_disabled():
                                return True
                except:
                    continue
            
            logger.debug("Next page button not found or disabled")
            return False
        
        except Exception as e:
            logger.warning(f"Error checking for next page button: {e}")
            return False

    async def dismiss_login_popup(self, page: Page) -> bool:
        """Close the sign in/up popup if it appears."""
        try:
            selectors = [
                'body.modal-open div.cnb-modal button.close[aria-label="Close"]',
                'div.cnb-modal button.close[aria-label="Close"]',
                'button.close[aria-label="Close"]',
                'button.close.dismiss',
            ]

            for selector in selectors:
                try:
                    elements = page.locator(selector)
                    for index in range(await elements.count()):
                        element = elements.nth(index)
                        if await element.is_visible(timeout=1000):
                            if not await element.is_disabled():
                                await element.click(force=True)
                                with suppress(Exception):
                                    await page.locator('div.cnb-modal').wait_for(
                                        state='hidden',
                                        timeout=3000,
                                    )
                                logger.info("Dismissed login popup")
                                await asyncio.sleep(0.5)
                                return True
                except:
                    continue

            return False

        except Exception as e:
            logger.debug(f"Error dismissing login popup: {e}")
            return False

    async def wait_for_intercepted_responses(self, timeout: float = 10.0) -> bool:
        """Wait until the response listener captures at least one new payload."""
        deadline = asyncio.get_event_loop().time() + timeout

        while asyncio.get_event_loop().time() < deadline:
            if self.intercepted_responses:
                return True
            await asyncio.sleep(0.2)

        return False
    
    async def click_next_page(self, page: Page) -> bool:
        """
        Click the next page button to trigger pagination.
        
        Args:
            page: Playwright page object
            
        Returns:
            True if click succeeded, False otherwise
        """
        try:
            await self.dismiss_login_popup(page)

            selectors = [
                'button:has-text("Next")',
                'button[aria-label*="Next"]',
                'a:has-text("Next")',
                '[data-testid="pagination-next"]',
                '.pagination button:last-child'
            ]
            
            for selector in selectors:
                try:
                    elements = page.locator(selector)
                    for index in range(await elements.count()):
                        element = elements.nth(index)
                        if await element.is_visible(timeout=2000):
                            if not await element.is_disabled():
                                await element.click()
                                logger.info("Clicked next page button")
                                delay = self.rate_limit_delay
                                if getattr(self, 'jitter', False):
                                    delay = self.rate_limit_delay * random.uniform(0.5, 1.5)
                                    logger.debug(f"Using jittered delay: {delay:.2f}s")
                                await asyncio.sleep(delay)
                                return True
                except:
                    continue
            
            logger.debug("Failed to click next page button")
            return False
        
        except Exception as e:
            logger.error(f"Error clicking next page button: {e}")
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

        if model:
            model_normalized = normalize_url_param(model)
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
                
                # Pagination loop
                max_pages = 100  # Safety limit
                while self.page_count < max_pages and not self.should_stop:
                    await self.dismiss_login_popup(page)

                    # Check if next page button exists and is clickable
                    has_next = await self.wait_for_next_page_button(page)
                    if not has_next:
                        logger.info("No more pages available")
                        break
                    
                    # Clear previous responses and click next
                    self.intercepted_responses.clear()
                    clicked = await self.click_next_page(page)
                    
                    if not clicked:
                        logger.warning("Failed to click next page, stopping pagination")
                        break
                    
                    # Wait for the next page's network payload before counting it.
                    if not await self.wait_for_intercepted_responses(timeout=10):
                        logger.warning("Timed out waiting for next page data, stopping pagination")
                        break
                    
                    # Process new batch
                    page_auctions_count = 0
                    for response_payload in self.intercepted_responses:
                        auctions = self.extract_sold_auctions(response_payload)
                        self.collected_auctions.extend(auctions)
                        page_auctions_count += len(auctions)
                    
                    self.page_count += 1
                    logger.info(
                        f"Page {self.page_count}: Collected {page_auctions_count} auctions, "
                        f"total: {len(self.collected_auctions)}"
                    )
                    
                    if self.should_stop:
                        logger.info("Checkpoint reached, stopping pagination")
                        break
        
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
