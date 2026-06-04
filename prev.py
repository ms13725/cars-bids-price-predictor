import asyncio
from pyppeteer import launch
from bs4 import BeautifulSoup
# from datetime import datetime
# import pandas as pd

"""
issue with multipage auction listing: first page gets scraped x times, x = number of pages
so browser is going to each new page but only scrapes first page every time, temp fix make
browser wait at top of new page for one second

getting all elements to load by scrolling is still bad solution

complete invalid_input method

browser not working in headless
"""


async def get_html(page, link):
    if link:
        # if link is empty string then page is already at the link to be scraped
        await page.goto(link)

    await page.waitForSelector("li.auction-item")

    # very dumb solution, find better one, scrolling page in chunks to load all auction listings
    await page.evaluate("""{window.scrollBy(0, 1000);}""")
    await page.evaluate("""{window.scrollBy(1000, 2000);}""")
    await page.evaluate("""{window.scrollBy(2000, 3000);}""")
    await page.evaluate("""{window.scrollBy(3000, 4000);}""")
    await page.evaluate("""{window.scrollBy(4000, 5000);}""")
    await page.evaluate("""{window.scrollBy(5000, 6000);}""")

    html_content = await page.content()
    return html_content


async def get_all_soups(link):
    soups = []

    browser = await launch({'headless': False})
    page = await browser.newPage()
    first_html = await get_html(page, link)

    first_soup = BeautifulSoup(first_html, "html.parser")
    # invalid_input(first_soup)
    soups.append(first_soup)

    next_button_tag = first_soup.find("li", class_='arrow next')

    if next_button_tag is not None:  # if there is more one page of auction listings
        next_button_enabled = next_button_tag.find("button", attrs={'disabled': False})

        while next_button_enabled:
            next_button = await page.querySelectorAll("li.arrow.next")
            await next_button[0].click()
            await page.waitFor(1000)

            curr_html = await get_html(page, "")
            curr_soup = BeautifulSoup(curr_html, "html.parser")
            soups.append(curr_soup)

            next_button_tag = curr_soup.find("li", class_='arrow next')
            next_button_enabled = next_button_tag.find("button", attrs={'disabled': False})

    await browser.close()
    return soups


def get_auction_results(soups):
    data = []

    for soup in soups[::-1]:  # pages sorted in decreasing date order
        cars = soup.select("li.auction-item")

        for car in cars[::-1]:  # data in decreasing date order
            auction_finished = car.select_one("li.ended")

            if auction_finished:
                sold_at_auction = auction_finished.text.startswith("Sold for")

                if sold_at_auction:
                    price = int(car.select_one("span.bid-value").text[1:].replace(',', ''))
                    end_date_str = car.select_one("p.auction-loc").text.split(' ')[1].split('/')
                    end_date_str[-1] = '20' + end_date_str[-1]
                    end_date_str[0], end_date_str[1] = end_date_str[1], end_date_str[0]
                    data.append([[int(x) for x in end_date_str[::-1]], price])

    return data


# TODO: finish
def invalid_input(soup):
    print(soup.select_one("p.no-results"))


async def car_scraper(link):
    soups = await get_all_soups(link)
    return get_auction_results(soups)


if __name__ == '__main__':
    car_auction = "https://carsandbids.com/search/nissan/350z"
    out = asyncio.run(car_scraper(car_auction))
    for auc in out:
        print(auc)
    print(len(out))
