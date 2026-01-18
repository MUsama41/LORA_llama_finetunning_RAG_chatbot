import requests
from bs4 import BeautifulSoup
import json
import os

class WebScraper:
    def __init__(self, url):
        self.url = url
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

    def fetch_page(self):
        response = requests.get(self.url, headers=self.headers)
        if response.status_code == 200:
            return response.text
        raise Exception(f"Failed to fetch page, status code: {response.status_code}")

    def parse_data(self, html):
        soup = BeautifulSoup(html, "html.parser")
        content_div = soup.find("div", class_="u-layout-grid__main")
        if not content_div:
            raise Exception("Could not locate the main content section.")

        paragraphs = content_div.find_all("p")
        return "\n\n".join(p.get_text(strip=True) for p in paragraphs)

    def save_to_file(self, data, filename="data/parsed_regulation.json"):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as file:
            json.dump({"section_1024.17": data}, file, indent=4)

    def run(self):
        try:
            html_content = self.fetch_page()
            parsed_text = self.parse_data(html_content)
            self.save_to_file(parsed_text)
            return parsed_text
        except Exception as e:
            print(f"Error during scraping: {e}")
            return None

if __name__ == "__main__":
    URL = "https://www.consumerfinance.gov/rules-policy/regulations/1024/17/#d"
    scraper = WebScraper(URL)
    scraper.run()
