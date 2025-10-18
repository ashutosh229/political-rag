import asyncio
import aiohttp
import re
from typing import List, Dict, Optional
from datetime import datetime
from loguru import logger
from bs4 import BeautifulSoup
from scrapers.base_scraper import BaseScraper
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
import pdfplumber
from urllib.parse import urljoin


class GovernmentScraper(BaseScraper):
    def __init__(
        self,
        base_url: str = "https://indore.nic.in",
        pages: Optional[List[str]] = None,
    ):
        super().__init__()
        self.base_url = base_url
        self.pages = pages or [
            "/en/",
            "/en/about-district/whos-who/",
            "/en/past-notices/information/",
            "/en/district-officers-contact-directory/",
            "/en/eoffice/",
            "/en/public-utility-category/private-hospital/",
        ]
        self.headers = {
            "User-Agent": "Mozilla/5.0 (compatible; IndoreGovScraper/2.0; +https://github.com/SmartScraperBot)"
        }
        self.scrape_time = datetime.utcnow().isoformat()
        self.max_pdfs = 10  # configurable
        self._seen_pdfs = set()

    # Retry mechanism for unstable network connections
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
    )
    async def fetch_page_async(
        self, session: aiohttp.ClientSession, url: str
    ) -> Optional[str]:
        try:
            async with session.get(url, headers=self.headers, timeout=15) as response:
                response.raise_for_status()
                return await response.text()
        except Exception as e:
            logger.error(f"❌ Failed to fetch {url}: {e}")
            return None

    async def fetch_all_pages(self) -> List[Dict]:
        async with aiohttp.ClientSession() as session:
            tasks = [
                self.fetch_page_async(session, urljoin(self.base_url, page))
                for page in self.pages
            ]
            html_pages = await asyncio.gather(*tasks)
        return list(filter(None, html_pages))

    def extract_images(self, soup: BeautifulSoup, base_url: str) -> List[Dict]:
        """Extract images with URLs and alt text."""
        images = []
        for img in soup.find_all("img"):
            src = img.get("src")
            if not src:
                continue
            img_url = urljoin(base_url, src)
            alt_text = img.get("alt", "").strip()
            images.append({"url": img_url, "alt": alt_text})
        return images

    def extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract relevant internal and external links."""
        links = []
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, a["href"])
            text = a.get_text(strip=True)
            if re.search(r"(contact|notice|gov|policy|pdf|directory)", href, re.I):
                links.append({"url": href, "text": text})
        return links

    def extract_tables(self, soup: BeautifulSoup) -> List[List[str]]:
        """Extract table data (like contact directories)."""
        tables = []
        for table in soup.find_all("table"):
            rows = []
            for tr in table.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if cells:
                    rows.append(cells)
            if rows:
                tables.append(rows)
        return tables

    def extract_headings_and_lists(self, soup: BeautifulSoup) -> Dict[str, List[str]]:
        """Extract structured content (headings, bullet lists)."""
        headings = [
            h.get_text(strip=True) for h in soup.find_all(re.compile("^h[1-6]$"))
        ]
        lists = []
        for ul in soup.find_all("ul"):
            items = [li.get_text(strip=True) for li in ul.find_all("li")]
            if items:
                lists.append(items)
        return {"headings": headings, "lists": lists}

    def extract_content(self, html: str, url: str) -> Optional[Dict]:
        try:
            soup = BeautifulSoup(html, "html.parser")

            title = soup.find("h1") or soup.find("title")
            title_text = title.get_text(strip=True) if title else "Government Notice"

            main_content = (
                soup.find("main") or soup.find("div", {"class": "content"}) or soup
            )
            text_content = main_content.get_text(separator="\n", strip=True)
            text_content = re.sub(r"\s+", " ", text_content)

            if len(text_content) < 50:
                return None

            images = self.extract_images(soup, self.base_url)
            links = self.extract_links(soup, self.base_url)
            tables = self.extract_tables(soup)
            structured = self.extract_headings_and_lists(soup)

            source = self.create_source_dict(
                url=url,
                title=title_text,
                content=text_content,
                source_type="government",
                domain="indore.nic.in",
            )

            source["metadata"] = {
                "scraped_at": self.scrape_time,
                "content_length": len(text_content),
                "image_count": len(images),
                "link_count": len(links),
                "table_count": len(tables),
            }

            source["images"] = images
            source["links"] = links
            source["tables"] = tables
            source["structure"] = structured

            return source

        except Exception as e:
            logger.error(f"⚠️ Error parsing content from {url}: {e}")
            return None

    def extract_pdfs(self, html: str, base_url: str) -> List[Dict]:
        try:
            soup = BeautifulSoup(html, "html.parser")
            pdf_links = soup.find_all("a", href=re.compile(r"\.pdf$", re.I))
            pdf_sources = []

            for link in pdf_links[: self.max_pdfs]:
                pdf_url = urljoin(base_url, link.get("href", "").strip())
                if not pdf_url or hash(pdf_url) in self._seen_pdfs:
                    continue

                self._seen_pdfs.add(hash(pdf_url))
                pdf_title = link.get_text(strip=True) or "Government PDF Notice"

                text_preview = ""
                try:
                    with pdfplumber.open(pdf_url) as pdf:
                        pages = [p.extract_text() for p in pdf.pages[:1]]
                        text_preview = " ".join(filter(None, pages))[:500]
                except Exception:
                    text_preview = "PDF extraction not available."

                pdf_sources.append(
                    {
                        "url": pdf_url,
                        "title": pdf_title,
                        "content": text_preview,
                        "source_type": "government",
                        "domain": "indore.nic.in",
                        "metadata": {
                            "file_type": "pdf",
                            "scraped_at": self.scrape_time,
                        },
                    }
                )

            return pdf_sources
        except Exception as e:
            logger.error(f"⚠️ Error extracting PDFs: {e}")
            return []

    async def scrape(self) -> List[Dict]:
        logger.info("🏛️ Starting Enhanced Government Portal Scraping")
        all_sources = []

        try:
            html_pages = await self.fetch_all_pages()
            for idx, html in enumerate(html_pages):
                if not html:
                    continue
                url = urljoin(self.base_url, self.pages[idx])

                # Parse structured content
                content_data = self.extract_content(html, url)
                if content_data:
                    all_sources.append(content_data)

                # Extract PDFs
                pdf_sources = self.extract_pdfs(html, self.base_url)
                all_sources.extend(pdf_sources)

                await asyncio.sleep(1)  # polite delay
        except Exception as e:
            logger.error(f"❌ Critical scraping failure: {e}")

        logger.info(f"✅ Completed scraping. Total valid items: {len(all_sources)}")
        return all_sources
