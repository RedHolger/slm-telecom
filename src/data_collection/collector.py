"""
Document collectors for telecom specifications.
"""

import requests
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from datetime import datetime
import time

from src.utils.logging import get_logger

logger = get_logger("data_collection")


@dataclass
class DocumentMetadata:
    """Metadata for a downloaded document."""
    title: str
    source: str
    url: str
    local_path: Path
    download_date: datetime
    file_size: int
    document_type: str


class TelecomDocumentCollector:
    """Collector for telecom specification documents."""
    
    def __init__(self, output_dir: str = "./data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Rate limiting
        self.request_delay = 1.0  # seconds between requests
        self.last_request_time = 0
        
        # Session for connection reuse
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "TelecomResearch/1.0 (Academic Research)"
        })
    
    def _rate_limit(self):
        """Implement rate limiting."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self.last_request_time = time.time()
    
    def download_3gpp_specs(
        self,
        spec_series: List[str],
        releases: Optional[List[str]] = None
    ) -> List[DocumentMetadata]:
        """
        Download 3GPP specifications.
        
        Args:
            spec_series: List of specification series (e.g., ["23", "36", "38"])
            releases: Optional list of releases to download (e.g., ["Rel-18", "Rel-17"])
        
        Returns:
            List of downloaded document metadata
        """
        downloaded = []
        
        base_url = "https://www.3gpp.org/ftp/Specs/archive/"
        
        for series in spec_series:
            series_dir = self.output_dir / "3gpp" / f"series_{series}"
            series_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Downloading 3GPP series {series}")
            
            # Note: Actual 3GPP download logic would require
            # parsing the FTP directory structure
            # This is a simplified example
            
            try:
                # List available specs in the series
                specs = self._list_3gpp_specs(series)
                
                for spec_id in specs:
                    spec_url = f"{base_url}{series}_series/{spec_id}/"
                    local_path = series_dir / f"{spec_id}.zip"
                    
                    if local_path.exists():
                        logger.debug(f"Skipping {spec_id} (already downloaded)")
                        continue
                    
                    self._rate_limit()
                    
                    try:
                        response = self.session.get(spec_url, timeout=30)
                        response.raise_for_status()
                        
                        local_path.write_bytes(response.content)
                        
                        metadata = DocumentMetadata(
                            title=f"3GPP TS {series}.{spec_id}",
                            source="3gpp",
                            url=spec_url,
                            local_path=local_path,
                            download_date=datetime.now(),
                            file_size=len(response.content),
                            document_type="specification"
                        )
                        downloaded.append(metadata)
                        
                        logger.info(f"Downloaded: {spec_id}")
                    
                    except requests.RequestException as e:
                        logger.error(f"Failed to download {spec_id}: {e}")
            
            except Exception as e:
                logger.error(f"Failed to process series {series}: {e}")
        
        return downloaded
    
    def _list_3gpp_specs(self, series: str) -> List[str]:
        """List available specifications in a series."""
        # This would need to parse the 3GPP FTP directory
        # For now, return common spec IDs for demonstration
        common_specs = {
            "23": ["23501", "23502", "23228", "23401"],
            "36": ["36300", "36304", "36306", "36331"],
            "38": ["38300", "38304", "38306", "38331"],
        }
        return common_specs.get(series, [])
    
    def download_tmforum_docs(
        self,
        categories: Optional[List[str]] = None
    ) -> List[DocumentMetadata]:
        """
        Download TM Forum documentation.
        
        Note: TM Forum docs may require membership.
        This is a placeholder for the actual implementation.
        """
        downloaded = []
        
        if categories is None:
            categories = ["open_apis", "etom", "sid"]
        
        tmforum_dir = self.output_dir / "tmforum"
        tmforum_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("TM Forum download requires membership access")
        logger.info("Please manually download documents and place in:")
        logger.info(f"  {tmforum_dir}")
        
        # Check for manually placed documents
        for doc_file in tmforum_dir.glob("*.*"):
            metadata = DocumentMetadata(
                title=doc_file.stem,
                source="tmforum",
                url="manual",
                local_path=doc_file,
                download_date=datetime.fromtimestamp(doc_file.stat().st_mtime),
                file_size=doc_file.stat().st_size,
                document_type="documentation"
            )
            downloaded.append(metadata)
        
        return downloaded
    
    def download_all(
        self,
        spec_series: Optional[List[str]] = None,
        tmforum_categories: Optional[List[str]] = None
    ) -> List[DocumentMetadata]:
        """Download all available documents."""
        all_downloaded = []
        
        if spec_series is None:
            spec_series = ["23", "36", "38"]
        
        # Download 3GPP specs
        logger.info("Downloading 3GPP specifications...")
        gpp_docs = self.download_3gpp_specs(spec_series)
        all_downloaded.extend(gpp_docs)
        
        # Download TM Forum docs
        logger.info("Checking TM Forum documentation...")
        tmforum_docs = self.download_tmforum_docs(tmforum_categories)
        all_downloaded.extend(tmforum_docs)
        
        logger.info(f"Total documents downloaded: {len(all_downloaded)}")
        
        return all_downloaded
