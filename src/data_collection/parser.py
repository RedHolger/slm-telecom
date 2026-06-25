"""
Document parsers for extracting content from telecom specifications.
"""

import re
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from src.utils.logging import get_logger

logger = get_logger("data_collection")


class DocumentType(Enum):
    """Document type enumeration."""
    SPECIFICATION = "specification"
    TECHNICAL_REPORT = "technical_report"
    DOCUMENTATION = "documentation"
    UNKNOWN = "unknown"


@dataclass
class ParsedSection:
    """A parsed section from a document."""
    title: str
    content: str
    section_number: str
    subsections: List['ParsedSection']
    document_type: DocumentType


class DocumentParser:
    """Parser for telecom specification documents."""
    
    def __init__(self):
        # Common patterns for telecom documents
        self.section_patterns = [
            r'^(\d+(?:\.\d+)*)\s+(.+)$',  # "1.2.3 Section Title"
            r'^(\d+(?:\.\d+)*)\.\s+(.+)$',  # "1.2.3. Section Title"
            r'^(\d+(?:\.\d+)*)\s{2,}(.+)$',  # "1.2.3  Section Title"
        ]
        
        self.terminology = {
            "RAN": "Radio Access Network",
            "EPC": "Evolved Packet Core",
            "NR": "New Radio",
            "LTE": "Long Term Evolution",
            "MME": "Mobility Management Entity",
            "SGW": "Serving Gateway",
            "PGW": "PDN Gateway",
            "eNodeB": "Evolved Node B",
            "gNodeB": "Next Generation Node B",
        }
    
    def parse_document(self, file_path: Path) -> Dict:
        """
        Parse a document and extract structured content.
        
        Args:
            file_path: Path to the document file
        
        Returns:
            Parsed document dictionary
        """
        logger.info(f"Parsing document: {file_path}")
        
        # Determine file type and parse accordingly
        suffix = file_path.suffix.lower()
        
        if suffix == ".pdf":
            content = self._parse_pdf(file_path)
        elif suffix in [".html", ".htm"]:
            content = self._parse_html(file_path)
        elif suffix == ".txt":
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        else:
            logger.warning(f"Unsupported file type: {suffix}")
            return {}
        
        # Extract structure
        parsed = self._extract_structure(content, file_path)
        
        return parsed
    
    def _parse_pdf(self, file_path: Path) -> str:
        """Parse PDF file."""
        try:
            import pymupdf  # PyMuPDF
            
            doc = pymupdf.open(str(file_path))
            text_parts = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                text_parts.append(text)
            
            doc.close()
            return "\n".join(text_parts)
        
        except ImportError:
            logger.error("pymupdf not installed. Run: pip install pymupdf")
            return ""
        except Exception as e:
            logger.error(f"Failed to parse PDF: {e}")
            return ""
    
    def _parse_html(self, file_path: Path) -> str:
        """Parse HTML file."""
        try:
            from bs4 import BeautifulSoup
            
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            soup = BeautifulSoup(content, "html.parser")
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text(separator="\n", strip=True)
            
            # Clean up whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            return "\n".join(lines)
        
        except ImportError:
            logger.error("beautifulsoup4 not installed. Run: pip install beautifulsoup4")
            return ""
        except Exception as e:
            logger.error(f"Failed to parse HTML: {e}")
            return ""
    
    def _extract_structure(self, content: str, file_path: Path) -> Dict:
        """Extract document structure from content."""
        lines = content.split("\n")
        
        sections = []
        current_section = None
        
        for line in lines:
            # Check if line is a section header
            section_match = self._match_section_header(line)
            
            if section_match:
                section_number, section_title = section_match
                
                new_section = ParsedSection(
                    title=section_title,
                    content="",
                    section_number=section_number,
                    subsections=[],
                    document_type=self._detect_document_type(content)
                )
                
                if current_section:
                    sections.append(current_section)
                
                current_section = new_section
            
            elif current_section:
                current_section.content += line + "\n"
        
        if current_section:
            sections.append(current_section)
        
        return {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "total_sections": len(sections),
            "sections": sections,
            "terminology": self._extract_terminology(content),
            "references": self._extract_references(content),
        }
    
    def _match_section_header(self, line: str) -> Optional[tuple]:
        """Match a section header line."""
        for pattern in self.section_patterns:
            match = re.match(pattern, line.strip())
            if match:
                return (match.group(1), match.group(2))
        return None
    
    def _detect_document_type(self, content: str) -> DocumentType:
        """Detect document type from content."""
        content_lower = content.lower()
        
        if "technical specification" in content_lower:
            return DocumentType.SPECIFICATION
        elif "technical report" in content_lower:
            return DocumentType.TECHNICAL_REPORT
        elif any(keyword in content_lower for keyword in ["api", "documentation", "guide"]):
            return DocumentType.DOCUMENTATION
        
        return DocumentType.UNKNOWN
    
    def _extract_terminology(self, content: str) -> Dict[str, str]:
        """Extract telecom terminology from content."""
        found_terms = {}
        
        for abbrev, full_name in self.terminology.items():
            if abbrev in content:
                found_terms[abbrev] = full_name
        
        return found_terms
    
    def _extract_references(self, content: str) -> List[str]:
        """Extract specification references from content."""
        # Pattern for 3GPP references like "TS 23.501" or "3GPP TS 38.331"
        ref_pattern = r'(?:TS|TR)\s+(\d{2}\.\d{3}(?:\.\d+)?)'
        references = re.findall(ref_pattern, content)
        
        return list(set(references))


class TroubleshootingExtractor:
    """Extract troubleshooting procedures from documents."""
    
    def __init__(self):
        # Common troubleshooting keywords
        self.troubleshooting_keywords = [
            "troubleshoot", "fault", "error", "failure", "issue",
            "problem", "diagnostic", "debug", "fix", "resolution",
            "remediation", "root cause", "analysis"
        ]
        
        # Action keywords
        self.action_keywords = [
            "check", "verify", "validate", "examine", "inspect",
            "configure", "modify", "update", "reset", "restart",
            "monitor", "log", "trace", "capture"
        ]
    
    def extract_troubleshooting_sections(
        self,
        parsed_doc: Dict
    ) -> List[Dict]:
        """
        Extract troubleshooting-related sections from a parsed document.
        
        Args:
            parsed_doc: Parsed document dictionary
        
        Returns:
            List of troubleshooting sections
        """
        troubleshooting_sections = []
        
        for section in parsed_doc.get("sections", []):
            section_text = section.content.lower()
            
            # Check if section contains troubleshooting content
            has_troubleshooting = any(
                keyword in section_text
                for keyword in self.troubleshooting_keywords
            )
            
            has_actions = any(
                keyword in section_text
                for keyword in self.action_keywords
            )
            
            if has_troubleshooting and has_actions:
                extracted = {
                    "title": section.title,
                    "section_number": section.section_number,
                    "content": section.content,
                    "procedures": self._extract_procedures(section.content),
                    "network_elements": self._extract_network_elements(section.content),
                    "severity": self._assess_severity(section.content),
                }
                troubleshooting_sections.append(extracted)
        
        return troubleshooting_sections
    
    def _extract_procedures(self, content: str) -> List[str]:
        """Extract troubleshooting procedures from content."""
        procedures = []
        
        lines = content.split("\n")
        current_procedure = []
        
        for line in lines:
            # Check if line looks like a procedure step
            if re.match(r'^\d+[\.\)]\s+', line.strip()):
                if current_procedure:
                    procedures.append(" ".join(current_procedure))
                current_procedure = [line.strip()]
            elif current_procedure and line.strip():
                current_procedure.append(line.strip())
        
        if current_procedure:
            procedures.append(" ".join(current_procedure))
        
        return procedures
    
    def _extract_network_elements(self, content: str) -> List[str]:
        """Extract network elements mentioned in content."""
        elements = []
        
        element_patterns = [
            r'\b(eNodeB|gNodeB|ENodeB|GNodeB)\b',
            r'\b(MME|SGW|PGW|HSS|PCRF)\b',
            r'\b(RNC|NodeB|BTS|BSC)\b',
            r'\b(NSSF|NEF|UDM|AUSF|PCF)\b',
        ]
        
        for pattern in element_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            elements.extend(matches)
        
        return list(set(elements))
    
    def _assess_severity(self, content: str) -> str:
        """Assess severity based on content."""
        content_lower = content.lower()
        
        # High severity indicators
        high_severity = [
            "critical", "emergency", "outage", "service down",
            "complete failure", "data loss"
        ]
        
        # Medium severity indicators
        medium_severity = [
            "degradation", "intermittent", "partial", "performance",
            "latency", "timeout"
        ]
        
        if any(indicator in content_lower for indicator in high_severity):
            return "HIGH"
        elif any(indicator in content_lower for indicator in medium_severity):
            return "MEDIUM"
        else:
            return "LOW"
