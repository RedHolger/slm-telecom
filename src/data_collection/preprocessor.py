"""
Document preprocessing for creating training datasets.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from src.utils.logging import get_logger

logger = get_logger("data_collection")


@dataclass
class TrainingExample:
    """A single training example."""
    instruction: str
    input: str
    output: str
    metadata: Dict


class DocumentPreprocessor:
    """Preprocess documents into training format."""
    
    def __init__(self):
        self.max_length = 4096  # Maximum token length
    
    def preprocess_document(self, parsed_doc: Dict) -> List[TrainingExample]:
        """
        Preprocess a parsed document into training examples.
        
        Args:
            parsed_doc: Parsed document dictionary
        
        Returns:
            List of training examples
        """
        examples = []
        
        for section in parsed_doc.get("sections", []):
            # Extract troubleshooting sections
            if self._is_troubleshooting_section(section.content):
                example = self._create_troubleshooting_example(section, parsed_doc)
                if example:
                    examples.append(example)
        
        return examples
    
    def _is_troubleshooting_section(self, content: str) -> bool:
        """Check if section contains troubleshooting content."""
        troubleshooting_keywords = [
            "troubleshoot", "fault", "error", "failure",
            "diagnostic", "resolution", "remediation"
        ]
        
        content_lower = content.lower()
        return any(keyword in content_lower for keyword in troubleshooting_keywords)
    
    def _create_troubleshooting_example(
        self,
        section,
        parsed_doc: Dict
    ) -> Optional[TrainingExample]:
        """Create a training example from a troubleshooting section."""
        try:
            # Generate instruction based on section title
            instruction = f"Troubleshoot the following telecom issue: {section.title}"
            
            # Use section content as input
            input_text = section.content[:2000]  # Limit input length
            
            # Generate output format
            output = self._format_solution_output(section)
            
            return TrainingExample(
                instruction=instruction,
                input=input_text,
                output=output,
                metadata={
                    "source": parsed_doc.get("file_name", "unknown"),
                    "section_number": section.section_number,
                    "document_type": section.document_type.value,
                }
            )
        
        except Exception as e:
            logger.error(f"Failed to create training example: {e}")
            return None
    
    def _format_solution_output(self, section) -> str:
        """Format section content as a structured solution."""
        output_parts = [
            f"## Troubleshooting Plan",
            "",
            f"### Issue: {section.title}",
            "",
            "### Analysis",
            self._extract_analysis(section.content),
            "",
            "### Recommended Actions",
            self._extract_actions(section.content),
            "",
            "### Validation Steps",
            self._extract_validation_steps(section.content),
        ]
        
        return "\n".join(output_parts)
    
    def _extract_analysis(self, content: str) -> str:
        """Extract analysis from content."""
        # Simple extraction - would be more sophisticated in production
        lines = content.split("\n")
        analysis_lines = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ["cause", "reason", "because", "due to"]):
                analysis_lines.append(line.strip())
        
        if analysis_lines:
            return "\n".join(analysis_lines[:3])  # Limit to 3 lines
        
        return "Analysis based on documentation review."
    
    def _extract_actions(self, content: str) -> str:
        """Extract action items from content."""
        action_patterns = [
            r'(?:check|verify|validate|examine)\s+(.+)',
            r'(?:configure|modify|update|set)\s+(.+)',
            r'(?:reset|restart|reload)\s+(.+)',
        ]
        
        actions = []
        for pattern in action_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            actions.extend(matches[:2])  # Limit matches per pattern
        
        if actions:
            return "\n".join(f"- {action}" for action in actions[:5])
        
        return "- Review documentation for specific procedures"
    
    def _extract_validation_steps(self, content: str) -> str:
        """Extract validation steps from content."""
        validation_keywords = ["verify", "confirm", "check", "validate", "test"]
        
        lines = content.split("\n")
        validation_lines = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in validation_keywords):
                validation_lines.append(line.strip())
        
        if validation_lines:
            return "\n".join(validation_lines[:3])
        
        return "- Monitor system behavior after changes"
    
    def save_training_dataset(
        self,
        examples: List[TrainingExample],
        output_path: str,
        format: str = "jsonl"
    ):
        """Save training examples to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for example in examples:
                    data = {
                        "instruction": example.instruction,
                        "input": example.input,
                        "output": example.output,
                        "metadata": example.metadata,
                    }
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
        
        elif format == "json":
            data = [
                {
                    "instruction": ex.instruction,
                    "input": ex.input,
                    "output": ex.output,
                    "metadata": ex.metadata,
                }
                for ex in examples
            ]
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(examples)} examples to {output_path}")


class SyntheticDataGenerator:
    """Generate synthetic troubleshooting data."""
    
    def __init__(self):
        # Common troubleshooting scenarios
        self.scenarios = [
            {
                "issue": "Handover failure in LTE cells",
                "elements": ["eNodeB", "MME", "UE"],
                "symptoms": ["high handover failure rate", "radio link failure"],
                "actions": ["check neighbor cell configuration", "verify handover parameters"],
            },
            {
                "issue": "Core network overload",
                "elements": ["MME", "SGW", "PGW"],
                "symptoms": ["high CPU utilization", "connection timeouts"],
                "actions": ["check traffic patterns", "verify resource allocation"],
            },
            {
                "issue": "5G NR coverage gap",
                "elements": ["gNodeB", "AMF", "UPF"],
                "symptoms": ["low signal strength", "frequent reselection"],
                "actions": ["check antenna tilt", "verify power settings"],
            },
        ]
    
    def generate_examples(self, count: int = 100) -> List[TrainingExample]:
        """Generate synthetic training examples."""
        import random
        
        examples = []
        
        for _ in range(count):
            scenario = random.choice(self.scenarios)
            
            example = TrainingExample(
                instruction=f"Troubleshoot: {scenario['issue']}",
                input=f"Network elements: {', '.join(scenario['elements'])}\n"
                      f"Symptoms: {', '.join(scenario['symptoms'])}",
                output=self._generate_solution(scenario),
                metadata={"type": "synthetic", "scenario": scenario["issue"]},
            )
            examples.append(example)
        
        return examples
    
    def _generate_solution(self, scenario: Dict) -> str:
        """Generate a solution for a scenario."""
        return f"""## Troubleshooting Plan

### Issue: {scenario['issue']}

### Affected Elements
{', '.join(scenario['elements'])}

### Observed Symptoms
{chr(10).join(f'- {s}' for s in scenario['symptoms'])}

### Recommended Actions
{chr(10).join(f'- {a}' for a in scenario['actions'])}

### Validation
- Monitor KPIs after changes
- Verify issue resolution
- Document findings"""
