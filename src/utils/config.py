"""
Configuration management for the Telco Troubleshooting SLM project.
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "Qwen/Qwen3-32B"
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    attn_implementation: str = "flash_attention_2"
    max_seq_length: int = 4096


@dataclass
class TrainingConfig:
    """Training configuration."""
    output_dir: str = "./models/finetuned/qwen3-32b-sft"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 100
    evaluation_strategy: str = "steps"
    eval_steps: int = 50


@dataclass
class GRPOConfig:
    """GRPO training configuration."""
    output_dir: str = "./models/finetuned/qwen3-32b-grpo"
    num_generations: int = 4
    max_completion_length: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    beta: float = 0.05  # KL penalty coefficient


@dataclass
class InferenceConfig:
    """Inference configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    tensor_parallel_size: int = 2
    max_model_len: int = 4096
    model_path: str = "./models/finetuned/qwen3-32b-grpo"


@dataclass
class ProjectConfig:
    """Main project configuration."""
    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    raw_data_dir: Path = field(default_factory=lambda: Path("./data/raw"))
    processed_data_dir: Path = field(default_factory=lambda: Path("./data/processed"))
    model_dir: Path = field(default_factory=lambda: Path("./models"))
    
    # Sub-configs
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    # Environment
    huggingface_token: Optional[str] = field(
        default_factory=lambda: os.getenv("HUGGING_FACE_HUB_TOKEN")
    )
    wandb_key: Optional[str] = field(
        default_factory=lambda: os.getenv("WANDB_API_KEY")
    )
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        for dir_path in [self.data_dir, self.raw_data_dir, self.processed_data_dir, self.model_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Optional[str] = None) -> ProjectConfig:
    """Load configuration from YAML file or use defaults."""
    import yaml
    
    config = ProjectConfig()
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Update config from YAML
        if 'model' in yaml_config:
            for key, value in yaml_config['model'].items():
                if hasattr(config.model, key):
                    setattr(config.model, key, value)
        
        if 'training' in yaml_config:
            for key, value in yaml_config['training'].items():
                if hasattr(config.training, key):
                    setattr(config.training, key, value)
    
    return config
