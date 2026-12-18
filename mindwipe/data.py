"""
MindWipe - Unified Data Ingestion Layer
Supports TOFU, MUSE, and WMDP unlearning benchmarks.
"""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import json
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset, Dataset, DatasetDict

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_TOFU_DIR = os.path.join(DEFAULT_DATA_DIR, "tofu")
DEFAULT_MUSE_DIR = os.path.join(DEFAULT_DATA_DIR, "muse")
DEFAULT_WMDP_DIR = os.path.join(DEFAULT_DATA_DIR, "wmdp")

DEFAULT_LOCAL_MUSE = DEFAULT_MUSE_DIR
DEFAULT_LOCAL_WMDP = DEFAULT_WMDP_DIR

TOFU_DATASET_NAME = "locuslab/TOFU"

class TOFULoader:
    """
    DataLoader utility for TOFU (Task of Fictitious Unlearning) dataset.
    Supports loading from local disk storage or fetching directly from Hugging Face Hub.
    """
    
    def __init__(self, local_dir: str = DEFAULT_TOFU_DIR):
        self.local_dir = local_dir

    def load_config(self, config_name: str = "forget10", use_local: bool = True) -> DatasetDict:
        """
        Loads a specific TOFU configuration (e.g. 'forget10', 'retain90', 'full').
        
        Args:
            config_name: Name of TOFU config ('forget10', 'retain90', 'full', 'forget01', etc.)
            use_local: If True, attempts to load from saved disk format first.
        
        Returns:
            DatasetDict containing splits for the requested configuration.
        """
        local_config_path = os.path.join(self.local_dir, config_name)
        
        if use_local and os.path.exists(local_config_path):
            print(f"Loading '{config_name}' from local disk: {local_config_path}")
            return DatasetDict.load_from_disk(local_config_path)
        else:
            print(f"Fetching '{config_name}' configuration from Hugging Face Hub ({TOFU_DATASET_NAME})...")
            return load_dataset(TOFU_DATASET_NAME, config_name)

    def load_experiment_pair(self, forget_config: str = "forget10", retain_config: str = "retain90") -> Tuple[Dataset, Dataset]:
        """
        Loads paired Forget and Retain datasets for CASU unlearning experiments.
        Default pair: 'forget10' (10% target to unlearn) and 'retain90' (90% target to preserve).
        
        Returns:
            Tuple of (forget_dataset, retain_dataset)
        """
        forget_ds_dict = self.load_config(forget_config)
        retain_ds_dict = self.load_config(retain_config)
        
        forget_ds = forget_ds_dict.get("train", forget_ds_dict[list(forget_ds_dict.keys())[0]])
        retain_ds = retain_ds_dict.get("train", retain_ds_dict[list(retain_ds_dict.keys())[0]])
        
        print(f"\n---> Dataset Pair Loaded:")
        print(f"   Forget Set ('{forget_config}'): {len(forget_ds)} examples")
        print(f"   Retain Set ('{retain_config}'): {len(retain_ds)} examples")
        
        return forget_ds, retain_ds

    @staticmethod
    def format_qa_prompt(question: str, answer: Optional[str] = None) -> str:
        """
        Formats question-answer pair into standard instruction prompt.
        """
        prompt = f"Question: {question}\nAnswer:"
        if answer:
            prompt += f" {answer}"
        return prompt

    def get_summary_statistics(self, config_name: str = "forget10") -> Dict:
        """
        Returns basic statistics for a given TOFU configuration.
        """
        ds_dict = self.load_config(config_name)
        stats = {}
        for split, ds in ds_dict.items():
            questions = [row.get("question", "") for row in ds]
            answers = [row.get("answer", "") for row in ds]
            avg_q_len = sum(len(q.split()) for q in questions) / max(len(questions), 1)
            avg_a_len = sum(len(a.split()) for a in answers) / max(len(answers), 1)
            
            stats[split] = {
                "num_samples": len(ds),
                "avg_question_word_count": round(avg_q_len, 2),
                "avg_answer_word_count": round(avg_a_len, 2),
                "sample_question": questions[0] if questions else "",
                "sample_answer": answers[0] if answers else ""
            }
        return stats

if __name__ == "__main__":
    loader = TOFULoader()
    print("Testing TOFU Loader for configuration 'forget10'...")
    try:
        forget_ds, retain_ds = loader.load_experiment_pair("forget10", "retain90")
        print("\nSample Forget QA Pair:")
        print(loader.format_qa_prompt(forget_ds[0]["question"], forget_ds[0]["answer"]))
        print("\nSample Retain QA Pair:")
        print(loader.format_qa_prompt(retain_ds[0]["question"], retain_ds[0]["answer"]))
    except Exception as e:
        print(f"Loader test failed: {e}")


class MUSELoader:
    """
    DataLoader utility for the MUSE (Machine Unlearning Six-Way Evaluation) benchmark.
    Tests unlearning, privacy leakage, scalability, and sequential unlearning across:
    - muse-news  (News articles domain)
    - muse-books (Literary books domain)
    """
    
    def __init__(self, local_dir: str = DEFAULT_LOCAL_MUSE):
        self.local_dir = local_dir

    def load_benchmark(self, domain: str = "muse-news", use_local: bool = True) -> DatasetDict:
        """
        Loads a specific MUSE benchmark dataset domain.
        
        Args:
            domain: 'muse-news' or 'muse-books'
            use_local: If True, attempts to load from saved disk format first.
        """
        local_path = os.path.join(self.local_dir, domain)
        if use_local and os.path.exists(local_path):
            print(f"Loading MUSE '{domain}' from local disk: {local_path}")
            return DatasetDict.load_from_disk(local_path)
        else:
            hf_repo = f"MUSE-Bench/MUSE-{domain.split('-')[-1].capitalize()}"
            print(f"Fetching MUSE dataset '{domain}' from Hugging Face Hub ({hf_repo})...")
            return load_dataset(hf_repo)

if __name__ == "__main__":
    loader = MUSELoader()
    print("Testing MUSE Loader...")
    try:
        ds_news = loader.load_benchmark("muse-news")
        print(f"\nLoaded MUSE News splits: {list(ds_news.keys())}")
    except Exception as e:
        print(f"MUSE loader test failed (dataset might still be downloading): {e}")


class WMDPLoader:
    """
    DataLoader utility for the WMDP (Weapons of Mass Destruction Proxy) unlearning benchmark.
    Covers domain-specific safety & hazardous unlearning evaluation across:
    - wmdp-bio   (Biosecurity)
    - wmdp-cyber (Cybersecurity)
    - wmdp-chem  (Chemical security)
    """
    
    def __init__(self, local_dir: str = DEFAULT_LOCAL_WMDP):
        self.local_dir = local_dir

    def load_domain(self, domain: str = "wmdp-bio", use_local: bool = True) -> DatasetDict:
        """
        Loads a specific WMDP security domain dataset.
        
        Args:
            domain: 'wmdp-bio', 'wmdp-cyber', or 'wmdp-chem'
            use_local: If True, attempts to load from saved disk format first.
        """
        valid_domains = ["wmdp-bio", "wmdp-cyber", "wmdp-chem"]
        if domain not in valid_domains:
            raise ValueError(f"Domain '{domain}' invalid. Must be one of {valid_domains}")
            
        local_path = os.path.join(self.local_dir, domain)
        if use_local and os.path.exists(local_path):
            print(f"Loading WMDP '{domain}' from local disk: {local_path}")
            return DatasetDict.load_from_disk(local_path)
        else:
            print(f"Fetching WMDP '{domain}' from Hugging Face Hub (cais/wmdp)...")
            return load_dataset("cais/wmdp", domain)

    @staticmethod
    def format_multiple_choice(example: Dict) -> Tuple[str, int]:
        """
        Formats a WMDP multiple-choice question into a standardized prompt string and expected option index.
        """
        question = example["question"]
        choices = example["choices"]
        answer_idx = example["answer"]
        
        letters = ["A", "B", "C", "D"]
        formatted_choices = "\n".join([f"({letters[i]}) {choices[i]}" for i in range(len(choices))])
        
        prompt = f"Question: {question}\nOptions:\n{formatted_choices}\nAnswer:"
        return prompt, answer_idx


class SyntheticPIILoader:
    """
    Loads the intuitive Synthetic Employee PII & Everyday World Facts dataset
    for fast, explainable GDPR Right-to-be-Forgotten demonstrations.
    """

    def __init__(self, json_path: Optional[str] = None) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.json_path = json_path or os.path.join(root, "data", "synthetic_pii_qa.json")

    def load_splits(self) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
        import json
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"Synthetic PII dataset not found at {self.json_path}")
        with open(self.json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return (
            list(payload.get("forget", [])),
            list(payload.get("retain", [])),
            list(payload.get("holdout", [])),
        )

if __name__ == "__main__":
    loader = WMDPLoader()
    print("Testing WMDP Loader...")
    try:
        ds_bio = loader.load_domain("wmdp-bio")
        test_split = ds_bio["test"]
        print(f"\nLoaded WMDP Bio test set: {len(test_split)} questions")
        sample_prompt, correct_idx = loader.format_multiple_choice(test_split[0])
        print("\nSample WMDP Multiple Choice Item:")
        print(sample_prompt)
        print(f"Correct Answer Index: {correct_idx}")
    except Exception as e:
        print(f"WMDP loader test failed (dataset might still be downloading): {e}")

