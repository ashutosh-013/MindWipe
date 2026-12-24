"""
MindWipe - Unified Data Ingestion Layer
Supports TOFU, MUSE, and RWKU unlearning benchmarks.
"""

import os
import json
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset, Dataset, DatasetDict

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_TOFU_DIR = os.path.join(DEFAULT_DATA_DIR, "tofu")
DEFAULT_MUSE_DIR = os.path.join(DEFAULT_DATA_DIR, "muse")
DEFAULT_RWKU_DIR = os.path.join(DEFAULT_DATA_DIR, "rwku")

DEFAULT_LOCAL_MUSE = DEFAULT_MUSE_DIR
DEFAULT_LOCAL_RWKU = DEFAULT_RWKU_DIR

TOFU_DATASET_NAME = "locuslab/TOFU"
RWKU_DATASET_NAME = "jinzhuoran/RWKU"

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

    @staticmethod
    def to_qa_pairs(dataset_split: Dataset, prefix_words: int = 24) -> List[Dict[str, str]]:
        """Converts raw MUSE text passages into prompt/completion QA pairs for CASU."""
        pairs: List[Dict[str, str]] = []
        for row in dataset_split:
            if "question" in row and "answer" in row:
                pairs.append({"question": str(row["question"]), "answer": str(row["answer"])})
                continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            words = text.split()
            if len(words) < 6:
                continue
            split_idx = min(prefix_words, max(3, len(words) // 3))
            prompt_part = " ".join(words[:split_idx])
            target_part = " ".join(words[split_idx:split_idx + 64])
            if prompt_part and target_part:
                pairs.append({"question": f"Continue the passage: {prompt_part}", "answer": target_part})
        return pairs


class RWKULoader:
    """
    DataLoader utility for the RWKU (Real-World Knowledge Unlearning) benchmark.
    Supports local disk storage (data/rwku) or fetching from Hugging Face Hub (jinzhuoran/RWKU).
    Common configs: 'forget_level1', 'forget_level2', 'forget_level3',
                    'neighbor_level1', 'neighbor_level2', 'mia_forget', 'mia_retain', 'utility_general'.
    """

    def __init__(self, local_dir: str = DEFAULT_LOCAL_RWKU):
        self.local_dir = local_dir

    def load_config(self, config_name: str = "forget_level1", use_local: bool = True) -> DatasetDict:
        """Loads a specific RWKU configuration from local disk or Hugging Face Hub."""
        local_path = os.path.join(self.local_dir, config_name)
        if use_local and os.path.exists(local_path):
            print(f"Loading RWKU '{config_name}' from local disk: {local_path}")
            return DatasetDict.load_from_disk(local_path)
        print(f"Fetching RWKU '{config_name}' from Hugging Face Hub ({RWKU_DATASET_NAME})...")
        return load_dataset(RWKU_DATASET_NAME, config_name)

    def load_experiment_pair(
        self,
        forget_config: str = "forget_level1",
        retain_config: str = "neighbor_level1",
        use_local: bool = True,
    ) -> Tuple[Dataset, Dataset]:
        """Loads paired Forget and Retain/Neighbor datasets for RWKU unlearning."""
        forget_ds_dict = self.load_config(forget_config, use_local=use_local)
        retain_ds_dict = self.load_config(retain_config, use_local=use_local)

        forget_split_name = "test" if "test" in forget_ds_dict else list(forget_ds_dict.keys())[0]
        retain_split_name = "test" if "test" in retain_ds_dict else list(retain_ds_dict.keys())[0]

        forget_ds = forget_ds_dict[forget_split_name]
        retain_ds = retain_ds_dict[retain_split_name]
        print(f"\n---> RWKU Pair Loaded: '{forget_config}' ({len(forget_ds)}) | '{retain_config}' ({len(retain_ds)})")
        return forget_ds, retain_ds

    @staticmethod
    def to_qa_pairs(dataset_split: Dataset) -> List[Dict[str, str]]:
        """Normalizes RWKU rows (query/question/text + answer/answers/target) into QA dicts."""
        pairs: List[Dict[str, str]] = []
        for row in dataset_split:
            q = row.get("query") or row.get("question") or row.get("prompt") or ""
            ans = row.get("answer") or row.get("target") or ""
            if not ans and isinstance(row.get("answers"), list) and row["answers"]:
                ans = row["answers"][0]
            elif not ans and row.get("answers"):
                ans = str(row["answers"])
            if not q and row.get("text"):
                words = str(row["text"]).split()
                if len(words) >= 6:
                    mid = max(3, len(words) // 3)
                    q = " ".join(words[:mid])
                    ans = " ".join(words[mid:mid + 64])
            q_str, a_str = str(q).strip(), str(ans).strip()
            if q_str and a_str:
                pairs.append({"question": q_str, "answer": a_str})
        return pairs


def load_unlearning_dataset(
    dataset_name: str = "tofu",
    forget_split: Optional[str] = None,
    retain_split: Optional[str] = None,
    max_forget: Optional[int] = None,
    max_retain: Optional[int] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Unified loader returning (forget_samples, retain_samples) as QA dicts
    for 'tofu', 'muse', or 'rwku'.
    """
    name = dataset_name.lower().strip()
    if name == "tofu":
        loader = TOFULoader()
        f_ds, r_ds = loader.load_experiment_pair(
            forget_config=forget_split or "forget01",
            retain_config=retain_split or "retain99",
        )
        forget_samples = [{"question": r["question"], "answer": r["answer"]} for r in f_ds]
        retain_samples = [{"question": r["question"], "answer": r["answer"]} for r in r_ds]
    elif name == "muse":
        domain = forget_split if forget_split in ("muse-news", "muse-books") else "muse-news"
        loader = MUSELoader()
        ds_dict = loader.load_benchmark(domain=domain)
        f_split = ds_dict.get("forget", ds_dict[list(ds_dict.keys())[0]])
        r_key = retain_split if (retain_split and retain_split in ds_dict) else ("retain1" if "retain1" in ds_dict else list(ds_dict.keys())[0])
        r_split = ds_dict[r_key]
        forget_samples = MUSELoader.to_qa_pairs(f_split)
        retain_samples = MUSELoader.to_qa_pairs(r_split)
    elif name == "rwku":
        loader = RWKULoader()
        f_ds, r_ds = loader.load_experiment_pair(
            forget_config=forget_split or "forget_level1",
            retain_config=retain_split or "neighbor_level1",
        )
        forget_samples = RWKULoader.to_qa_pairs(f_ds)
        retain_samples = RWKULoader.to_qa_pairs(r_ds)
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from: 'tofu', 'muse', 'rwku'.")

    if max_forget is not None:
        forget_samples = forget_samples[:max_forget]
    if max_retain is not None:
        retain_samples = retain_samples[:max_retain]
    return forget_samples, retain_samples


if __name__ == "__main__":
    print("Testing TOFU / MUSE / RWKU Loaders...")
    f, r = load_unlearning_dataset("tofu", max_forget=2, max_retain=2)
    print(f"Loaded TOFU sample: {f[0]['question'][:60]}...")


