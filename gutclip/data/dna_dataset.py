import os
import csv
import torch
from torch.utils.data import Dataset
from typing import Optional, Dict, List


class DNABERTEmbeddingDataset(Dataset):
    """
    智能映射版 DNA Dataset
    自动扫描 dna_dir，建立“清洗后的 ID”到真实文件路径的映射，解决 CSV 与文件名后缀不一致的问题。
    """

    def __init__(
        self,
        meta_csv: str,
        dna_dir: str,
        dna_ext: str = ".pt",
        max_genes: Optional[int] = None,
        max_genes_mode: str = "random",
        *,
        split: str = "train",  # train | val | test
        max_chunks: Optional[int] = 1024,
    ):
        super().__init__()
        self.dna_dir = dna_dir
        self.dna_ext = dna_ext
        self.max_genes = max_genes
        self.max_genes_mode = (max_genes_mode or "random").lower()
        self.split = (split or "train").lower()
        self.max_chunks = max_chunks
        if self.max_genes_mode not in {"random", "head", "none"}:
            raise ValueError(
                f"Unsupported max_genes_mode={max_genes_mode}. "
                "Expected one of: random, head, none."
            )

        # 1) 读取 CSV 中的 ID（保持原样），再清洗一份用于内部匹配
        raw_ids: List[str] = []
        if meta_csv and os.path.exists(meta_csv):
            with open(meta_csv, "r") as f:
                reader = csv.DictReader(f)
                key = None
                if reader.fieldnames:
                    for cand in ["sample_id", "sid", "run_accession", "id", "Sample"]:
                        if cand in reader.fieldnames:
                            key = cand
                            break
                    if key is None:
                        key = reader.fieldnames[0]
                if key:
                    for row in reader:
                        raw_ids.append(str(row[key]).strip())
        self.sample_ids_raw = raw_ids
        self.sample_ids = [self._normalize_filename(s) for s in raw_ids]

        # 2) 扫描目录建立清洗 ID -> 真实路径映射
        self.id_to_path: Dict[str, str] = {}
        if os.path.exists(self.dna_dir):
            print(f"[INFO] Scanning DNA directory: {self.dna_dir}")
            all_files = [f for f in os.listdir(self.dna_dir) if f.endswith(self.dna_ext)]
            for fname in all_files:
                full_path = os.path.join(self.dna_dir, fname)
                clean_id = self._normalize_filename(fname)
                self.id_to_path[clean_id] = full_path
                simple_stem = fname[: -len(self.dna_ext)]
                if simple_stem != clean_id:
                    self.id_to_path[simple_stem] = full_path
            print(f"[INFO] Indexed {len(self.id_to_path)} DNA files.")
        else:
            print(f"[ERROR] DNA directory not found: {self.dna_dir}")

    def __len__(self):
        return len(self.sample_ids)

    def _load_tensor(self, path: str) -> torch.Tensor:
        if path.endswith(".pt"):
            if not os.path.exists(path):
                raise FileNotFoundError(f"DNA tensor file missing: {path}")
            if os.path.getsize(path) == 0:
                raise EOFError(f"DNA tensor file is empty: {path}")
            try:
                return torch.load(path, map_location="cpu")  # (N, 768)
            except EOFError as e:
                raise EOFError(f"Failed to load DNA tensor (EOF/corrupt): {path}") from e
        raise ValueError(f"Unsupported DNA ext: {path}")

    def __getitem__(self, idx):
        sid_clean = self.sample_ids[idx]
        path = self.id_to_path.get(sid_clean)
        if path is None:
            # 再清洗一次尝试匹配
            sid_cleaner = self._normalize_filename(sid_clean)
            path = self.id_to_path.get(sid_cleaner)
        if path is None:
            examples = list(self.id_to_path.keys())[:3]
            raise FileNotFoundError(
                f"DNA file for ID '{sid_clean}' not found in {self.dna_dir}. "
                f"Examples of detected IDs: {examples}"
            )

        try:
            dna = self._load_tensor(path).float()
        except Exception as e:
            raise RuntimeError(f"Failed to load DNA tensor for sample_id={sid_clean} at {path}") from e

        # ---- optional gene-level cap (legacy) ----
        if self.max_genes and dna.size(0) > self.max_genes:
            if self.max_genes_mode == "random":
                sel = torch.randperm(dna.size(0))[: self.max_genes]
                dna = dna[sel]
            elif self.max_genes_mode == "head":
                dna = dna[: self.max_genes]
            elif self.max_genes_mode == "none":
                pass

        # ---- chunk-level cap for student conditioning ----
        if self.max_chunks and dna.size(0) > self.max_chunks:
            if self.split == "train":
                sel = torch.randperm(dna.size(0))[: self.max_chunks]
                dna = dna[sel]
            else:
                dna = dna[: self.max_chunks]

        return {"sample_id": sid_clean, "embedding": dna}

    @staticmethod
    def _normalize_filename(name: str) -> str:
        """
        循环剥离常见后缀，处理诸如 sample.rmhost.fq.pt 的情况。
        """
        s = str(name).strip()
        suffixes = [
            ".pt",
            ".rmhost.fq",
            ".metaphlan.out",
            ".fastq.gz",
            ".fastq",
            ".fq",
            "_dna",
        ]
        while True:
            original = s
            for suf in suffixes:
                if s.endswith(suf):
                    s = s[: -len(suf)]
            if s == original:
                break
        return s
