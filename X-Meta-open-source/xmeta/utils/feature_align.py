import pandas as pd
from ete3 import PhyloTree


def align_features_with_tree(df_features: pd.DataFrame, newick_path: str) -> pd.DataFrame:
    """
    Use the phylogenetic tree to reorder features like Phylo-Spec:
    - matched tree leaves first (tree order)
    - then remaining features in original column order
    """
    print(f"\n[Preprocess] Loading phylogenetic tree from: {newick_path}")
    tree = PhyloTree(newick_path, format=1)
    tree_leaves = [leaf.name for leaf in tree.iter_leaves() if leaf.name]
    matched = [col for col in tree_leaves if col in df_features.columns]
    remaining = [col for col in df_features.columns if col not in matched]
    ordered = matched + remaining
    df_aligned = df_features[ordered]
    print(f"[Preprocess] Original features: {df_features.shape[1]}")
    print(f"[Preprocess] Tree leaves: {len(tree_leaves)}")
    print(f"[Preprocess] Matched features: {len(matched)}")
    print(f"[Preprocess] Unmatched features (not in tree): {len(remaining)}")
    if len(matched) == 0:
        raise ValueError("No overlap between CSV features and Newick tree leaves.")
    return df_aligned
