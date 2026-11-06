"""Detect colliding sample output paths without loading a sequence model."""
import pytest

from gutclip.utils.extract_dnabert_embeddings import scan_fasta_files


def test_colliding_fasta_outputs_rejected_before_workers(tmp_path):
    (tmp_path / "sample_1.fa").write_text(">read\nACGT\n")
    (tmp_path / "sample_2.fasta").write_text(">read\nACGT\n")
    with pytest.raises(ValueError, match="ID collision"):
        scan_fasta_files(tmp_path)
    assert not list(tmp_path.glob("*.pt"))


def test_distinct_inputs_preserve_scan_order(tmp_path):
    for name in ("b_reads.fa", "a_reads.fasta", "notes.txt"):
        (tmp_path / name).write_text(">read\nACGT\n")
    (tmp_path / "ignored.fa").mkdir()
    assert [p.name for p in scan_fasta_files(tmp_path)] == ["a_reads.fasta", "b_reads.fa"]
