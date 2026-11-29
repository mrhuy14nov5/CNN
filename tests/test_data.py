import tempfile
import unittest
from pathlib import Path

from leaf_disease.data import scan_dataset, stratified_split, write_splits


class DatasetSplitTests(unittest.TestCase):
    def create_dataset(self, root):
        for class_name in ("class_a", "class_b"):
            class_dir = root / class_name
            class_dir.mkdir()
            for index in range(10):
                (class_dir / f"{index}.jpg").touch()

    def test_stratified_split_is_complete_disjoint_and_repeatable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            self.create_dataset(root)
            _, records = scan_dataset(root, expected_classes=2)

            first = stratified_split(records, seed=42)
            second = stratified_split(records, seed=42)
            self.assertEqual(first, second)
            self.assertEqual([len(first[name]) for name in ("train", "val", "test")], [14, 2, 4])
            paths = [record["path"] for split in first.values() for record in split]
            self.assertEqual(len(paths), len(set(paths)))
            for split in first.values():
                self.assertEqual({record["class_index"] for record in split}, {0, 1})

    def test_split_writer_outputs_metadata_and_csvs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            self.create_dataset(root)
            output = write_splits(root, Path(temporary) / "splits", expected_classes=2)
            self.assertTrue((output / "train.csv").is_file())
            self.assertTrue((output / "val.csv").is_file())
            self.assertTrue((output / "test.csv").is_file())
            self.assertTrue((output / "labels.json").is_file())


if __name__ == "__main__":
    unittest.main()
