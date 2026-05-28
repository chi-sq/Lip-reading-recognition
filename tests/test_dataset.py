import numpy as np
from src.utils.dataset import LipReadingDataset


def test_dataset_requires_real_video_dir():
    ds = LipReadingDataset(
        data_root="/nonexistent/path",
        label_map={"ni_hao": [0, 1]},
    )
    assert len(ds) == 0
    ds.detector.release()


def test_dataset_label_map():
    ds = LipReadingDataset(
        data_root="/nonexistent/path",
        label_map={"hello": [5, 10, 15], "world": [20, 25]},
    )
    assert len(ds) == 0
    ds.detector.release()
