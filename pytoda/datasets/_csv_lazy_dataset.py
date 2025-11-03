"""Implementation of _CsvLazyDataset."""
import numpy as np
import pandas as pd
from collections import OrderedDict
from ._cache_dataset import _CacheDataset
from ._csv_dataset import _CsvDataset
from ..types import FeatureList


class _CsvLazyDataset(_CacheDataset, _CsvDataset):
    """
    .csv dataset using lazy loading.

    Suggested when handling datasets that can't fit in the device memory.
    In case of datasets fitting in device memory consider using
    _CsvEagerDataset for better performance.
    """

    def __init__(
        self,
        filepath: str,
        feature_list: FeatureList = None,
        chunk_size: int = 10000,
        **kwargs
    ) -> None:
        """
        Initialize a .csv dataset.

        Args:
            filepath (str): path to .csv file.
            feature_list (FeatureList): a list of features. Defaults to None.
            chunk_size (int): size of the chunks. Defauls to 10000.
            kwargs (dict): additional parameters for pd.read_csv.
                Except from nrows and chunksize.
        """
        self.chunk_size = chunk_size
        _CacheDataset.__init__(self)
        _CsvDataset.__init__(
            self, filepath, feature_list=feature_list, **kwargs
        )
        # NOTE: make sure chunksize is not passed twice
        _ = self.kwargs.pop('chunksize', None)

    def setup_dataset(self) -> None:
        """Setup the dataset."""
        # Count total number of samples by reading CSV in chunks
        self.number_of_samples = 0
    
        # Read CSV in chunks to count total rows without loading all data
        chunk_reader = pd.read_csv(
            self.filepath, 
            chunksize=self.chunk_size,
            **self.kwargs
        )
    
        for chunk in chunk_reader:
            self.number_of_samples += len(chunk)
    
        # Initialize cache with the total number of samples
        self.setup_cache(self.number_of_samples)

    def __len__(self) -> int:
        """Total number of samples."""
        return self.number_of_samples

    def __getitem__(self, index: int) -> np.array:
        """
        Generates one sample of data.

        Args:
            index (int): index of the sample to fetch.

        Returns:
            torch.tensor: a torch tensor of token indexes,
                for the current sample.
        """
        return self.cache[index]

    def __del__(self):
        """Delete the _CsvLazyDataset."""
        _CacheDataset.__init__(self)
