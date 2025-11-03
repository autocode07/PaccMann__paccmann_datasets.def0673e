"""Implementation of _SmiLazyDataset."""
from ._cache_dataset import _CacheDataset
from ..files import read_smi


class _SmiLazyDataset(_CacheDataset):
    """
    .smi dataset using lazy loading.

    Suggested when handling datasets that can't fit in the device memory.
    In case of datasets fitting in device memory consider using
    _SmiEagerDataset for better performance.
    """

    def __init__(self, smi_filepath: str, chunk_size: int=10000) ->None:
        """
        Initialize a .smi dataset.

        Args:
            smi_filepath (str): path to .smi file.
            chunk_size (int): size of the chunks. Defauls to 10000.
        """
        super().__init__()
        self.smi_filepath = smi_filepath
        self.chunk_size = chunk_size
        self._length = None

    def __len__(self) ->int:
        """Total number of samples."""
        if self._length is None:
            with open(self.smi_filepath, 'r') as f:
                self._length = sum(1 for _ in f)
        return self._length

    def __getitem__(self, index: int) ->str:
        """
        Generates one sample of data.

        Args:
            index (int): index of the sample to fetch.

        Returns:
            torch.tensor: a torch tensor of token indexes,
                for the current sample.
        """
        if index < 0 or index >= len(self):
            raise IndexError("Index out of range")
        
        with open(self.smi_filepath, 'r') as f:
            for i, line in enumerate(f):
                if i == index:
                    return line.strip()
        
        raise IndexError("Index out of range")
