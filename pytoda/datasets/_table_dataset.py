"""Implementation of _TableDataset."""
import torch
import copy
import pandas as pd
from collections import OrderedDict
from torch.utils.data import Dataset
from ._csv_dataset import reduce_csv_dataset_statistics
from ..types import FileList, FeatureList


class _TableDataset(Dataset):
    """
    Table dataset abstract definition.

    The implementation is abstract and can be extend to define different
    data loading policies.
    """

    def __init__(self, filepaths: FileList, feature_list: FeatureList=None,
        standardize: bool=True, min_max: bool=False, processing_parameters:
        dict={}, dtype: torch.dtype=torch.float, device: torch.device=torch
        .device('cuda' if torch.cuda.is_available() else 'cpu'), **kwargs
        ) ->None:
        """
        Initialize a table dataset.

        Args:
            filepaths (FileList): paths to .csv files.
            feature_list (GeneList): a list of features. Defaults to None.
            standardize (bool): perform data standardization. Defaults to True.
            min_max (bool): perform min-max scaling. Defaults to False.
            processing_parameters (dict): processing parameters.
                Defaults to {}.
            dtype (torch.dtype): data type. Defaults to torch.float.
            device (torch.device): device where the tensors are stored.
                Defaults to gpu, if available.
            kwargs (dict): additional parameters for pd.read_csv.
        """
        self.filepaths = filepaths
        self.feature_list = feature_list
        self.standardize = standardize
        self.min_max = min_max
        self.processing_parameters = copy.deepcopy(processing_parameters)
        self.dtype = dtype
        self.device = device
        self.kwargs = kwargs
        
        self.data = None
        self.mean = None
        self.std = None
        self.min_vals = None
        self.max_vals = None
        
        self._setup_dataset()
        self._preprocess_dataset()

    def _setup_dataset(self) ->None:
        """Setup the dataset."""
        # Load all CSV files and concatenate them
        dataframes = []
        for filepath in self.filepaths:
            df = pd.read_csv(filepath, **self.kwargs)
            dataframes.append(df)
        
        # Concatenate all dataframes
        self.data = pd.concat(dataframes, ignore_index=True)
        
        # Filter features if feature_list is provided
        if self.feature_list is not None:
            # Keep only columns that are in the feature list
            available_features = [col for col in self.feature_list if col in self.data.columns]
            self.data = self.data[available_features]

    def _preprocess_dataset(self) ->None:
        """Preprocess the dataset."""
        if self.data is None:
            return
            
        # Convert to numpy for processing
        data_values = self.data.values.astype(float)
        
        # Apply standardization if requested
        if self.standardize:
            if 'mean' in self.processing_parameters and 'std' in self.processing_parameters:
                self.mean = self.processing_parameters['mean']
                self.std = self.processing_parameters['std']
            else:
                self.mean = data_values.mean(axis=0)
                self.std = data_values.std(axis=0)
                # Avoid division by zero
                self.std[self.std == 0] = 1.0
            
            data_values = (data_values - self.mean) / self.std
        
        # Apply min-max scaling if requested
        if self.min_max:
            if 'min' in self.processing_parameters and 'max' in self.processing_parameters:
                self.min_vals = self.processing_parameters['min']
                self.max_vals = self.processing_parameters['max']
            else:
                self.min_vals = data_values.min(axis=0)
                self.max_vals = data_values.max(axis=0)
                # Avoid division by zero
                range_vals = self.max_vals - self.min_vals
                range_vals[range_vals == 0] = 1.0
                self.max_vals = self.min_vals + range_vals
            
            data_values = (data_values - self.min_vals) / (self.max_vals - self.min_vals)
        
        # Convert to torch tensor and move to device
        self.data = torch.tensor(data_values, dtype=self.dtype, device=self.device)

    def __len__(self) ->int:
        """Total number of samples."""
        if self.data is None:
            return 0
        return self.data.shape[0]

    def __getitem__(self, index: int) ->torch.tensor:
        """
        Generates one sample of data.

        Args:
            index (int): index of the sample to fetch.

        Returns:
            torch.tensor: a torch tensor of table values
                for the current sample.
        """
        return self.data[index]
