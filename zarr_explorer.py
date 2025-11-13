import argparse
import logging
from random import choice, shuffle
import time
import os
os.environ['ZARR_V3_EXPERIMENTAL_API'] = '1'
import sys
import shutil
import glob
import json

import numpy as np
import zarr

import xarray as xr
from xarray import DataTree
from zarr.codecs import BloscCodec
import numcodecs as codecs
from numcodecs.blosc import Blosc

import dask
import dask.array as dsa
from dask.diagnostics import ProgressBar

from rich.tree import Tree
from rich.console import Console



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Zarr CLI")
parser.add_argument("--input", type=str, default='ct_2025-03-01.zarr', help="Input Zarr file")
# parser.add_argument("--input", type=str, default='oisst_aus_2015-2025.zarr', help="Input Zarr file")
args = parser.parse_args()



class ZarrExplorer:
    def __init__(self, args):
        self.args = args        
        # load the dataset
        self.ds = self._open_dataset(self.args.input)
        self.vars = list(self.ds.data_vars)
        self.coords = list(self.ds.coords)
        self.dataset_name = self.args.input.split('.')[0]


        
        self._log_vars()
        self._log_coords()
        self._log_chunks()
        self._log_compressor()
        self._tree_structure()

    def _tree_structure(self):
        tree = Tree(self.dataset_name)
        console = Console()
        vars_node = tree.add("Variables")
        logger.info(f"Tree structure:")
        for var in self.vars:
            data = self.ds[var]
            shape = data.shape
            dims = data.dims
            chunks = data.encoding['chunks']
            compressor = data.encoding['compressors']
            vars_node.add(
                f"Variable: {var}, Shape: {shape}, Dims: {dims}, Chunks: {chunks}, Compressor: {compressor}")
        coords_node = tree.add("Coords")
        for coord in self.coords:
            data = self.ds[coord]
            shape = data.shape
            dims = data.dims
            chunks = data.encoding['chunks']
            compressor = data.encoding['compressors']
            coords_node.add(f"Coordinate: {coord}, Shape: {shape}, Dims: {dims}, Chunks: {chunks}, Compressor: {compressor}")    
        console.print(tree)
        # logger.info(f"  - {tree}")
   
        # _recursive_print(tree)


    def _log_vars(self):
        logger.info(f"Variables: {self.vars}")
        for var in self.vars:
            data = self.ds[var]
            shape = data.shape
            dims = data.dims
            chunks = data.encoding['chunks']
            logger.info(f"Variable: {var}, Shape: {shape}, Dims: {dims}, Chunks: {chunks}")
    
    def _log_coords(self):
        logger.info(f"Coords: {self.coords}")
        for coord_name in self.coords:
            data = self.ds[coord_name]
            shape = data.shape
            dims = data.dims
            chunks = data.encoding['chunks']
            logger.info(f"Coordinate: {coord_name}, Shape: {shape}, Dims: {dims}, Chunks: {chunks}")
            
    def _log_chunks(self):
        for var_name in self.vars:
            data_var = self.ds[var_name]
            dims = tuple(data_var.dims)
            shape = tuple(int(s) for s in data_var.shape)
            chunks = data_var.encoding['chunks']
        # for i in range(len(dims)):
            # chunks.update({dims[i]: shape[i]})
        logger.info(f"Chunks: {chunks}")
    
    def _log_compressor(self):
        logger.info(f"Compressor:")
        for var_name in self.vars:
            data_var = self.ds[var_name]
            
            # if self.zarr_format == 3:
            #     zarr_array = zarr.open_array(f"{self.args.input}/{var_name}", mode='r')
            #     metadata = zarr_array.metadata
            #     # data_meta = metadata['codecs']
            #     for codec in metadata.codecs:
            #         if isinstance(codec, BloscCodec):
            #             logger.info(f"  - {codec}")
                    
            # elif self.zarr_format == 2:
            compressor = data_var.encoding['compressors']
            logger.info(f"Variable '{var_name}' Compressor: {compressor}")
        


    def _open_dataset(self, input_path: str):
        logger.info(f"Opening input dataset from {input_path}")
        self.zarr_format = 2
        try:
            ds = xr.open_zarr(input_path, consolidated=False, zarr_format=2)
        except Exception as e:
            self.zarr_format = 3
            logger.error(f"Failed to open dataset: {e}, try to open with zarr_format=3")
            ds = xr.open_zarr(input_path, consolidated=False, zarr_format=3)
        return ds

   

if __name__ == "__main__":
    ZarrExplorer(args)
