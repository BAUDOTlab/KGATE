"""
Utility functions for Knowledge Graph manipulation, data visualisation or file handling.

"""

import os
import tomllib
import random
import logging 
import pickle
from pathlib import Path
from importlib.resources import open_binary
from typing import List, Tuple, Literal, Dict, TYPE_CHECKING

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import tomli_w

import torch
import torch.nn as nn
from torch import cat, Tensor

if TYPE_CHECKING:
    from .knowledgegraph import KnowledgeGraph


logging_level = logging.INFO
logging.basicConfig(
    level = logging_level,  
    format = "%(asctime)s - %(levelname)s - %(message)s" 
)


def load_knowledge_graph(pickle_filename: Path
                        ) -> "KnowledgeGraph":
    """
    Load the knowledge graph from pickle files.
    
    Arguments
    ---------
    pickle_filename: Path
        The complete path to the pickle file (.pkl).

    Returns
    -------
    knowledge_graph: KnowledgeGraph
        The knowledge graph object loaded from the pickle file.
    """
    logging.info(f"Will not run the preparation step. Using knowledge graph stored in: {pickle_filename}")
    with open(pickle_filename, "rb") as file:
        knowledge_graph = pickle.load(file)
        
    return knowledge_graph


def set_random_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Arguments
    ---------
    
    **seed** *(int)*
    : Value determining the random.
    : When KGATE run with the same data and configuration with the same random seeds twice, it should give the exact same result twice.
    
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_triplet_proportions(knowledge_graph: "KnowledgeGraph"
                                ) -> dict:
    """
    Computes the proportion of triplets for each edge in each of the KnowledgeGraphs 
    (train, test, validation) relative to the total number of triplets for that edge.

    Arguments
    ---------
    **knowledge_graph** *(KnowledgeGraph)*
    : The knowledge graph processed and split

    Returns
    -------
    
    **proportions** *(dict)*
    : A dictionary where keys are edge identifiers and values are sub-dictionaries with the respective proportions of each edge in kg_train, kg_test, and kg_validation.
        
    """
    # Compute the number of triplets for all edges
    total_counts = torch.bincount(knowledge_graph.triplets)

    # Compute occurences of each edge
    train_count = torch.bincount(knowledge_graph.graphindices[3, knowledge_graph.train_mask],
                                minlength = len(total_counts))
    test_count = torch.bincount(knowledge_graph.graphindices[3, knowledge_graph.test_mask],
                                minlength = len(total_counts))
    validation_count = torch.bincount(knowledge_graph.graphindices[3, knowledge_graph.validation_mask],
                                    minlength = len(total_counts))

    # Compute proportions for each knowledge graph
    proportions = {}
    for edge_index in range(len(total_counts)):
        if total_counts[edge_index] > 0:
            proportions[edge_index] = {
                "train": (train_count[edge_index] / total_counts[edge_index]).item(),
                "test": (test_count[edge_index] / total_counts[edge_index]).item(),
                "validation": (validation_count[edge_index] / total_counts[edge_index]).item()
            }

    return proportions


def find_best_model(directory: Path) -> Path | None:
    """
    Find all files having a model and compare their `validation_metrics` score 
    to return the path to the file with the best result.

    If no best model checkpoint is found, falls back to the latest checkpoint 
    (the one with the highest epoch number in its name).
    
    Arguments
    ---------
    
    **directory** *(Path)*
    : Path to the directory containing the model files.
    
    Returns
    -------
    
    **best_model_path** *(Path)*
    : Name of the file with the best model (relative to `directory`), or the latest checkpoint as a fallback.
    : None if no model file is found in the directory.

    """
    
    best_model = max(
                    (filename
                    for filename
                    in os.listdir(directory)
                    if filename.startswith("best_model_checkpoint_validation_metric_value=")
                    and filename.endswith(".pt")),

                    key = lambda filename: float(filename.split("validation_metric_value=")[1].rstrip(".pt")),

                    default = None
                    )
    if best_model is None:
        logging.warning(f"No best model found in directory {directory}, falling back to the latest checkpoint.")
        best_model = max(
                    (filename
                    for filename
                    in os.listdir(directory)
                    if filename.startswith("checkpoint_")
                    and filename.endswith(".pt")),

                    key = lambda filename: float(filename.split("checkpoint_")[1].rstrip(".pt")),

                    default = None
                )
        if best_model is None:
            logging.error(f"No best model found in directory {directory}. Make sure to run the training before calling this method.")
            return None

    best_model_path = Path(best_model)
    
    return best_model_path
    

def read_train_metrics(train_metrics_file: Path
                        ) -> pd.DataFrame:
    """
    Extract the data from a train metrics file into a dataframe.
    
    Arguments
    ---------
    
    **train_metrics_file** *(Path)*
    : Path to the directory with the train metrics file.

    Returns
    -------
    
    **dataframe** *(pd.DataFrame)*
    : Data extracted from the train metrics file.
    
    """
    dataframe = pd.read_csv(train_metrics_file)

    dataframe = dataframe[~dataframe["Epoch"].astype(str).str.contains("CHECKPOINT RESTART")]

    dataframe["Epoch"] = dataframe["Epoch"].astype(int)
    dataframe = dataframe.sort_values(by = "Epoch")

    dataframe = dataframe.drop_duplicates(subset = ["Epoch"], keep = "last")

    return dataframe


def plot_learning_curves(train_metrics_file: Path,
                        output_directory: Path,
                        validation_metric_value: str):
    """
    Generate plots of loss and validation metric.
    
    Arguments
    ---------
    
    **train_metrics_file** *(Path)*
    : Path to the directory with the train metrics file.
    
    **output_directory** *(Path)*
    : Path to the directory where to save the plot files.
    
    **validation_metric_value** *(str)*
    : Name of the validation metric to plot, expected as a column named 
    "Validation {validation_metric_value}" in the training metrics file.
    
    """
    output_directory = Path(output_directory)
    dataframe = read_train_metrics(train_metrics_file)
    dataframe["Training Loss"] = pd.to_numeric(dataframe["Training Loss"], errors = "coerce")
    dataframe[f"Validation {validation_metric_value}"] = pd.to_numeric(dataframe[f"Validation {validation_metric_value}"], errors = "coerce")
    
    plt.figure(figsize = (12, 5))

    # Plot for training loss
    plt.subplot(1, 2, 1)
    plt.plot(dataframe["Epoch"], dataframe["Training Loss"], label = "Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss over Epochs")
    plt.legend()
    plt.savefig(output_directory.joinpath("training_loss_curve.png"))

    # Plot for validation MRR
    plt.subplot(1, 2, 2)
    plt.plot(dataframe["Epoch"], dataframe[f"Validation {validation_metric_value}"], label = f"Validation {validation_metric_value}")
    plt.xlabel("Epoch")
    plt.ylabel(f"Validation {validation_metric_value}")
    plt.title("Validation Metric over Epochs")
    plt.legend()
    plt.savefig(output_directory.joinpath("validation_metric_curve.png"))


def filter_scores(  scores: Tensor,
                    graphindices: Tensor,
                    missing: Literal["head", "tail", "edge"],
                    first_index: Tensor,
                    second_index: Tensor,
                    true_index: Tensor | None,
                    known_triplets: "KnownTripletIndex | None" = None
                    ) -> Tensor:
    """
    Filter a score tensor to ignore the score attributed to true node or edge except the ones that are being predicted.
    
    Arguments
    ---------
    
    **scores** *(torch.Tensor)*
    : Tensor of shape [batch_size, n] where n is the number of nodes or edges, depending on what is filtered.
    
    **graphindices** *(torch.Tensor)*
    : Tensor of shape [4, triplet_count] containing every true triplet in the KG.
    
    **missing** *("head", "tail" or "edge")*
    : The part of the triplet that is currently being predicted.
    
    **first_index** *(torch.Tensor)*
    : Tensor containing the index of the heads (if missing is "edge" or "tails")
    : or tails (if missing is "head") that are part of the triplet being predicted.
    
    **second_index** *(torch.Tensor)*
    : Tensor containing the index of the tails (if missing is "edge")
    : or the edges (if missing is "head" or "tails") that are part of the triplet being predicted.
    
    **true_index** *(torch.Tensor, optional)*
    : Tensor containing the index of the nodes or edges currently being predicted.
    : If omitted, every true index will be filtered out.

    **known_triplets** *(KnownTripletIndex, optional)*
    : A prebuilt index of `graphindices`. Building it once and passing it for every batch
    : avoids re-indexing the triplets at each call. If omitted, it is built from `graphindices`.

    Returns
    -------
    
    **filtered_scores** *(torch.Tensor)*
    : Tensor of shape [batch_size, n] with -Inf values for all true node/edge index except the ones being predicted.
    
    """
    index = known_triplets if known_triplets is not None else KnownTripletIndex(graphindices)

    filtered_scores = scores.clone()
    index.filter_(filtered_scores,
                  missing = missing,
                  first_index = first_index,
                  second_index = second_index,
                  true_index = true_index)

    return filtered_scores



class KnownTripletIndex:
    """
    Sorted index of the known (true) triplets of a knowledge graph, used to filter
    scores in link prediction evaluation and inference.

    For each of the three prediction modes (missing tail, head or edge), the true
    triplets are sorted by a combined key of the two known parts:

    - missing tail: key = head * edge_bound + edge, value = tail
    - missing head: key = tail * edge_bound + edge, value = head
    - missing edge: key = head * node_bound + tail, value = edge

    Looking up the true answers of a batch of queries is then a `searchsorted` on
    the keys, so filtering costs O(batch_size * log(triplet_count) + number of true
    answers), instead of a scan of every triplet for each query.

    The index is built once (a few sorts of the triplet list) and can be reused for
    every batch, as long as the set of true triplets does not change.

    Arguments
    ---------

    **graphindices** *(torch.Tensor, dtype: torch.long, shape: [4, triplet_count] or [3, triplet_count])*
    : Every true triplet (head, tail, edge, ...). Only the first three rows are used.

    **device** *(torch.device or str, optional)*
    : Device on which the index is stored. Defaults to the device of `graphindices`.

    """
    def __init__(self, graphindices: Tensor, device: torch.device | str | None = None):
        self.device = torch.device(device) if device is not None else graphindices.device
        triplets = graphindices[:3].to(device = self.device, dtype = torch.long)

        if triplets.shape[1] > 0:
            self.node_bound = int(triplets[:2].max()) + 1
            self.edge_bound = int(triplets[2].max()) + 1
        else:
            self.node_bound = self.edge_bound = 1

        heads, tails, edges = triplets[0], triplets[1], triplets[2]

        self._lookups = {
            "tail": self._build(heads * self.edge_bound + edges, tails),
            "head": self._build(tails * self.edge_bound + edges, heads),
            "edge": self._build(heads * self.node_bound + tails, edges),
        }

    @staticmethod
    def _build(keys: Tensor, values: Tensor) -> Tuple[Tensor, Tensor]:
        keys, order = torch.sort(keys, stable = True)
        return keys, values[order]

    def lookup(self,
               missing: Literal["head", "tail", "edge"],
               first_index: Tensor,
               second_index: Tensor
               ) -> Tuple[Tensor, Tensor]:
        """
        Get every true answer for a batch of queries.

        Arguments
        ---------

        **missing** *("head", "tail" or "edge")*
        : The part of the triplet that is being predicted.

        **first_index**, **second_index** *(torch.Tensor, dtype: torch.long, shape: [batch_size])*
        : The two known parts of each query, with the same convention as `filter_scores`:
        : (head, edge) for a missing tail, (tail, edge) for a missing head, (head, tail) for a missing edge.

        Returns
        -------

        **rows** *(torch.Tensor, dtype: torch.long, shape: [answer_count])*
        : The query (row of the batch) each answer belongs to.

        **answers** *(torch.Tensor, dtype: torch.long, shape: [answer_count])*
        : The true answers (node or edge indices).
        """
        sorted_keys, values = self._lookups[missing]
        first_index = first_index.to(self.device, dtype = torch.long)
        second_index = second_index.to(self.device, dtype = torch.long)

        bound = self.node_bound if missing == "edge" else self.edge_bound
        # Queries with indices outside of the known range cannot match any triplet
        # (and would otherwise collide with valid keys).
        valid = (first_index >= 0) & (first_index < self.node_bound) & (second_index >= 0) & (second_index < bound)
        query_keys = first_index * bound + second_index

        starts = torch.searchsorted(sorted_keys, query_keys, right = False)
        ends = torch.searchsorted(sorted_keys, query_keys, right = True)
        counts = torch.where(valid, ends - starts, torch.zeros_like(starts))

        rows = torch.repeat_interleave(torch.arange(query_keys.shape[0], device = self.device), counts)
        # Position of each answer within its query's range of the sorted keys
        offsets = torch.arange(rows.shape[0], device = self.device) - torch.repeat_interleave(torch.cumsum(counts, dim = 0) - counts, counts)
        positions = torch.repeat_interleave(starts, counts) + offsets

        return rows, values[positions]

    def filter_(self,
                scores: Tensor,
                *,
                missing: Literal["head", "tail", "edge"],
                first_index: Tensor,
                second_index: Tensor,
                true_index: Tensor | None
                ) -> Tensor:
        """
        In-place version of `filter_scores`: set to -Inf the score of every true answer
        of each query, except the one being predicted (`true_index`), if given.

        Returns the modified `scores` tensor.
        """
        rows, answers = self.lookup(missing, first_index, second_index)
        rows = rows.to(scores.device)
        answers = answers.to(scores.device)

        if true_index is not None:
            true_index = true_index.to(scores.device, dtype = torch.long)
            keep = answers != true_index[rows]
            rows, answers = rows[keep], answers[keep]

        scores[rows, answers] = - float("Inf")

        return scores



def get_dictionary_mapping( dataframe: pd.DataFrame,
                            nodes = True
                            ) -> Dict[str, int]:
    """
    Build the dictionary used to map either the node or edge identifiers to their index in the graph.

    Arguments
    ---------
    
    **dataframe** *(pd.DataFrame)*
    : Pandas dataframe containing at least three columns : "head", "edge" and "tail".
    : Other columns are ignored.
    
    **nodes** *(bool, optional, default to True)*
    : If True will build the dictionary for the nodes mapping, otherwise will build the dictionary for the edge mapping.
    
    Returns
    -------
    
    **node_to_index or edge_to_index** *(Dict[str, int])*
    : Mapping dictionary for nodes or edges.

    Notes
    -----
    
    This function is adapted from the `torchkge.utils.operations.get_dictionaries()` from the TorchKGE package.
    
    The identifiers are **sorted** before being assigned their indices, so that the
    mapping is deterministic across runs and platforms (the iteration order of a
    Python `set` of strings is randomized by hash seeding, and pandas `.unique()`
    depends on the order of appearance in the dataframe). Deterministic indices
    matter for example to save and reload a knowledge graph, or to compare indices
    across processes.
    
    """
    if nodes:
        unique_nodes = sorted(set(dataframe["head"].astype(str)).union(set(dataframe["tail"].astype(str))))
        return {node: index for index, node in enumerate(unique_nodes)}
    
    else:
        unique_edges = sorted(set(dataframe["edge"].unique()))
        return {edge: index for index, edge in enumerate(unique_edges)}


def get_average_heads_per_tail( graphindices: Tensor
                                ) -> Dict[float, float]:
    """
    Get the average number of heads per tail across each edge.

    Arguments
    ---------
    
    **graphindices** *(torch.Tensor, dtype: torch.long, shape: [4, triplet_count])*
    : The knowledge graph representation as a tensor with four rows, respectively the head, tail, edge and triplet indices.
    
    Returns
    -------
    
    **average_heads_per_tail** *(Dict[float,float])*
    : Keys: edge indices
    : Values: average number of heads per tail
    
    """
    dataframe = pd.DataFrame(graphindices.T.cpu().numpy(), columns = ["head", "tail", "edge", "triplet"])
    dataframe = dataframe.groupby(["edge", "tail"]).count().groupby("edge").mean()
    dataframe.reset_index(inplace = True)
    
    return {dataframe.loc[i].values[0]: dataframe.loc[i].values[1] for i in dataframe.index}


def get_average_tails_per_head( graphindices: Tensor
                                ) -> Dict[float, float]:
    """
    Get the average number of tails per head across each edge.

    Arguments
    ---------
    
    **graphindices** *(torch.Tensor, dtype: torch.long, shape: [4, triplet_count])*
    : The knowledge graph representation as a tensor with four rows, respectively the head, tail, edge and triplet indices.
    
    Returns
    -------
    
    **average_tails_per_head** *(Dict[float,float])*
    : Keys: edge indices
    : Values: average number of tails per head
    
    """
    dataframe = pd.DataFrame(graphindices.T.cpu().numpy(), columns = ["head", "tail", "edge", "triplet"])
    dataframe = dataframe.groupby(["head", "edge"]).count().groupby("edge").mean()
    dataframe.reset_index(inplace = True)
    
    return {dataframe.loc[i].values[0]: dataframe.loc[i].values[1] for i in dataframe.index}


def get_bernoulli_probabilities(knowledge_graph: "KnowledgeGraph"
                                ) -> Dict[float, float]:
    """
    Evaluate the Bernoulli probabilities for negative sampling as in the 
    TransH original paper by Wang et al. (2014).

    Arguments
    ---------
    
    **knowledge_graph** *(kgate.KnowledgeGraph)*
    : The knowledge graph to sample bernoulli probabilities from.

    Raises
    ------
    
    **AssertionError**
    : The edges between `heads_per_tail` and `tails_per_edge` must correspond.
    
    Returns
    -------
    
    **bernoulli_probabilities** *(Dict[int, float])*
    : Sampled probabilities of tails for each head.
    : Keys: edge indices.
    : Values: probabilities.
    
    """
    heads_per_tail = get_average_heads_per_tail(knowledge_graph.graphindices)
    tails_per_head = get_average_tails_per_head(knowledge_graph.graphindices)

    assert heads_per_tail.keys() == tails_per_head.keys(), "The edges between heads_per_tail and tails_per_edge sets do not correspond."

    for edge in tails_per_head.keys():
        tails_per_head[edge] = tails_per_head[edge] / (tails_per_head[edge] + heads_per_tail[edge])
    
    return tails_per_head