import torch
import pyogrio
import numpy as np
import pandas as pd
from typing import TypedDict
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

DATA_PATH = "/home/Public/hyperspectralDemo/data/extracted_spectra/spectra.parquet"
SITES_GPKG_PATH = "/home/Public/hyperspectralDemo/data/training_classifications/CHESS_meadow_shrub_class_joint_training_data_8_28_2026.gpkg"

BAND_COLS = [f"b{i:03d}" for i in range(1, 427)]

META_COLS = [
    "fid", "aop_domain", "aop_year", "col", "row", "easting", "northing",
    "ring", "inside_method", "n_valid_bands", "zone", "site_number",
    "Year", "final_label", "class_type", "n_crowns",
]

COVARIATE_COLS = ["snow_free_doy", "canopy_height_m"]

USEFUL_META_COLS = ["aop_domain", "aop_year", "Year", "snow_free_doy", "canopy_height_m"]

label_encoder           = LabelEncoder()
plane_year_encoder      = LabelEncoder()
domain_encoder          = OneHotEncoder(sparse_output = False)
collection_year_encoder = OneHotEncoder(sparse_output = False)

# spectra.parquet dataframe like: `df.join(load_site_covariates(), on="fid")`.

# pd.set_option("display.max_rows", None)
# pd.set_option("display.max_columns", None)

class TensorData(TypedDict):
    hyperspectral_train   : torch.Tensor
    hyperspectral_test    : torch.Tensor
    hyperspectral_validate: torch.Tensor
    
    metadata_train   : torch.Tensor
    metadata_test    : torch.Tensor
    metadata_validate: torch.Tensor

    labels_train   : torch.Tensor
    labels_test    : torch.Tensor
    labels_validate: torch.Tensor

def load_spectra(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)

def _read_gpkg_fields(path: str, columns: list, layer: str = "training_sites_crowns") -> pd.DataFrame:
    meta, fids, _, field_data = pyogrio.raw.read(path, layer=layer, columns=columns, return_fids=True)
    df = pd.DataFrame({c: field_data[i] for i, c in enumerate(meta["fields"])})
    df["fid"] = fids
    return df.set_index("fid")[columns]

def load_site_covariates(path: str = SITES_GPKG_PATH) -> pd.DataFrame:
    return _read_gpkg_fields(path, COVARIATE_COLS)

def filter_inside_core(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["ring"] == 0]

# also changed a bit for my liking
def drop_unusable_bands(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns = df.columns[df.eq(-0.01).any()])

# gets the encoded labels from the dataset
def get_encoded_labels(labels: pd.Series, fit: str) -> torch.Tensor:
    if fit == "fit":
        encoded_labels = label_encoder.fit_transform(labels.to_numpy())
    else:
        encoded_labels = label_encoder.transform(labels.to_numpy())
    return torch.tensor(encoded_labels, dtype = torch.long)

# gets the metadata that I have selected
# and turns it into numbers
def get_encoded_metadata(df: pd.DataFrame, fit: str) -> torch.Tensor:
    metadata = df.loc[:, USEFUL_META_COLS]

    if fit == "fit":
        encoded_domain          = domain_encoder.fit_transform(metadata[["aop_domain"]].to_numpy())
        encoded_plane_year      = plane_year_encoder.fit_transform(metadata["aop_year"].to_numpy())
        encoded_collection_year = collection_year_encoder.fit_transform(metadata[["Year"]].to_numpy())
    else:
        encoded_domain          = domain_encoder.transform(metadata[["aop_domain"]].to_numpy())
        encoded_plane_year      = plane_year_encoder.transform(metadata["aop_year"].to_numpy())
        encoded_collection_year = collection_year_encoder.transform(metadata[["Year"]].to_numpy())

    domain_cols          = domain_encoder.get_feature_names_out(["aop_domain"])
    collection_year_cols = collection_year_encoder.get_feature_names_out(["Year"])

    snow_free_doy = metadata[["snow_free_doy"]].to_numpy() / 200 # set values for "normalization"
    canopy_height = metadata[["canopy_height_m"]].to_numpy() / 15

    encoded_metadata = pd.DataFrame(
        np.column_stack([
            encoded_domain,
            encoded_plane_year,
            encoded_collection_year,
            snow_free_doy,
            canopy_height
        ]),
        columns = [
            *domain_cols,
            "aop_year_encoded",
            *collection_year_cols,
            "snow_free_doy",
            "canopy_height"
        ],
        index = metadata.index
    )
    encoded_metadata = torch.tensor(encoded_metadata.values, dtype = torch.float32)
    return encoded_metadata

# creates a lookup table for searching for 
# specific row and column then gives me
# the band information at that location
def build_spatial_lookup(all_zone_df: pd.DataFrame, bands: pd.DataFrame):
    lookup: dict[tuple[int, int], np.ndarray] = {}

    for idx, row in all_zone_df.iterrows():
        key = (
            row["row"],
            row["col"]
        )

        if key in lookup:
            continue

        lookup[key] = bands.iloc[idx].to_numpy()

    return lookup

# returns the 5x5 hyperspectral block as a tensor
# from the lookup table
def get_hyperspectral_block(
    lookup   : dict[tuple[int, int], np.ndarray],
    row      : int,
    col      : int,
    num_bands: int
) -> torch.Tensor:
    block = np.empty((5, 5, num_bands), dtype=np.float32)

    for i, r in enumerate(range(row - 2, row + 3)):
        for j, c in enumerate(range(col - 2, col + 3)):
            key = (r, c)

            block[i, j] = lookup[key]

    return torch.tensor(block.transpose(2, 0, 1), dtype = torch.float32)

# gets all zone zero 5x5 hyperspectral blocks
def get_hyperspectral_blocks(
    lookup      : dict[tuple[int, int], np.ndarray],
    zone_zero_df: pd.DataFrame,
    num_bands   : int
) -> torch.Tensor:

    tensors = []
    for i, row_df in zone_zero_df.iterrows():
        row_num = row_df["row"]
        col_num = row_df["col"]

        hyperspectral_block = get_hyperspectral_block(
            lookup,
            row_num,
            col_num,
            num_bands
        )

        tensors.append(hyperspectral_block)

    return torch.stack(tensors).unsqueeze(1)

# returns the relevant information for my pipeline
def get_relevant_data() -> TensorData:
    data = load_spectra()
    data = data.join(load_site_covariates(), on="fid")
    exact_data = filter_inside_core(data)

    # train, test, validation split
    exact_labels   = exact_data.loc[:, "final_label"]
    exact_features = exact_data.loc[:, BAND_COLS + META_COLS + COVARIATE_COLS]
    exact_groups   = exact_data.loc[:, "fid"]

    split1 = StratifiedGroupKFold(
        n_splits = 5,
        shuffle  = True,
    )
    split2 = StratifiedGroupKFold(
        n_splits = 2,
        shuffle  = True
    )

    train_indices, remaining_indices = next(split1.split(
        exact_features,
        exact_labels,
        exact_groups
    ))

    exact_train_labels   = exact_labels.iloc[train_indices]
    exact_train_features = exact_features.iloc[train_indices]

    exact_remaining_labels   = exact_labels.iloc[remaining_indices]
    exact_remaining_features = exact_features.iloc[remaining_indices]
    exact_remaining_groups   = exact_groups.iloc[remaining_indices]

    validation_indices, test_indices = next(split2.split(
        exact_remaining_features,
        exact_remaining_labels,
        exact_remaining_groups
    ))

    exact_validation_labels   = exact_remaining_labels.iloc[validation_indices]
    exact_validation_features = exact_remaining_features.iloc[validation_indices]

    exact_test_labels   = exact_remaining_labels.iloc[test_indices]
    exact_test_features = exact_remaining_features.iloc[test_indices]

    bands     = data.loc[:, BAND_COLS]
    bands     = drop_unusable_bands(bands)
    num_bands = len(bands.columns)

    lookup_table = build_spatial_lookup(data, bands)

    # hyperspectral blocks
    hyperspectral_train = get_hyperspectral_blocks(
        lookup_table,
        exact_train_features,
        num_bands
    )
    hyperspectral_test = get_hyperspectral_blocks(
        lookup_table,
        exact_test_features,
        num_bands
    )
    hyperspectral_validate = get_hyperspectral_blocks(
        lookup_table,
        exact_validation_features,
        num_bands
    )

    # metadata
    metadata_train    = get_encoded_metadata(exact_train_features, "fit")
    metadata_test     = get_encoded_metadata(exact_test_features, "transform")
    metadata_validate = get_encoded_metadata(exact_validation_features, "transform")

    # labels
    labels_train    = get_encoded_labels(exact_train_labels, "fit")
    labels_test     = get_encoded_labels(exact_test_labels, "transform")
    labels_validate = get_encoded_labels(exact_validation_labels, "transform")

    tensor_data: TensorData = {
        "hyperspectral_train"   : hyperspectral_train,
        "hyperspectral_test"    : hyperspectral_test,
        "hyperspectral_validate": hyperspectral_validate,

        "metadata_train"   : metadata_train,
        "metadata_test"    : metadata_test,
        "metadata_validate": metadata_validate,

        "labels_train"   : labels_train,
        "labels_test"    : labels_test,
        "labels_validate": labels_validate
    }

    return tensor_data

# returns the label encoder if desired
def get_label_encoder() -> LabelEncoder:
    return label_encoder
